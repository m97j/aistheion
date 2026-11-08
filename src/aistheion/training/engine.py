"""Auditable single-process trainer and real end-to-end profiler.

Exact resume is scoped to this eager, single-worker execution path and identical
software/device. DDP/FSDP, compiled and paid GPU runs require separate evidence.
"""
from contextlib import nullcontext
from dataclasses import asdict, replace
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import statistics
import threading
import time
import numpy as np
import psutil
import torch
from torch.utils.data import default_collate

from ..data import materialize_rgb
from ..model import ModelConfig, AistheionModel, loss_terms, unique_parameters
from ..models.objectives import ObjectiveConfig


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)


def sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def precision_context(device, precision):
    if precision == "fp32":
        return nullcontext()
    if precision not in {"bf16", "fp16"}:
        raise ValueError("precision must be fp32/bf16/fp16")
    kind = torch.device(device).type
    if precision == "fp16" and kind != "cuda":
        raise ValueError("fp16 training is supported only on CUDA with GradScaler")
    if kind == "cuda" and precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise ValueError("this CUDA device does not support bf16")
    return torch.autocast(kind, dtype=torch.bfloat16 if precision == "bf16" else torch.float16)


class BatchStream:
    """Permutation and next unread cursor are checkpointed; no worker prefetch.

    With ``pairs`` (a list of index pairs) the permutation runs over the pairs and every batch holds whole pairs as
    adjacent rows, in the pair's own order; the batch size is then a number of rows and must be even.
    """
    def __init__(self, dataset, batch_size, seed, pairs=None):
        if len(dataset) == 0 or batch_size <= 0:
            raise ValueError("empty dataset or invalid batch size")
        self.dataset, self.batch_size = dataset, batch_size
        self.pairs = None if pairs is None else [tuple(int(i) for i in pair) for pair in pairs]
        if self.pairs is not None:
            if not self.pairs or batch_size % 2 or any(len(p) != 2 or not 0 <= p[0] < len(dataset) or not 0 <= p[1] < len(dataset) for p in self.pairs):
                raise ValueError("paired batches need a nonempty list of index pairs inside the dataset and an even batch size")
        self.generator = torch.Generator().manual_seed(seed)
        self.order = torch.randperm(self._units, generator=self.generator)
        self.cursor, self.epoch = 0, 0

    @property
    def _units(self):
        return len(self.pairs) if self.pairs is not None else len(self.dataset)

    def next(self):
        per_batch = self.batch_size // 2 if self.pairs is not None else self.batch_size
        units = []
        while len(units) < per_batch:
            if self.cursor == len(self.order):
                self.order = torch.randperm(self._units, generator=self.generator)
                self.cursor = 0
                self.epoch += 1
            take = min(per_batch - len(units), len(self.order) - self.cursor)
            units.extend(self.order[self.cursor:self.cursor+take].tolist())
            self.cursor += take
        indices = [i for u in units for i in self.pairs[u]] if self.pairs is not None else units
        return default_collate([self.dataset[i] for i in indices])

    def state_dict(self):
        return {"order": self.order, "cursor": self.cursor, "epoch": self.epoch,
                "generator": self.generator.get_state(), "length": len(self.dataset),
                "batch_size": self.batch_size, "pairs": None if self.pairs is None else len(self.pairs)}

    def load_state_dict(self, state):
        if state["length"] != len(self.dataset) or state["batch_size"] != self.batch_size or state.get("pairs") != (None if self.pairs is None else len(self.pairs)):
            raise ValueError("resume sampler contract changed")
        self.order, self.cursor, self.epoch = state["order"], state["cursor"], state["epoch"]
        self.generator.set_state(state["generator"])


class RSSMonitor:
    def __enter__(self):
        self.process = psutil.Process()
        self.start_rss = self.peak = self.process.memory_info().rss
        self.stop = threading.Event()
        def sample():
            while not self.stop.wait(.005):
                self.peak = max(self.peak, self.process.memory_info().rss)
        self.thread = threading.Thread(target=sample, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.peak = max(self.peak, self.process.memory_info().rss)
        self.stop.set()
        self.thread.join()


def runtime_metadata(device):
    return {"python": platform.python_version(), "torch": str(torch.__version__),
            "numpy": str(np.__version__), "platform": platform.platform(),
            "cpu": platform.processor(), "torch_threads": torch.get_num_threads(),
            "device": str(device), "cuda_build": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
            "device_name": torch.cuda.get_device_name(device) if torch.device(device).type == "cuda" else platform.processor()}


def code_fingerprint():
    root = Path(__file__).resolve().parents[1]
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*.py"))}


def rng_state():
    n = np.random.get_state()
    return {"python": random.getstate(), "numpy": [n[0], n[1].tolist(), n[2], n[3], n[4]],
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state):
    random.setstate(state["python"])
    n = state["numpy"]
    np.random.set_state((n[0], np.array(n[1], dtype=np.uint32), n[2], n[3], n[4]))
    torch.set_rng_state(state["torch"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])


def width_lr_multipliers(model, base_width):
    """Per-parameter Adam learning-rate multipliers of the width-transfer rule (P006).

    The rule is the Adam learning-rate part of the maximal-update parametrization (Yang et al., Tensor Programs V, 2022)
    applied to the weight matrices only: every ``nn.Linear`` weight whose fan-in differs from the fan-in of the same
    weight in the model built at ``base_width`` (all other configuration fields equal) gets ``base_fan_in / fan_in``;
    every other parameter (patch projection, fixed-fan-in input maps, biases, norms, positional embeddings and queries)
    keeps 1. Initialization and attention scaling stay standard. At ``model.config.width == base_width`` the rule is the
    identity. The base model is built on the meta device with the random state restored, so no random number is consumed.
    """
    if type(base_width) is not int or base_width <= 0:
        raise ValueError("base_width must be a positive integer")
    config = model.config
    if config.width == base_width:
        return {}
    state = torch.random.get_rng_state()
    try:
        with torch.device("meta"):
            base = type(model)(replace(config, width=base_width))
    finally:
        torch.random.set_rng_state(state)
    base_linear = {name: module for name, module in base.named_modules() if isinstance(module, torch.nn.Linear)}
    multipliers = {}
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        if name not in base_linear:
            raise ValueError(f"the base-width model has no module {name!r}")
        if base_linear[name].in_features != module.in_features:
            multipliers[name + ".weight"] = base_linear[name].in_features / module.in_features
    return multipliers


def width_scaled_groups(model, groups, lr, base_width):
    """Split optimizer parameter groups by the width-transfer multipliers; the unscaled groups come first, so that the
    first group (whose rate the step metrics log) keeps the base schedule. Returns (groups, summary)."""
    multipliers = width_lr_multipliers(model, base_width)
    names = {id(p): n for n, p in model.named_parameters()}
    groups = [dict(g, params=list(g["params"])) for g in groups]
    base, scaled = [], []
    for group in groups:
        base.append({**group, "params": [p for p in group["params"] if names[id(p)] not in multipliers]})
        by_factor = {}
        for p in group["params"]:
            if names[id(p)] in multipliers:
                by_factor.setdefault(multipliers[names[id(p)]], []).append(p)
        for factor in sorted(by_factor):
            scaled.append({**group, "params": by_factor[factor], "lr": lr * factor})
    summary = {"base_width": base_width, "width": model.config.width,
               "scaled_tensors": len(multipliers), "scaled_parameters": sum(p.numel() for n, p in model.named_parameters() if n in multipliers),
               "factors": sorted({round(f, 6) for f in multipliers.values()})}
    return [g for i, g in enumerate(base) if i == 0 or g["params"]] + scaled, summary


class Trainer:
    def __init__(self, model, dataset, *, seed=0, batch_size=4, lr=3e-4,
                 weight_decay=.01, device="cpu", precision="fp32",
                 prediction_weight=1.0, policy_weight=1.0, clip_norm=1.0,
                 accumulation_steps=1, scheduler="constant", warmup_steps=0,
                 total_steps=None, min_lr_ratio=.1, grouped_weight_decay=False, objective=None,
                 amp_init_scale=65536., amp_max_retries=16, paired=False, width_lr_base=None):
        if type(clip_norm) not in (int,float) or not math.isfinite(clip_norm) or clip_norm<=0:
            raise ValueError("clip_norm must be finite and positive")
        if type(accumulation_steps) is not int or accumulation_steps < 1:
            raise ValueError("accumulation_steps must be a positive integer")
        if type(amp_init_scale) not in (int, float) or not math.isfinite(amp_init_scale) or amp_init_scale <= 0:
            raise ValueError("amp_init_scale must be finite and positive")
        if type(amp_max_retries) is not int or not 0 <= amp_max_retries <= 32:
            raise ValueError("amp_max_retries must be an integer in [0,32]")
        self.amp_max_retries = amp_max_retries
        if scheduler not in {"constant", "cosine"}:
            raise ValueError("unknown scheduler")
        if scheduler == "cosine" and (type(total_steps) is not int or not 0 <= warmup_steps < total_steps):
            raise ValueError("cosine requires total_steps > warmup_steps >= 0")
        if type(min_lr_ratio) not in (int,float) or not 0 <= min_lr_ratio <= 1:
            raise ValueError("min_lr_ratio must be in [0,1]")
        self.accumulation_steps = accumulation_steps
        self.objective = ObjectiveConfig(**objective) if isinstance(objective, dict) else objective or ObjectiveConfig()
        if not isinstance(self.objective, ObjectiveConfig):
            raise TypeError("objective must be ObjectiveConfig or dict")
        if self.objective.name == "latent_sigreg" and prediction_weight > 0:
            if not model.config.latent_dim or batch_size < 2:
                raise ValueError("latent_sigreg training requires latent_dim > 0 and microbatch >= 2")
        self.model = model.to(device)
        self.dataset, self.device, self.precision = dataset, device, precision
        if type(paired) is not bool:
            raise ValueError("paired must be boolean")
        if paired and getattr(dataset, "pairs", None) is None:
            raise ValueError("paired batches need a dataset with pairs (pair ids and cue labels)")
        self.paired = paired
        self.stream = BatchStream(dataset, batch_size, seed, pairs=dataset.pairs if paired else None)
        params = model.parameters()
        if grouped_weight_decay:
            decay, no_decay = [], []
            for name, p in model.named_parameters():
                (no_decay if p.ndim < 2 or any(w in name for w in ("position", "query", "queries")) else decay).append(p)
            params = [{"params":decay,"weight_decay":weight_decay}, {"params":no_decay,"weight_decay":0.}]
        width_rule = None
        if width_lr_base is not None:
            # P006 width-transfer rule: the hidden and output weight matrices take lr * base_fan_in / fan_in.
            params, width_rule = width_scaled_groups(model, params if isinstance(params, list) else [{"params": list(params)}], lr, width_lr_base)
        self.optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
        def lr_factor(step):
            if scheduler == "constant": return 1.
            if step < warmup_steps: return (step+1)/max(warmup_steps,1)
            progress = min(1., (step-warmup_steps)/max(total_steps-warmup_steps-1,1))
            return float(min_lr_ratio + (1-min_lr_ratio)*.5*(1+np.cos(np.pi*progress)))
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_factor)
        self.scaler = torch.amp.GradScaler("cuda", enabled=precision == "fp16", init_scale=amp_init_scale)
        self.prediction_weight, self.policy_weight, self.clip_norm = prediction_weight, policy_weight, clip_norm
        self.step_number = 0
        self.contract = {"model": asdict(model.config), "dataset_hash": dataset.manifest_hash,
                         "dataset_windows": len(dataset), "context_length": dataset.context_length,
                         "dataset_split": dataset.split, "normalize": dataset.normalize,
                         "window_index_hash": digest_json([(r["episode_id"], s) for r, s in dataset.windows]),
                         "normalization": dataset.normalization, "seed": seed, "batch_size": batch_size,
                         "lr": lr, "weight_decay": weight_decay, "device": str(device),
                         "precision": precision, "prediction_weight": prediction_weight,
                         "objective": asdict(self.objective),
                         "policy_weight": policy_weight, "clip_norm": clip_norm,
                         "scheduler": scheduler, "warmup_steps":warmup_steps, "total_steps":total_steps,
                         "min_lr_ratio":min_lr_ratio, "grouped_weight_decay":grouped_weight_decay,
                         "accumulation_steps":accumulation_steps, "runtime": runtime_metadata(device),
                         "amp_init_scale": amp_init_scale, "amp_max_retries": amp_max_retries,
                         "code_sha256": code_fingerprint()}
        if hasattr(dataset, "training_contract"):
            # Masking, reset position and modality normalization affect both the
            # learned objective and exact resume, even when array bytes agree.
            self.contract["sequence_contract"] = dataset.training_contract
        if hasattr(dataset, "cache_stats"):
            self.contract["loader_cache_max_bytes"] = dataset.cache_stats["max_bytes"]
        self.contract["paired_batches"] = paired
        if width_rule is not None:
            # Recorded only when set, so that earlier contracts (and their exact resume) are unchanged.
            self.contract["width_lr_rule"] = width_rule
        if hasattr(dataset, "rgb_transport"):
            # Transport only: the model's inputs are identical under either transport.
            self.contract["loader_rgb_transport"] = dataset.rgb_transport
        # Validate precision request even before first training step.
        with precision_context(device, precision):
            pass

    def step(self):
        """Retry a scaled-gradient overflow on the same data and random draws.

        Only a finite optimizer update advances the schedule, EMA, or step count.
        Failed FP16 attempts back off the public GradScaler and restore sampler,
        RNG and mutable buffers. Nonfinite forward losses and unscaled FP32/BF16
        gradients remain hard errors. Retried work is counted in wall time.
        """
        self.model.train()
        start = time.perf_counter()
        retry_state = None
        if self.scaler.is_enabled():
            retry_state = (self.stream.state_dict(), rng_state(),
                           {key: value.clone() for key, value in self.model.named_buffers()})
        data_seconds = transfer_seconds = 0.
        retried_frames = 0
        for retry in range(self.amp_max_retries + 1):
            totals, frames, data_time, transfer_time = self._backward_attempt()
            data_seconds += data_time
            transfer_seconds += transfer_time
            self.scaler.unscale_(self.optimizer)
            grads = [p.grad for p in self.model.parameters() if p.grad is not None]
            if not grads:
                raise RuntimeError("objective produced no gradients")
            # Avoid mutating nonfinite gradients by clipping before AMP recovery.
            finite = bool(torch.stack([torch.isfinite(g).all() for g in grads]).all())
            if finite:
                norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip_norm, error_if_nonfinite=True)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                break
            if retry_state is None:
                raise FloatingPointError("nonfinite unscaled gradients; no optimizer update")
            old_scale = self.scaler.get_scale()
            # unscale_ recorded the Inf/NaN; step is therefore skipped by AMP.
            self.scaler.step(self.optimizer)
            self.scaler.update()
            if self.scaler.get_scale() >= old_scale:
                raise RuntimeError("GradScaler did not back off after nonfinite gradients")
            retried_frames += frames
            self.stream.load_state_dict(retry_state[0])
            restore_rng(retry_state[1])
            with torch.no_grad():
                for key, value in self.model.named_buffers():
                    value.copy_(retry_state[2][key])
            self.optimizer.zero_grad(set_to_none=True)
            if retry == self.amp_max_retries:
                raise FloatingPointError("FP16 overflow retry budget exhausted; no optimizer update")
        if self.prediction_weight > 0 and self.objective.name == "latent_sigreg":
            self.model.update_target()
        lr_used = self.optimizer.param_groups[0]["lr"]
        self.scheduler.step()
        sync(self.device)
        end = time.perf_counter()
        self.step_number += 1
        return {"step": self.step_number, "epoch": self.stream.epoch,
                **totals, "gradient_norm": float(norm), "lr": float(lr_used),
                "amp_overflow_retries": retry, "amp_scale": self.scaler.get_scale(),
                "retried_transition_frames": retried_frames,
                "data_seconds": data_seconds, "transfer_seconds": transfer_seconds,
                "compute_seconds": end-start-data_seconds-transfer_seconds, "step_seconds": end-start,
                "transition_frames": frames}

    def loss(self, batch):
        """Override only in an explicitly contracted training branch."""
        return loss_terms(self.model, batch, self.prediction_weight, self.policy_weight, self.objective)

    def _backward_attempt(self):
        self.optimizer.zero_grad(set_to_none=True)
        data_seconds = transfer_seconds = 0.
        totals, frames = {}, 0
        for _ in range(self.accumulation_steps):
            tick = time.perf_counter()
            batch = self.stream.next()
            data_seconds += time.perf_counter()-tick
            tick = time.perf_counter()
            batch = materialize_rgb({k: v.to(self.device) if torch.is_tensor(v) else v for k, v in batch.items()})
            if self.policy_weight > 0 and (not torch.isfinite(batch["actions"]).all() or batch["actions"].abs().max() > 1.00001):
                raise ValueError("tanh policy requires explicit action mapping into [-1,1]; raw coordinates/z-scores are not supported")
            sync(self.device)
            transfer_seconds += time.perf_counter()-tick
            with precision_context(self.device, self.precision):
                loss, terms = self.loss(batch)
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite loss; no optimizer step/checkpoint promoted")
            self.scaler.scale(loss/self.accumulation_steps).backward()
            for key,value in terms.items():
                totals[key] = totals.get(key,0.) + float(value.detach())/self.accumulation_steps
            processed = int(batch["actions"].shape[0]*batch["actions"].shape[1])
            valid = int(batch["transition_mask"].sum()) if "transition_mask" in batch else processed
            frames += valid
            for key, value in {
                "window_exposures": int(batch["actions"].shape[0]),
                "processed_transition_slots": processed,
                "policy_target_transitions": int(batch["policy_loss_mask"].sum()) if "policy_loss_mask" in batch else processed,
                "prediction_target_transitions": int(batch["prediction_loss_mask"].sum()) if "prediction_loss_mask" in batch else processed,
                "active_policy_target_transitions": (int(batch["policy_loss_mask"].sum()) if "policy_loss_mask" in batch else processed) if self.policy_weight > 0 else 0,
                "active_prediction_target_transitions": (int(batch["prediction_loss_mask"].sum()) if "prediction_loss_mask" in batch else processed) if self.prediction_weight > 0 else 0,
            }.items():
                totals[key] = totals.get(key, 0) + value
        return totals, frames, data_seconds, transfer_seconds

    def state_dict(self):
        """Trusted training state, separate from inference model tensors."""
        return {"schema_version":2,"step":self.step_number,"contract":self.contract,
                "optimizer":self.optimizer.state_dict(),"scheduler":self.scheduler.state_dict(),
                "scaler":self.scaler.state_dict(),"sampler":self.stream.state_dict(),"rng":rng_state()}

    def load_state_dict(self,state,*,ignore_runtime=False):
        """Restore the trainer from a trusted state; ``ignore_runtime`` accepts a state written on another host of the same
        kind (the contract is compared without its ``runtime`` entry; the continuation is exact in every other respect)."""
        strip=(lambda c:{k:v for k,v in c.items() if k!="runtime"}) if ignore_runtime else (lambda c:c)
        if state.get("schema_version") != 2 or strip(state["contract"]) != strip(self.contract):
            raise ValueError("resume contract differs (data/model/precision/runtime/training)")
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        self.scaler.load_state_dict(state["scaler"])
        self.stream.load_state_dict(state["sampler"])
        self.step_number=state["step"]
        restore_rng(state["rng"])

    def save(self, path):
        path = Path(path)
        if path.exists():
            raise FileExistsError(path)
        state = {**self.state_dict(), "model":self.model.state_dict()}
        # Exclusive final creation. Interrupted writes are never silently accepted on retry.
        with path.open("xb") as f:
            torch.save(state, f)

    def resume(self, path):
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state.get("schema_version") != 2 or state["contract"] != self.contract:
            raise ValueError("resume contract differs (data/model/precision/runtime/training)")
        self.model.load_state_dict(state["model"])
        self.load_state_dict(state)


def run_training(dataset, model_config, output, *, steps=20, warmup=3, resume=None, **kwargs):
    if steps <= warmup or warmup < 0:
        raise ValueError("steps must exceed nonnegative warmup")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    seed_all(kwargs.get("seed", 0))
    device = kwargs.get("device", "cpu")
    with RSSMonitor() as rss:
        trainer = Trainer(AistheionModel(model_config), dataset, **kwargs)
        if resume:
            trainer.resume(resume)
        sync(device)
        initialized = time.perf_counter()
        if torch.device(device).type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        rows = []
        with (output / "metrics.jsonl").open("x", encoding="utf-8") as f:
            for _ in range(steps):
                row = trainer.step()
                rows.append(row)
                f.write(json.dumps(row, allow_nan=False) + "\n")
                f.flush()
        save_start = time.perf_counter()
        trainer.save(output / "checkpoint.pt")
        save_seconds = time.perf_counter() - save_start
    steady = rows[warmup:]
    timings = [r["step_seconds"] for r in steady]
    seconds = sum(timings)
    metadata = runtime_metadata(device)
    profile = {"schema_version": 1, "status": "run-complete", "scope": "single-process-eager",
               "evidence_tier": dataset.manifest["evidence_tier"], "contract": trainer.contract,
               "runtime": metadata, "unique_total_parameters": unique_parameters(trainer.model),
               "initialization_seconds": initialized-started, "checkpoint_seconds": save_seconds,
               "checkpoint_bytes": (output / "checkpoint.pt").stat().st_size,
               "warmup_steps_excluded": warmup, "measured_steps": len(steady),
               "mean_step_seconds": statistics.mean(timings), "median_step_seconds": statistics.median(timings),
               "p90_step_seconds": float(np.quantile(timings, .9)),
               "transition_frames_per_second": sum(r["transition_frames"] for r in steady)/seconds,
               "mean_data_seconds": statistics.mean(r["data_seconds"] for r in steady),
               "mean_transfer_seconds": statistics.mean(r["transfer_seconds"] for r in steady),
               "mean_compute_seconds": statistics.mean(r["compute_seconds"] for r in steady),
               "rss_start_bytes": rss.start_rss, "rss_peak_sampled_bytes": rss.peak,
               "rss_sample_interval_seconds": .005,
               "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if torch.device(device).type == "cuda" else None,
               "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(device) if torch.device(device).type == "cuda" else None,
               "first_loss": rows[0]["total"], "last_loss": rows[-1]["total"],
               "final_step": trainer.step_number, "compile": False, "workers": 0,
               "scientific_conclusion": "none; engineering execution only"}
    profile["profile_hash"] = digest_json(profile)
    write_json(output / "profile.json", profile)
    write_json(output / "run.json", {"status": "run-complete",
               "contract": trainer.contract, "resume_parent": str(resume) if resume else None,
               "profile_hash": profile["profile_hash"]})
    return profile
