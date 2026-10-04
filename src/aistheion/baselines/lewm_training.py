"""Recoverable training around the pinned LeWM model and objective.

This is an instrumented single-process adapter, not the original Lightning
trainer. Data-order and checkpoint semantics are explicit and independently
testable. Importing this module performs no network access or training.
"""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
import hashlib
import importlib.metadata
import importlib.util
import json
import math
from pathlib import Path
import random
import time
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from aistheion.training.checkpoints import load_snapshot, load_weights, save_snapshot, verify_snapshot


def source_adapter():
    """Use this checkout's already audited author-module constructor."""
    path = Path(__file__).resolve().parents[3] / "scripts" / "validate_lewm_model_gpu.py"
    spec = importlib.util.spec_from_file_location("_lewm_training_source_adapter", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def capture_rng():
    name, values, position, has_gauss, cached = np.random.get_state()
    return {"python": random.getstate(), "torch": torch.get_rng_state(),
            "numpy": [name, values.tolist(), position, has_gauss, cached],
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state):
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])
    name, values, position, has_gauss, cached = state["numpy"]
    np.random.set_state((name, np.asarray(values, dtype=np.uint32), position, has_gauss, cached))
    if state["cuda"]:
        if not torch.cuda.is_available() or len(state["cuda"]) != torch.cuda.device_count():
            raise ValueError("CUDA RNG device count differs from the recovery contract")
        torch.cuda.set_rng_state_all(state["cuda"])


@contextmanager
def isolated_evaluation(bundle, seed=1701):
    """Evaluation cannot consume training RNG or alter BatchNorm/dropout mode."""
    state = capture_rng()
    modes = {name: module.training for name, module in bundle.named_modules()}
    try:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        bundle.eval()
        with torch.no_grad():
            yield
    finally:
        for name, module in bundle.named_modules():
            module.training = modes[name]
        restore_rng(state)


class ClipSampler:
    """Explicit equivalent of the seeded split and single-worker loader order.

    Split fractions use torch/stable-pretraining round-robin rounding. The same
    generator drives the split, DataLoader base-seed draw and RandomSampler.
    Each epoch drops its incomplete last batch. Prefetch/workers are absent.
    """
    def __init__(self, clip_count, batch_size, seed=0, train_fraction=0.9):
        if clip_count < 2 or batch_size < 2 or not 0 < train_fraction < 1:
            raise ValueError("invalid clip count, batch size or train fraction")
        self.clip_count, self.batch_size = int(clip_count), int(batch_size)
        self.generator = torch.Generator().manual_seed(seed)
        sizes = [math.floor(clip_count * train_fraction), math.floor(clip_count * (1 - train_fraction))]
        for index in range(clip_count - sum(sizes)):
            sizes[index % 2] += 1
        permutation = torch.randperm(clip_count, generator=self.generator)
        self.train_indices, self.dev_indices = permutation[:sizes[0]], permutation[sizes[0]:]
        if len(self.train_indices) < batch_size or len(self.dev_indices) < 2:
            raise ValueError("split must support one complete training batch and two dev clips")
        self.epoch, self.cursor, self.order = -1, 0, torch.empty(0, dtype=torch.int64)
        self._next_epoch()

    @property
    def batches_per_epoch(self):
        return len(self.train_indices) // self.batch_size

    def _next_epoch(self):
        if self.epoch >= 0:
            # RandomSampler consumes this empty-tail permutation on exhaustion.
            torch.randperm(len(self.train_indices), generator=self.generator)
        torch.empty((), dtype=torch.int64).random_(generator=self.generator)
        self.order = torch.randperm(len(self.train_indices), generator=self.generator)
        self.epoch += 1
        self.cursor = 0

    def next(self):
        if self.cursor + self.batch_size > len(self.order):
            self._next_epoch()
        positions = self.order[self.cursor:self.cursor + self.batch_size]
        self.cursor += self.batch_size
        return self.train_indices[positions].tolist()

    def identity(self):
        return {"clip_count": self.clip_count, "batch_size": self.batch_size,
                "train_clips": len(self.train_indices), "dev_clips": len(self.dev_indices),
                "batches_per_epoch": self.batches_per_epoch,
                "train_index_sha256": hashlib.sha256(self.train_indices.numpy().tobytes()).hexdigest(),
                "dev_index_sha256": hashlib.sha256(self.dev_indices.numpy().tobytes()).hexdigest(),
                "split_unit": "overlapping source clips", "episode_disjoint": False,
                "normalization_fit_before_split": True}

    def state_dict(self):
        return {"identity": self.identity(), "epoch": self.epoch, "cursor": self.cursor,
                "order": self.order, "generator": self.generator.get_state()}

    def load_state_dict(self, state):
        if state["identity"] != self.identity():
            raise ValueError("sampler split/batch identity differs")
        order = state["order"]
        if (order.dtype != torch.int64 or tuple(order.shape) != (len(self.train_indices),)
                or not torch.equal(order.sort().values, torch.arange(len(order)))
                or type(state["epoch"]) is not int or state["epoch"] < 0
                or type(state["cursor"]) is not int
                or not 0 <= state["cursor"] <= len(order)
                or state["cursor"] % self.batch_size):
            raise ValueError("invalid sampler recovery state")
        self.order, self.cursor, self.epoch = order.clone(), state["cursor"], state["epoch"]
        self.generator.set_state(state["generator"])


class SourceWarmupCosine(torch.optim.lr_scheduler.LRScheduler):
    """SPT 0.1.6 closed-form schedule, stepped after each optimizer update.

    Upstream metadata says interval=epoch, but Module.training_step manually
    calls scheduler.step() on every optimizer update. The initial LR is zero.
    A bounded diagnostic stop must not redefine the full schedule horizon.
    """
    def __init__(self, optimizer, max_steps, warmup_steps=None):
        self.max_steps = int(max_steps)
        self.warmup_steps = max(1, int(0.01 * max_steps)) if warmup_steps is None else int(warmup_steps)
        if not 1 <= self.warmup_steps < self.max_steps:
            raise ValueError("schedule requires 1 <= warmup_steps < max_steps")
        super().__init__(optimizer)

    def get_lr(self):
        if self.last_epoch < self.warmup_steps:
            factor = self.last_epoch / self.warmup_steps
        else:
            factor = (1 + math.cos(math.pi * (self.last_epoch - self.warmup_steps)
                                   / (self.max_steps - self.warmup_steps))) / 2
        return [base * factor for base in self.base_lrs]


class TrainingAdapter:
    """Single-device FP32/BF16 learning with strict, complete recovery state."""
    def __init__(self, model, regularizer, author_forward, sampler, contract, device="cpu"):
        self.device = torch.device(device)
        self.bundle = nn.ModuleDict({"model": model, "sigreg": regularizer}).to(self.device).train()
        self.model, self.regularizer = self.bundle["model"], self.bundle["sigreg"]
        self.forward, self.sampler, self.contract, self.step_count = author_forward, sampler, contract, 0
        train = contract["training"]
        self.precision = train["precision"]
        if self.precision not in {"float32", "bf16-mixed"}:
            raise ValueError("only FP32 and BF16 mixed precision are registered")
        if self.precision == "bf16-mixed" and self.device.type == "cuda" and not torch.cuda.is_bf16_supported():
            raise ValueError("CUDA device does not support BF16")
        self.clip = train["gradient_clip_norm"]
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=train["base_lr"],
                                          weight_decay=train["weight_decay"], foreach=False)
        self.scheduler = SourceWarmupCosine(self.optimizer, train["schedule_steps"], train["warmup_steps"])
        self.wrapper = SimpleNamespace(model=self.model, sigreg=self.regularizer, log_dict=lambda *a, **k: None)
        self.cfg = SimpleNamespace(wm=SimpleNamespace(history_size=3, num_preds=1),
                                   loss=SimpleNamespace(sigreg=SimpleNamespace(weight=0.09)))

    def _context(self):
        return (torch.autocast(self.device.type, dtype=torch.bfloat16)
                if self.precision == "bf16-mixed" else nullcontext())

    def _forward(self, batch, stage):
        # Author forward mutates its dictionary; do not mutate the caller's map.
        inputs = {key: value.to(self.device) for key, value in batch.items()}
        with self._context():
            return self.forward(self.wrapper, inputs, stage, self.cfg)

    def update(self, batch):
        if self.step_count >= self.contract["training"]["schedule_steps"]:
            raise ValueError("schedule exhausted; create a new explicit training contract")
        self.bundle.train()
        self.optimizer.zero_grad(set_to_none=True)
        lr = self.optimizer.param_groups[0]["lr"]
        output = self._forward(batch, "fit")
        if not bool(torch.isfinite(output["loss"])):
            raise FloatingPointError("nonfinite author loss")
        output["loss"].backward()
        active = [parameter for parameter in self.model.parameters() if parameter.grad is not None]
        if not active or not all(bool(torch.isfinite(p.grad).all()) for p in active):
            raise FloatingPointError("nonfinite or absent author gradients")
        norm = torch.nn.utils.clip_grad_norm_(active, self.clip, error_if_nonfinite=True)
        self.optimizer.step()
        self.scheduler.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.step_count += 1
        return {"step": self.step_count, "learning_rate": lr,
                "next_learning_rate": self.optimizer.param_groups[0]["lr"],
                "gradient_norm": float(norm), **{key: float(output[key].detach())
                for key in ("loss", "pred_loss", "sigreg_loss")}}

    def evaluate(self, batches, seed=1701):
        results, counts = [], []
        with isolated_evaluation(self.bundle, seed):
            for batch in batches:
                output = self._forward(batch, "validate")
                values = {key: float(output[key]) for key in ("loss", "pred_loss", "sigreg_loss")}
                if not all(math.isfinite(value) for value in values.values()):
                    raise FloatingPointError("nonfinite validation objective")
                results.append(values)
                counts.append(len(batch["pixels"]))
        if not results:
            raise ValueError("evaluation needs at least one batch")
        return {"batches": len(results), "clips": sum(counts),
                "batch_size_sensitive_statistic": True,
                **{key: sum(row[key] * count for row, count in zip(results, counts)) / sum(counts)
                   for key in results[0]}}

    def save(self, root):
        return save_snapshot(root, step=self.step_count, model=self.bundle, config=self.contract,
                             trainer_state={"schema_version": 1, "step": self.step_count,
                             "contract": self.contract, "optimizer": self.optimizer.state_dict(),
                             "scheduler": self.scheduler.state_dict(), "sampler": self.sampler.state_dict(),
                             "rng": capture_rng(), "scaler": None})

    def save_and_sync(self, root, sync=None):
        """Keep serialization and optional transport outside the training RNG.

        Imports, upload retries and injected transport implementations may draw
        random values. The checkpoint captures the state that the next update
        will actually see, including when a sync failure leaves a local spool.
        """
        rng = capture_rng()
        started = time.perf_counter()
        try:
            snapshot = self.save(root)
            saved = time.perf_counter()
            receipt = sync(snapshot) if sync is not None else None
            return {"snapshot": snapshot, "save_seconds": saved - started,
                    "sync_seconds": time.perf_counter() - saved, "hub_receipt": receipt}
        finally:
            restore_rng(rng)

    def resume(self, snapshot):
        state = load_snapshot(snapshot, self.bundle, trusted=True, expected_config=self.contract)
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        self.sampler.load_state_dict(state["sampler"])
        if state["scaler"] is not None or state["step"] != self.scheduler.last_epoch:
            raise ValueError("scheduler/scaler recovery state inconsistent with step")
        self.step_count = state["step"]
        restore_rng(state["rng"])


def load_snapshot_for_evaluation(snapshot, source_dir, device="cuda"):
    """Return (author JEPA in eval mode, normalization, contract), no pickle.

    The actor must apply the explicit normalization before stacking five raw
    relative actions. Pixel preprocessing is exposed separately below.
    Constructor and model implementation versions must match the checkpoint.
    Device and numerical runtime settings remain explicit evaluation choices;
    this loader does not promise bitwise equality across evaluation devices.
    """
    verify_snapshot(snapshot)
    config = json.loads((Path(snapshot) / "config.json").read_text(encoding="utf-8"))
    if config.get("adapter") != "lewm-instrumented-v1":
        raise ValueError("not a registered LeWM instrumented checkpoint")
    constructor = Path(__file__).resolve().parents[3] / "scripts" / "validate_lewm_model_gpu.py"
    if constructor.is_symlink() or config.get("constructor_sha256") != sha256(constructor):
        raise ValueError("evaluation constructor source differs from checkpoint")
    versions = config.get("runtime", {}).get("packages", {})
    for name in ("torch", "torchvision", "transformers", "einops"):
        expected = versions.get(name)
        try:
            actual = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            actual = None
        if not isinstance(expected, str) or not expected or expected != actual:
            raise ValueError("evaluation model dependency differs from checkpoint: " + name)
    probe = source_adapter()
    source = probe.fidelity.audit_source(Path(source_dir), "hdf5")
    if not source["verified_recipe_files"] or config["source_commit"] != source["commit"]:
        raise ValueError("evaluation source identity differs")
    model, regularizer, _ = probe.build_author_model(Path(source_dir))
    bundle = nn.ModuleDict({"model": model, "sigreg": regularizer})
    loaded_config = load_weights(snapshot, bundle)
    if loaded_config != config:
        raise ValueError("checkpoint config changed during evaluation loading")
    bundle.to(device).eval()
    return model, config["normalization"], config


def preprocess_author_pixels(pixels):
    """Convert uint8 [T,C,H,W] to the registered RGB224 ImageNet input."""
    return source_adapter().preprocess_pixels(pixels)
