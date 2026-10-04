"""Bounded CUDA latent-objective/control correctness; engineering evidence only.

Checkpoint tensors and fixture data stay in --scratch. Only scalar metadata is
written under --output, which is the directory intended for collection to a PC.
This script never allocates a remote runtime, uploads a model, or contacts a service.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
from torch.nn import functional as F
from torch.utils.data import default_collate

from validate_gpu import configuration as base_configuration, exact_resume
from aistheion.control import (LatentMPCConfig, LatentMPCController,
                                     encode_goal, plan_latent)
from aistheion.data import WindowDataset
from aistheion.fixtures import generate_fixture_dataset
from aistheion.models import ModelConfig, AistheionModel
from aistheion.models.objectives import ObjectiveConfig, loss_terms
from aistheion.training.checkpoints import load_weights
from aistheion.training.engine import precision_context, runtime_metadata, seed_all
from aistheion.training.run import run_experiment


def require_cuda(precisions):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; CPU execution cannot satisfy this validation")
    if "bf16" in precisions and not torch.cuda.is_bf16_supported():
        raise RuntimeError("the required BF16 checks need a CUDA device with BF16 support")


def configuration(manifest, precision, target, temporal="hybrid", steps=4):
    if precision not in {"fp32", "bf16"} or target not in {"online", "stopgrad", "ema"}:
        raise ValueError("unsupported precision or target mode")
    if temporal not in {"attention", "gru", "hybrid"}:
        raise ValueError("unsupported temporal architecture")
    if type(steps) is not int or steps < 4 or steps % 2:
        raise ValueError("steps must be even and at least four for a nonempty resume continuation")
    cfg = base_configuration(manifest, "cuda", precision, temporal)
    cfg["data"].update(context_length=4, stride=4, normalize=False)
    cfg["model"].update(width=32, heads=4, spatial_layers=1, temporal_layers=2,
                         latent_dim=24, latent_hidden_dim=64, target_mode=target,
                         ema_decay=.99)
    cfg["stage"].update(name="latent_pretrain", prediction_weight=1., policy_weight=0.)
    cfg["objective"] = {"name": "latent_sigreg", "sigreg_weight": .09,
                         "sigreg_knots": 17, "sigreg_projections": 1024,
                         "action_conditioning": True}
    cfg["train"].update(steps=steps, batch_size=4, accumulation_steps=2,
                         eval_every=steps // 2, checkpoint_every=steps // 2,
                         eval_batches=2, profile_warmup=1)
    cfg["scheduler"]["warmup_steps"] = 1
    # The suite is local to an already allocated host. No remote persistence or
    # telemetry can be enabled by ambient credentials or inherited config.
    cfg["checkpoint"]["enabled"] = False
    cfg["tracking"].update(mode="disabled", resume=False)
    cfg["resume"] = cfg["weights_from"] = None
    return cfg


def fixture_batch(manifest, device):
    dataset = WindowDataset(manifest, "train", 4, normalize=False, stride=4)
    batch = default_collate([dataset[index] for index in range(4)])
    return {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}


def gradient_checks(model, batch, precision, objective):
    """Check candidate-action dependence and the selected target-gradient contract."""
    model.train()
    model.zero_grad(set_to_none=True)
    data = {key: value.clone() if torch.is_tensor(value) else value for key, value in batch.items()}
    data["actions"] = data["actions"].detach().requires_grad_(True)
    with precision_context(data["rgb"].device, precision):
        out = model.forward_latent(data["rgb"], data["proprio"], data["actions"])
        prediction = F.mse_loss(out["next_latent"].float(), out["target_latent"].float())
    online = model.config.target_mode == "online"
    if out["target_latent"].requires_grad != online:
        raise AssertionError("target requires_grad differs from the selected target contract")
    target_gradient = None
    if online:
        target_grad = torch.autograd.grad(prediction, out["target_latent"], retain_graph=True)[0]
        if not torch.isfinite(target_grad).all() or target_grad.abs().sum() <= 0:
            raise AssertionError("online prediction target lacks a finite nonzero gradient")
        target_gradient = float(target_grad.float().norm())
    action_gradient = torch.autograd.grad(out["next_latent"][:, -1].float().square().mean(),
                                         data["actions"])[0][:, -1]
    if not torch.isfinite(action_gradient).all() or action_gradient.abs().sum() <= 0:
        raise AssertionError("current candidate action lacks a finite nonzero dynamics gradient")
    with precision_context(data["rgb"].device, precision):
        disabled = model.forward_latent(data["rgb"], data["proprio"], data["actions"],
                                         action_conditioning=False)
    disabled_gradient = torch.autograd.grad(disabled["next_latent"][:, -1].float().square().mean(),
                                           data["actions"])[0][:, -1]
    if torch.count_nonzero(disabled_gradient):
        raise AssertionError("disabled current candidate action still influences the predictor")
    with precision_context(data["rgb"].device, precision):
        loss, terms = loss_terms(model, data, 1., 0., objective)
    if loss.dtype != torch.float32 or terms["sigreg"].dtype != torch.float32 or not torch.isfinite(loss):
        raise AssertionError("latent objective and SIGReg must reduce to finite FP32 scalars")
    loss.backward()
    active = 0
    for name, parameter in model.named_parameters():
        inactive = name.startswith(("policy.", "pixel_head.", "proprio_head.", "target_"))
        if inactive:
            if parameter.grad is not None:
                raise AssertionError(f"inactive/target parameter unexpectedly has a gradient: {name}")
        else:
            if parameter.grad is None or not torch.isfinite(parameter.grad).all():
                raise AssertionError(f"active parameter has no finite gradient: {name}")
            active += 1
    model.zero_grad(set_to_none=True)
    return {"target_requires_grad": online, "target_gradient_norm": target_gradient,
            "candidate_action_gradient_norm": float(action_gradient.float().norm()),
            "disabled_candidate_gradient_exactly_zero": True,
            "active_parameter_tensors_checked": active, "inactive_and_target_gradients_absent": True,
            "sigreg_fp32_finite": True}


@torch.no_grad()
def causal_checks(model, batch):
    model.eval()
    keys = ("rgb", "proprio", "actions")
    data = {key: batch[key] for key in keys}
    original = model.forward_latent(**data)
    changed = {key: value.clone() for key, value in data.items()}
    changed["rgb"][:, 2:] = 1 - changed["rgb"][:, 2:]
    changed["proprio"][:, 2:] += 5
    changed["actions"][:, 1:] *= -1
    altered = model.forward_latent(**changed)
    torch.testing.assert_close(original["policy"][:, :2], altered["policy"][:, :2], atol=2e-6, rtol=2e-6)
    changed = {key: value.clone() for key, value in data.items()}
    changed["rgb"][1:, 1:] = 1 - changed["rgb"][1:, 1:]
    altered = model.forward_latent(**changed)
    torch.testing.assert_close(original["policy"][0], altered["policy"][0], atol=2e-6, rtol=2e-6)
    return {"future_observation_and_current_action_excluded_from_actor": True,
            "other_examples_target_frames_excluded_from_actor": True,
            "information_check_precision": "fp32", "atol": 2e-6, "rtol": 2e-6}


@torch.no_grad()
def control_checks(model, batch):
    """Finite learned-fixture planner/interface checks; no environment success claim."""
    model.eval()
    device = batch["rgb"].device
    previous = torch.zeros(1, 1, model.config.action_dim, device=device)
    belief, _, _ = model.observe(batch["rgb"][:1, :1], batch["proprio"][:1, :1], previous)
    # This fixture's final image is explicitly supplied as an allowed goal.
    # It is encoded separately and never supplied to the observation backbone.
    goal = encode_goal(model, batch["rgb"][0, -1])
    config = LatentMPCConfig(horizon=2, candidates=16, elites=4, iterations=2, seed=29)
    before_rng = torch.cuda.get_rng_state(device).clone() if device.type == "cuda" else torch.get_rng_state().clone()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    plan = plan_latent(model, belief[:, 0], goal, config)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    repeated = plan_latent(model, belief[:, 0], goal, config)
    after_rng = torch.cuda.get_rng_state(device) if device.type == "cuda" else torch.get_rng_state()
    if not torch.equal(before_rng, after_rng) or not torch.equal(plan.actions, repeated.actions):
        raise AssertionError("planner seed determinism/private RNG contract failed")
    if not math.isfinite(plan.total_cost) or plan.actions.abs().max() > 1 or not torch.isfinite(plan.predicted_latents).all():
        raise AssertionError("trained-fixture latent plan is nonfinite or out of bounds")
    model.train()
    try:
        plan_latent(model, belief[:, 0], goal, config)
    except ValueError as exc:
        if "eval" not in str(exc):
            raise
    else:
        raise AssertionError("training-mode model was accepted by the planner")
    finally:
        model.eval()
    controller = LatentMPCController(model, config)
    controller.reset("engineering-fixture", batch["rgb"][0, -1])
    def observation(index):
        return {"rgb": (batch["rgb"][0, index].cpu() * 255).round().to(torch.uint8).numpy(),
                "proprio": batch["proprio"][0, index].cpu().numpy(), "timestamp": float(index),
                "episode_id": "engineering-fixture", "step_id": index}
    first = controller.act(observation(0))
    try:
        controller.act(observation(1))
    except RuntimeError:
        pass
    else:
        raise AssertionError("controller advanced before actual-action confirmation")
    # Interface-only replay. No physical execution or task success is implied.
    controller.record_executed_action(torch.zeros(model.config.action_dim, device=device))
    second = controller.act(observation(1))
    if first.execution_steps != 1 or second.execution_steps != 1:
        raise AssertionError("controller did not return one-action decisions")
    return {"finite_latent_plan": True, "eval_contract_checked": True,
            "private_rng_and_repeat_determinism": True, "one_action_confirmation_contract": True,
            "planner_seconds": elapsed, "evaluated_sequences": plan.evaluated_sequences,
            "predicted_transitions": plan.predicted_transitions, "predicted_cost": plan.total_cost,
            "goal_cost": plan.goal_cost, "action_cost": plan.action_cost,
            "control_success_evaluated": False, "environment_executed": False,
            "goal_source": "explicit_fixture_final_image", "planner_precision": "fp32"}


def write_report(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    # The suite owns its freshly created directory. Replace only this run's
    # progress report; checkpoints and historical output paths are never touched.
    temporary = path.with_suffix(".partial.json")
    with temporary.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
    os.replace(temporary, path)


def run_suite(output, scratch, *, targets=("online", "stopgrad", "ema"),
              precisions=("fp32", "bf16"), temporal="hybrid", steps=4):
    targets, precisions = tuple(targets), tuple(precisions)
    if not targets or len(set(targets)) != len(targets) or not set(targets) <= {"online", "stopgrad", "ema"}:
        raise ValueError("targets must be distinct online/stopgrad/ema values")
    if not precisions or len(set(precisions)) != len(precisions) or not set(precisions) <= {"fp32", "bf16"}:
        raise ValueError("precisions must be distinct fp32/bf16 values")
    require_cuda(precisions)
    # Validate settings before creating either directory.
    configuration("unused-manifest", precisions[0], targets[0], temporal, steps)
    output, scratch = Path(output).resolve(), Path(scratch).resolve()
    if output == scratch or output in scratch.parents or scratch in output.parents:
        raise ValueError("metadata output and tensor scratch must be separate non-nested directories")
    if output.exists() or scratch.exists():
        raise FileExistsError("validation requires new output and scratch directories")
    output.mkdir(parents=True, exist_ok=False)
    scratch.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    report = {"schema_version": 1, "evidence_tier": "engineering_fixture",
              "status": "running", "device": "cuda", "research_conclusion": None,
              "control_success_evaluated": False, "all_passed": False,
              "utc": datetime.now(timezone.utc).isoformat(), "runtime": runtime_metadata("cuda"),
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "required_targets": list(targets), "required_precisions": list(precisions),
              "temporal": temporal, "checks": []}
    try:
        manifest = generate_fixture_dataset(scratch / "fixture", episodes=16, horizon=12, seed=7)
        for target in targets:
            for precision in precisions:
                name = f"{temporal}-{target}-{precision}"
                report["active_check"] = name
                write_report(output / "status.json", report)
                cfg = configuration(manifest, precision, target, temporal, steps)
                original, profile = run_experiment(cfg, scratch / name)
                rows = [json.loads(line) for line in (original / "metrics.jsonl").read_text().splitlines()]
                if len(rows) != steps or any(row["step"] != index + 1 or not math.isfinite(row["total"]) for index, row in enumerate(rows)):
                    raise AssertionError("finite optimizer update count differs from the requested steps")
                check = {"target_mode": target, "precision": precision, "temporal": temporal,
                         "finite_optimizer_updates": steps, "microbatch": 4, "accumulation_steps": 2,
                         "peak_allocated_bytes": profile["cuda_peak_allocated_bytes"],
                         "peak_reserved_bytes": profile["cuda_peak_reserved_bytes"],
                         "transition_frames_per_second": profile["transition_frames_per_second"],
                         "unique_total_parameters": profile["unique_total_parameters"]}
                check.update(exact_resume(cfg, scratch / (name + "-resumed"), original, checkpoint_step=steps // 2))
                subject = AistheionModel(ModelConfig(**cfg["model"])).to("cuda")
                load_weights(original / "checkpoints" / f"step_{steps:08d}", subject)
                count = int(subject.target_updates) if target == "ema" else None
                if target == "ema" and count != steps:
                    raise AssertionError("EMA target update count does not equal optimizer update count")
                check["ema_updates"] = count
                seed_all(113)
                batch = fixture_batch(manifest, "cuda")
                check["gradients"] = gradient_checks(subject, batch, precision, ObjectiveConfig(**cfg["objective"]))
                check["causality"] = causal_checks(subject, batch)
                check["control"] = control_checks(subject, batch)
                if target == "ema" and int(subject.target_updates) != count:
                    raise AssertionError("validation or planning mutated the EMA update counter")
                check["passed"] = True
                write_report(output / "checks" / name / "status.json", check)
                report["checks"].append(check)
                print(json.dumps({"check": name, "passed": True, "finite_updates": steps}), flush=True)
                del subject, batch
                torch.cuda.empty_cache()
        report.update(status="complete", all_passed=True, active_check=None)
    except Exception as exc:
        report.update(status="failed", error_type=type(exc).__name__)
        raise
    finally:
        write_report(output / "status.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, help="New metadata-only report directory")
    parser.add_argument("--scratch", required=True, help="Separate new remote-local fixture/checkpoint directory")
    parser.add_argument("--targets", default="online,stopgrad,ema")
    parser.add_argument("--precisions", default="fp32,bf16")
    parser.add_argument("--temporal", choices=("attention", "gru", "hybrid"), default="hybrid")
    parser.add_argument("--steps", type=int, default=4)
    args = parser.parse_args()
    report = run_suite(args.output, args.scratch, targets=args.targets.split(","),
                       precisions=args.precisions.split(","), temporal=args.temporal, steps=args.steps)
    print(json.dumps({"all_passed": report["all_passed"], "checks": len(report["checks"]),
                      "evidence_tier": report["evidence_tier"], "research_conclusion": None}))


if __name__ == "__main__":
    main()
