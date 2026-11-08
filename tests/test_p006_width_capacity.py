"""P006 capacity options: the pixel head that is not kept, and the width-transfer learning-rate rule."""
import pytest
import torch

from aistheion.fixtures import generate_fixture_dataset
from aistheion.data import ResetEpisodeDataset
from aistheion.model import ModelConfig, AistheionModel
from aistheion.models.objectives import ObjectiveConfig, latent_loss_terms
from aistheion.training.engine import Trainer, width_lr_multipliers
from aistheion.training.run import validate_config

# The recipe-of-record options that touch the policy path: running standardization, the standardized cue register,
# the discretized head and the fp32 pool path.
RECIPE = dict(image_size=32, patch_size=8, proprio_dim=2, action_dim=2, width=16, heads=2, spatial_layers=1,
              temporal_layers=1, latent_dim=16, latent_hidden_dim=32, vision_pool="attention",
              vision_standardization="running", cue_register=True, cue_register_standardize=True,
              policy_head="discretized", fp32_pool_path=True)


@pytest.fixture
def dataset(tmp_path):
    manifest = generate_fixture_dataset(tmp_path / "data", episodes=10, horizon=8, seed=55)
    return ResetEpisodeDataset(manifest, "train", 10, prefix_steps=2, normalize_proprio=True, normalize_actions=False)


def without_pixel_head(state):
    return {k: v for k, v in state.items() if not k.startswith("pixel_head.")}


def test_pixel_head_none_keeps_every_other_module_at_the_seeded_initialization():
    torch.manual_seed(11)
    linear = AistheionModel(ModelConfig(**RECIPE, pixel_head="linear"))
    torch.manual_seed(11)
    none = AistheionModel(ModelConfig(**RECIPE, pixel_head="none"))
    assert none.pixel_head is None
    a, b = without_pixel_head(linear.state_dict()), none.state_dict()
    assert set(a) == set(b) and not any(k.startswith("pixel_head.") for k in b)
    for key in a:
        assert torch.equal(a[key], b[key]), key
    assert sum(p.numel() for p in linear.parameters()) - sum(p.numel() for p in none.parameters()) == 16 * 3 * 32 * 32 + 3 * 32 * 32


def test_pixel_head_none_trains_behavior_cloning_bit_for_bit_like_the_linear_head(dataset):
    results = {}
    for head in ("linear", "none"):
        torch.manual_seed(5)
        model = AistheionModel(ModelConfig(**RECIPE, pixel_head=head))
        trainer = Trainer(model, dataset, seed=7, batch_size=4, lr=1e-3, prediction_weight=0.0, policy_weight=1.0,
                          grouped_weight_decay=True, scheduler="cosine", warmup_steps=1, total_steps=4)
        rows = [{k: v for k, v in trainer.step().items() if k in ("total", "bc", "gradient_norm", "lr")} for _ in range(3)]
        results[head] = (rows, without_pixel_head(model.state_dict()))
    assert results["linear"][0] == results["none"][0]
    for key, value in results["linear"][1].items():
        assert torch.equal(value, results["none"][1][key]), key


def test_pixel_head_none_refuses_every_pixel_path(dataset):
    model = AistheionModel(ModelConfig(**RECIPE, pixel_head="none"))
    with pytest.raises(ValueError, match="no pixel head"):
        model.imagine(torch.zeros(2, 16), torch.zeros(2, 1, 2))
    batch = next(iter(torch.utils.data.DataLoader(dataset, batch_size=2)))
    with pytest.raises(ValueError, match="pixel head"):
        latent_loss_terms(model, batch, 1.0, 0.0, ObjectiveConfig(name="latent_sigreg", pixel_weight=1.0))
    with pytest.raises(ValueError, match="pixel_head='none'"):
        validate_config(minimal_config(model={"pixel_head": "none"}, stage={"name": "joint_debug", "prediction_weight": 1.0, "policy_weight": 1.0}))
    validate_config(minimal_config(model={"pixel_head": "none"}))


def minimal_config(model=None, stage=None, optimizer=None):
    return {"stage": stage or {"name": "behavior_cloning", "prediction_weight": 0.0, "policy_weight": 1.0},
            "objective": {"name": "pixel"}, "model": {"width": 64, **(model or {})},
            "train": {"steps": 10, "batch_size": 8, "accumulation_steps": 1, "eval_every": 5, "checkpoint_every": 5,
                      "eval_batches": 2, "profile_warmup": 1},
            "optimizer": {"name": "adamw", **(optimizer or {})}, "checkpoint": {"enabled": False, "repo_id": None},
            "tracking": {"resume": False}}


def test_width_lr_base_is_validated():
    validate_config(minimal_config(optimizer={"width_lr_base": 64}))
    for bad in (0, -64, 64.0, "64", True):
        with pytest.raises(ValueError, match="width_lr_base"):
            validate_config(minimal_config(optimizer={"width_lr_base": bad}))


def test_width_lr_multipliers_scale_the_matrices_whose_fan_in_grows():
    model = AistheionModel(ModelConfig(**{**RECIPE, "width": 64}, pixel_head="none"))
    assert width_lr_multipliers(model, 64) == {}
    before = torch.random.get_rng_state()
    multipliers = width_lr_multipliers(model, 16)
    assert torch.equal(torch.random.get_rng_state(), before)
    linear = {n + ".weight": m for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)}
    # hidden and output weights (fan-in a multiple of the width): base_fan_in / fan_in
    for name in ("backbone.temporal.0.mixer.qkv.weight", "policy.net.0.weight", "policy.net.2.weight", "register_proj.weight"):
        if name in linear:
            assert multipliers[name] == pytest.approx(0.25), name
    assert multipliers["transition.0.weight"] == pytest.approx((16 + 2) / (64 + 2))
    # fixed fan-in input maps and every non-Linear parameter keep the base rate
    for name in ("fusion.proprio.weight", "fusion.past_action.weight"):
        assert name not in multipliers
    assert not any(name.startswith("vision.patch") or name.endswith(".bias") for name in multipliers)
    assert set(multipliers) <= set(linear)
    assert all(0 < f < 1 for f in multipliers.values())


def test_width_lr_rule_at_the_base_width_is_the_identity(dataset):
    results = {}
    for base in (None, 16):
        torch.manual_seed(5)
        model = AistheionModel(ModelConfig(**RECIPE, pixel_head="none"))
        trainer = Trainer(model, dataset, seed=7, batch_size=4, lr=1e-3, prediction_weight=0.0, policy_weight=1.0,
                          grouped_weight_decay=True, scheduler="cosine", warmup_steps=1, total_steps=4, width_lr_base=base)
        assert ("width_lr_rule" in trainer.contract) == (base is not None)
        rows = [{k: v for k, v in trainer.step().items() if k in ("total", "bc", "gradient_norm", "lr")} for _ in range(3)]
        results[base] = (rows, model.state_dict())
    assert results[None][0] == results[16][0]
    for key, value in results[None][1].items():
        assert torch.equal(value, results[16][1][key]), key


def test_width_lr_rule_sets_and_schedules_the_scaled_rates(dataset):
    torch.manual_seed(5)
    model = AistheionModel(ModelConfig(**{**RECIPE, "width": 32}, pixel_head="none"))
    trainer = Trainer(model, dataset, seed=7, batch_size=4, lr=1e-3, prediction_weight=0.0, policy_weight=1.0,
                      grouped_weight_decay=True, scheduler="cosine", warmup_steps=1, total_steps=4, width_lr_base=16)
    rule = trainer.contract["width_lr_rule"]
    assert rule["base_width"] == 16 and rule["width"] == 32 and rule["scaled_tensors"] > 0 and 0.5 in rule["factors"]
    groups = trainer.optimizer.param_groups
    assert groups[0]["lr"] == pytest.approx(1e-3 * 1.0)  # warmup step 0 factor (1 / 1) at the base rate
    names = {id(p): n for n, p in model.named_parameters()}
    multipliers = width_lr_multipliers(model, 16)
    seen = set()
    for group in groups:
        for p in group["params"]:
            seen.add(names[id(p)])
            assert group["lr"] == pytest.approx(1e-3 * multipliers.get(names[id(p)], 1.0))
    assert seen == set(names.values())
    assert len(seen) == sum(len(g["params"]) for g in groups)
    initial = [g["lr"] for g in groups]
    trainer.step(); trainer.step()  # the cosine factor after the warmup step and one decay step: 0.55
    ratios = [g["lr"] / i for g, i in zip(groups, initial)]
    assert max(ratios) - min(ratios) < 1e-12 and ratios[0] < 1
