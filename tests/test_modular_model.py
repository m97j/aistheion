"""Model intervention correctness; engineering evidence, not task performance."""
from collections import OrderedDict
from dataclasses import replace
import pytest
import torch
from aistheion.model import (ModelConfig, AistheionModel, Block, loss_terms,
                                    migrate_legacy_state_dict, unique_parameters)
from aistheion.layers import GatedDelta, Attention
from aistheion.models import VisionEncoder, MultimodalFusion, TemporalBackbone


@pytest.fixture(autouse=True)
def deterministic():
    torch.set_num_threads(2)
    torch.manual_seed(42)


def config(**kwargs):
    return ModelConfig(image_size=16, patch_size=8, width=16, heads=2, **kwargs)


def batch(image_size=16):
    return {"rgb": torch.rand(2, 5, 3, image_size, image_size),
            "proprio": torch.rand(2, 5, 2), "actions": torch.rand(2, 4, 2)*2-1}


@pytest.mark.parametrize("pool", ["flatten", "mean", "attention"])
@pytest.mark.parametrize("fusion", ["sum", "gated", "cross_attention"])
def test_modular_components_and_all_selected_parameters_are_active(pool, fusion):
    model = AistheionModel(config(vision_pool=pool, fusion=fusion))
    assert isinstance(model.vision, VisionEncoder)
    assert isinstance(model.fusion, MultimodalFusion)
    assert isinstance(model.backbone, TemporalBackbone)
    data = batch()
    tokens = model.visual_tokens(data["rgb"])
    assert tokens.shape == (2, 5, 4, 16)
    assert tokens.requires_grad
    out = model(**data)
    assert out["policy"].shape == (2, 4, 2)
    assert out["next_rgb"].shape == (2, 4, 3, 16, 16)
    loss_terms(model, data)[0].backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, name
        assert torch.isfinite(p.grad).all(), name
        assert p.grad.abs().sum() > 0, name
    # Frozen parameters still belong to the unique total system count.
    count = unique_parameters(model)
    model.vision.requires_grad_(False)
    assert unique_parameters(model) == count
    assert count == sum(p.numel() for p in model.parameters())
    keys = model.state_dict()
    assert not any(k.startswith("patch.") for k in keys)
    assert model.patch is model.vision.patch


@pytest.mark.parametrize("pool", ["mean", "attention"])
def test_alternate_resolution_is_encoder_only_and_patch_divisible(pool):
    model = AistheionModel(config(vision_pool=pool))
    rgb = torch.rand(2, 3, 3, 24, 32, requires_grad=True)
    assert model.visual_tokens(rgb).shape == (2, 3, 12, 16)
    encoded = model.encode(rgb)
    assert encoded.shape == (2, 3, 16)
    encoded.square().mean().backward()
    assert rgb.grad.abs().sum() > 0
    assert model.spatial_position.grad.abs().sum() > 0
    with pytest.raises(ValueError, match="patch-divisible"):
        model.encode(torch.rand(2, 3, 3, 17, 16))
    with pytest.raises(ValueError, match="reconstruction"):
        model(rgb, torch.rand(2, 3, 2), torch.rand(2, 2, 2))


def test_flatten_pool_retains_fixed_resolution_contract():
    model = AistheionModel(config())
    with pytest.raises(ValueError, match="flatten pooling"):
        model.encode(torch.rand(2, 3, 3, 24, 32))


@pytest.mark.parametrize("fusion", ["sum", "gated", "cross_attention"])
def test_custom_pattern_streaming_and_no_future_input_leakage(fusion):
    c = config(vision_pool="attention", fusion=fusion, temporal="hybrid",
               temporal_layers=3, temporal_pattern=["attention", "delta", "delta"])
    assert c.temporal_pattern == ("attention", "delta", "delta")
    model = AistheionModel(c).eval()
    assert [type(b.mixer) for b in model.temporal] == [Attention, GatedDelta, GatedDelta]
    data = batch()
    rgb, prop, action = data["rgb"][:, :4], data["proprio"][:, :4], data["actions"]
    full, _, _ = model.observe(rgb, prop, action)
    cache, parts = None, []
    for t in range(4):
        part, _, cache = model.observe(rgb[:, t:t+1], prop[:, t:t+1], action[:, t:t+1], cache)
        parts.append(part)
    torch.testing.assert_close(full, torch.cat(parts, 1), atol=2e-5, rtol=2e-5)
    first = model(**data)
    changed = {k: v.clone() for k, v in data.items()}
    changed["rgb"][:, 2:] = torch.rand_like(changed["rgb"][:, 2:])
    changed["proprio"][:, 2:] += 5
    changed["actions"][:, 1:] *= -1
    second = model(**changed)
    torch.testing.assert_close(first["policy"][:, :2], second["policy"][:, :2], atol=1e-6, rtol=1e-6)
    assert not torch.allclose(first["next_proprio"][:, 1], second["next_proprio"][:, 1])


@pytest.mark.parametrize("fusion", ["gated", "cross_attention"])
def test_new_fusion_bf16_gradient_agreement(fusion):
    model = AistheionModel(config(vision_pool="attention", fusion=fusion, temporal="hybrid"))
    data = batch()
    full, _ = loss_terms(model, data)
    full.backward()
    fp32 = torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])
    model.zero_grad(set_to_none=True)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        low, _ = loss_terms(model, data)
    low.backward()
    bf16 = torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])
    assert torch.isfinite(bf16).all()
    assert (fp32-bf16).norm() / fp32.norm() < .1
    assert abs(full.item()-low.item()) / full.item() < .025


def _as_legacy_state(state):
    prefixes = {"vision.patch": "patch", "vision.spatial_position": "spatial_position",
                "vision.spatial": "spatial", "vision.spatial_pool": "spatial_pool",
                "fusion.proprio": "proprio", "fusion.past_action": "past_action",
                "backbone.gru": "gru", "backbone.temporal": "temporal"}
    legacy = OrderedDict()
    for key, tensor in state.items():
        destination = key
        for prefix, old in prefixes.items():
            if key == prefix or key.startswith(prefix + "."):
                destination = old + key[len(prefix):]
                break
        legacy[destination] = tensor.clone()
    return legacy


@pytest.mark.parametrize("kind", ["attention", "gru", "hybrid"])
def test_legacy_weight_layout_migrates_without_tensor_mutation(kind):
    model = AistheionModel(config(temporal=kind)).eval()
    legacy = _as_legacy_state(model.state_dict())
    keys = list(legacy)
    migrated = migrate_legacy_state_dict(legacy)
    assert list(legacy) == keys
    assert list(migrated) == list(model.state_dict())
    for key, value in model.state_dict().items():
        assert torch.equal(value, migrated[key])
    restored = AistheionModel(config(temporal=kind)).eval()
    restored.load_state_dict(legacy, strict=True)
    data = batch()
    a, b = model(**data), restored(**data)
    for key in a:
        torch.testing.assert_close(a[key], b[key], atol=0, rtol=0)
    modern = restored.state_dict()
    assert migrate_legacy_state_dict(modern) is modern
    legacy["vision.patch.weight"] = model.patch.weight.detach().clone()
    with pytest.raises(ValueError, match="mixed legacy"):
        restored.load_state_dict(legacy)


@pytest.mark.parametrize("changes", [
    {"heads": 0}, {"width": 0}, {"fusion_queries": 0}, {"width": True},
    {"vision_pool": "unknown"}, {"fusion": "unknown"},
    {"temporal": "gru", "temporal_pattern": ["delta", "attention"]},
    {"temporal": "hybrid", "temporal_pattern": ["delta"]},
    {"temporal": "hybrid", "temporal_pattern": ["delta", "unknown"]},
    {"temporal": "hybrid", "temporal_pattern": "delta"},
])
def test_invalid_interventions_fail_before_model_creation(changes):
    with pytest.raises(ValueError):
        replace(config(), **changes)


def test_unknown_block_mixer_is_rejected():
    with pytest.raises(ValueError, match="mixer"):
        Block(16, 2, 3, kind="typo")


# Captured from the original implementation with torch seed 273, width 16,
# heads 2, fixed RGB32 inputs. A temporary original implementation was also
# checked tensor-for-tensor against every state and full forward output.
_LEGACY_OUTPUT_SAMPLES = {'attention': [-0.7836408019065857,
               0.28097477555274963,
               -0.8713769316673279,
               1.5678778886795044,
               0.7786080837249756,
               0.2583307921886444,
               -0.9675638675689697,
               0.2842668890953064,
               -0.09190382063388824,
               0.2426486313343048,
               -0.10525551438331604,
               0.2815369665622711,
               -0.05680954083800316,
               0.23965232074260712,
               -0.025136524811387062,
               0.2737545669078827,
               0.5931233167648315,
               0.43331673741340637,
               0.564953625202179,
               0.7357956767082214,
               0.4135678708553314,
               0.6892850995063782,
               0.37107259035110474,
               0.500710129737854,
               -0.05680489540100098,
               -0.5493688583374023,
               0.21157583594322205,
               -0.35516178607940674,
               0.3173406720161438,
               0.19592157006263733,
               0.23588556051254272,
               -0.10972845554351807],
 'gru': [0.48672881722450256,
         -0.9644514918327332,
         -0.5721251368522644,
         0.17531539499759674,
         1.3530232906341553,
         1.2415614128112793,
         0.26701945066452026,
         -0.9556560516357422,
         -0.054736196994781494,
         0.41256025433540344,
         -0.15217021107673645,
         0.38235950469970703,
         -0.17913557589054108,
         0.3583316504955292,
         -0.18479645252227783,
         0.3405827581882477,
         0.4714490473270416,
         0.6305229067802429,
         0.2971857786178589,
         0.7173008322715759,
         0.2598332464694977,
         0.7775183320045471,
         0.2544406056404114,
         0.6562370657920837,
         0.254427433013916,
         -0.9567201137542725,
         0.07863068580627441,
         -0.8795433044433594,
         0.013065844774246216,
         -0.8898746371269226,
         0.06433311104774475,
         -0.8881366848945618],
 'hybrid': [-0.012579415924847126,
            0.6140661835670471,
            -0.7205076813697815,
            1.6997065544128418,
            -0.8828208446502686,
            -0.2015361189842224,
            -0.6788042783737183,
            0.8596498370170593,
            0.03364648297429085,
            0.16530674695968628,
            0.06490546464920044,
            0.16705046594142914,
            0.10213049501180649,
            0.13092008233070374,
            0.02052832953631878,
            0.19715240597724915,
            0.3145258128643036,
            0.6428446173667908,
            0.23626723885536194,
            0.6818525195121765,
            0.3782925307750702,
            0.37712177634239197,
            0.32791247963905334,
            0.6506421566009521,
            -0.4316791892051697,
            0.6878849267959595,
            -0.42962920665740967,
            0.3812945783138275,
            -0.5233167409896851,
            0.5581852197647095,
            -0.6107313632965088,
            0.37332427501678467]}


@pytest.mark.parametrize("kind", ["attention", "gru", "hybrid"])
def test_default_seeded_outputs_retain_pre_refactor_behavior(kind):
    torch.manual_seed(273)
    model = AistheionModel(ModelConfig(width=16, heads=2, temporal=kind))
    data = {"rgb": torch.rand(2, 5, 3, 32, 32), "proprio": torch.rand(2, 5, 2),
            "actions": torch.rand(2, 4, 2)}
    out = model(**data)
    sampled = torch.cat([out[k].reshape(-1)[:8]
                         for k in ("belief", "policy", "next_rgb", "next_proprio")])
    torch.testing.assert_close(sampled, torch.tensor(_LEGACY_OUTPUT_SAMPLES[kind]),
                               atol=3e-6, rtol=3e-6)


@pytest.mark.parametrize("inactive", ["prediction", "policy"])
def test_disabled_objective_heads_have_no_grad_or_optimizer_decay(inactive):
    model = AistheionModel(config())
    modules = (model.transition, model.pixel_head, model.proprio_head) if inactive == "prediction" else (model.policy,)
    parameters = [p for module in modules for p in module.parameters()]
    initial = [p.detach().clone() for p in parameters]
    optimizer = torch.optim.AdamW(model.parameters(), lr=.01, weight_decay=.1)
    weights = {"prediction_weight": 0., "policy_weight": 1.} if inactive == "prediction" else {"prediction_weight": 1., "policy_weight": 0.}
    loss_terms(model, batch(), **weights)[0].backward()
    assert all(p.grad is None for p in parameters)
    optimizer.step()
    assert all(torch.equal(p, old) for p, old in zip(parameters, initial))


@pytest.mark.parametrize("prediction,policy", [(0., 0.), (-1., 1.), (1., float("nan")), (float("inf"), 1.)])
def test_invalid_objective_weights_fail(prediction, policy):
    with pytest.raises(ValueError, match="objective weights"):
        loss_terms(AistheionModel(config()), batch(), prediction, policy)
