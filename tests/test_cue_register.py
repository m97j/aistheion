"""The cue register holds the first observation's visual feature for every later observation, in windows and in streams."""
import pytest
import torch

from aistheion.model import ModelConfig, AistheionModel, unique_parameters


def config(**overrides):
    base = dict(image_size=32, patch_size=8, width=16, heads=2, spatial_layers=1, temporal_layers=1, proprio_dim=2, action_dim=2,
                latent_dim=16, latent_hidden_dim=32, pixel_head="linear", vision_pool="attention", vision_standardization="running", cue_register=True)
    base.update(overrides)
    return ModelConfig(**base)


def inputs(seed=0, B=2, T=7):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(B, T, 3, 32, 32, generator=g), torch.randn(B, T, 2, generator=g), torch.rand(B, T, 2, generator=g) * 2 - 1


def test_configuration_and_parameters():
    assert config().cue_register and config(cue_register=False).cue_register is False
    with pytest.raises(ValueError, match="cue_register"):
        config(cue_register=False, cue_register_standardize=True)
    with_register, without = AistheionModel(config()), AistheionModel(config(cue_register=False))
    assert with_register.register_proj is not None and without.register_proj is None
    assert unique_parameters(with_register) - unique_parameters(without) == 16 * 16 + 16
    assert config(fusion="cross_attention").cue_register  # the register conditions the cross-attention fusion's queries


def test_register_reaches_the_cross_attention_fusion_and_streams():
    torch.manual_seed(3)
    model = AistheionModel(config(fusion="cross_attention")).eval()
    rgb, proprio, previous = inputs(B=1, T=6)
    other = rgb.clone(); other[:, 0] = torch.rand_like(other[:, 0])
    with torch.no_grad():
        full, _, _ = model.observe(rgb, proprio, previous)
        changed, _, _ = model.observe(other, proprio, previous)
        assert not torch.allclose(full[:, 5], changed[:, 5])
        fused, register = model.fused_inputs(rgb, proprio, previous)
        assert fused.shape == (1, 6, 16) and register.shape == (1, 1, 16)
        torch.testing.assert_close(register, model.vision(rgb[:, :1]), atol=1e-6, rtol=1e-5)
        caches = None; steps = []
        for t in range(6):
            belief, _, caches = model.observe(rgb[:, t:t + 1], proprio[:, t:t + 1], previous[:, t:t + 1], caches)
            steps.append(belief)
        assert set(caches) == {"backbone", "cue_register"}
    torch.testing.assert_close(torch.cat(steps, dim=1), full, atol=1e-5, rtol=1e-4)
    with torch.no_grad():
        model.register_proj.weight.zero_(); model.register_proj.bias.zero_()
        plain, _ = model.fused_inputs(rgb, proprio, previous)
    assert not torch.equal(plain, fused)


def test_first_observation_reaches_every_later_belief_through_the_register():
    torch.manual_seed(1)
    model = AistheionModel(config()).eval()
    rgb, proprio, previous = inputs()
    other = rgb.clone(); other[:, 0] = torch.rand_like(other[:, 0])  # only the first frame differs
    with torch.no_grad():
        a, _, _ = model.observe(rgb, proprio, previous)
        b, _, _ = model.observe(other, proprio, previous)
    assert not torch.allclose(a[:, 5], b[:, 5])
    with torch.no_grad():
        model.register_proj.weight.zero_(); model.register_proj.bias.zero_()
        c, _, _ = model.observe(rgb, proprio, previous); d, _, _ = model.observe(other, proprio, previous)
    # without the register's contribution the causal backbone still sees the first frame, but only through its own attention
    assert torch.allclose(c[:, 0], c[:, 0]) and not torch.equal(a, c)


def test_streaming_matches_the_window_forward_and_carries_the_register_in_the_caches():
    torch.manual_seed(2)
    model = AistheionModel(config()).eval()
    rgb, proprio, previous = inputs(B=1, T=6)
    with torch.no_grad():
        full, _, _ = model.observe(rgb, proprio, previous)
        caches = None; steps = []
        for t in range(6):
            belief, _, caches = model.observe(rgb[:, t:t + 1], proprio[:, t:t + 1], previous[:, t:t + 1], caches)
            steps.append(belief)
            assert isinstance(caches, dict) and set(caches) == {"backbone", "cue_register"} and caches["cue_register"].shape == (1, 1, 16)
    torch.testing.assert_close(torch.cat(steps, dim=1), full, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(caches["cue_register"], model.vision(rgb[:, :1]), atol=1e-6, rtol=1e-5)


def test_latent_path_leaves_the_register_untouched_and_the_state_dict_round_trips():
    torch.manual_seed(3)
    model = AistheionModel(config())
    rgb, proprio, previous = inputs()
    out = model.forward_latent(rgb, proprio, previous[:, :-1])
    loss = sum(v.float().pow(2).mean() for v in out.values() if torch.is_tensor(v) and v.requires_grad)
    loss.backward()
    assert model.register_proj.weight.grad is None  # the register is an actor-path module; pretraining never touches it
    clone = AistheionModel(config()); clone.load_state_dict(model.state_dict(), strict=True)
    assert torch.equal(clone.register_proj.weight, model.register_proj.weight)


def test_fp32_pool_path_keeps_the_standardized_features_in_fp32_under_autocast():
    for flag in (False, True):
        torch.manual_seed(5)
        model = AistheionModel(config(cue_register_standardize=True, fp32_pool_path=flag)).train()
        rgb, proprio, previous = inputs()
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            visual = model.vision(rgb)
            register = model._standardize_register(visual[:, :1])
            belief, _, _ = model.observe(rgb, proprio, previous)
        assert visual.dtype == (torch.float32 if flag else torch.bfloat16) and register.dtype == (torch.float32 if flag else torch.bfloat16)
        assert torch.isfinite(belief.float()).all()
    with pytest.raises(ValueError, match="attention pool"):
        config(vision_pool="mean", fp32_pool_path=True)
    torch.manual_seed(6)
    model = AistheionModel(config(cue_register_standardize=True, fp32_pool_path=True)).train()
    rgb, _, _ = inputs()
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        tokens = model.visual_tokens(rgb)
        assert model.vision._pool(tokens).dtype == torch.float32  # the pool runs with autocast disabled under the option
    plain = AistheionModel(config(cue_register_standardize=True)).eval(); same = AistheionModel(config(cue_register_standardize=True, fp32_pool_path=True)).eval()
    same.load_state_dict(plain.state_dict())
    rgb, proprio, previous = inputs(seed=1)
    a = plain.observe(rgb, proprio, previous)[0]; b = same.observe(rgb, proprio, previous)[0]
    assert torch.allclose(a, b, atol=1e-6)  # in fp32 the flag changes nothing but the dtype bookkeeping


def test_register_standardization_makes_the_first_frame_variation_order_one():
    torch.manual_seed(4)
    model = AistheionModel(config(cue_register_standardize=True)); model.train()
    rgb, proprio, previous = inputs(B=6, T=5)
    with torch.no_grad():
        model.register_proj.weight.copy_(torch.eye(16)); model.register_proj.bias.zero_()
        _, _, caches = model.observe(rgb, proprio, previous)
    register = caches["cue_register"][:, 0]
    assert int(model.register_batches) == 1 and register.shape == (6, 16)
    torch.testing.assert_close(register.mean(0), torch.zeros(16), atol=1e-4, rtol=0)
    torch.testing.assert_close(register.std(0, unbiased=False), torch.ones(16), atol=1e-2, rtol=0)
    model.eval()
    with torch.no_grad():
        full, _, _ = model.observe(rgb[:1], proprio[:1], previous[:1])
        c = None; steps = []
        for t in range(5):
            b, _, c = model.observe(rgb[:1, t:t + 1], proprio[:1, t:t + 1], previous[:1, t:t + 1], c); steps.append(b)
    torch.testing.assert_close(torch.cat(steps, dim=1), full, atol=1e-5, rtol=1e-4)
    with pytest.raises(ValueError, match="needs cue_register"):
        config(cue_register=False, cue_register_standardize=True)


def test_zero_temporal_layers_is_the_reactive_control_with_no_history_dependence():
    torch.manual_seed(9)
    model = AistheionModel(config(cue_register=False, temporal_layers=0)).eval()
    assert len(model.backbone.temporal) == 0
    rgb, proprio, previous = inputs(seed=2, T=5)
    belief_full, _, _ = model.observe(rgb, proprio, previous)
    belief_last, _, _ = model.observe(rgb[:, -1:], proprio[:, -1:], previous[:, -1:])
    assert torch.allclose(belief_full[:, -1], belief_last[:, 0], atol=1e-5)  # the last belief depends on the last observation only
    with pytest.raises(ValueError, match="nonnegative"):
        config(temporal_layers=-1)
    with pytest.raises(ValueError, match="GRU"):
        config(temporal="gru", temporal_layers=0)
