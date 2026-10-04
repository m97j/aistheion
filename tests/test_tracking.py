from types import SimpleNamespace

import pytest

from aistheion.training.tracking import Tracker, WandbConfig


class FakeWandb:
    def __init__(self):
        self.kwargs, self.logged, self.finished = None, [], False
    def Settings(self, **kwargs):
        return kwargs
    def init(self, **kwargs):
        self.kwargs = kwargs
        return SimpleNamespace(id=kwargs["id"] or "generated-id", log=self.log, finish=self.finish)
    def log(self, values, **kwargs):
        self.logged.append((values, kwargs))
    def finish(self):
        self.finished = True


def test_disabled_tracker_never_initializes_sdk(tmp_path):
    fake = FakeWandb()
    tracker = Tracker(WandbConfig(), {}, tmp_path, wandb_module=fake)
    tracker.log({"loss": 2.0}, step=1)
    tracker.finish()
    assert fake.kwargs is None and not fake.logged


def test_offline_tracking_scalar_config_and_no_code_upload(tmp_path):
    fake = FakeWandb()
    tracker = Tracker(WandbConfig(mode="offline", project="aistheion"), {"width": 64}, tmp_path, wandb_module=fake)
    tracker.log({"loss": 2.0, "step": 1}, step=1)
    tracker.finish()
    assert fake.kwargs["mode"] == "offline" and fake.kwargs["save_code"] is False
    assert fake.kwargs["settings"]["disable_git"] is True
    assert fake.kwargs["settings"]["x_disable_meta"] is True
    assert fake.kwargs["config"] == {"width": 64}
    assert fake.logged == [({"loss": 2.0, "step": 1}, {"step": 1})]
    assert tracker.state_dict()["run_id"] == "generated-id" and fake.finished


def test_resume_requires_persisted_identity_and_online_must(tmp_path):
    config = WandbConfig(mode="online", project="aistheion", resume=True, run_id="run-123")
    fake = FakeWandb()
    with pytest.raises(ValueError, match="persisted"):
        Tracker(config, {}, tmp_path, wandb_module=fake)
    with pytest.raises(ValueError, match="persisted"):
        Tracker(config, {}, tmp_path, persisted_run_id="other", wandb_module=fake)
    tracker = Tracker(config, {}, tmp_path, persisted_run_id="run-123", wandb_module=fake)
    assert fake.kwargs["resume"] == "must" and fake.kwargs["id"] == "run-123"
    assert tracker.state_dict()["run_id"] == "run-123"


def test_tracker_rejects_secrets_before_sdk_initialization(tmp_path):
    fake = FakeWandb()
    with pytest.raises(ValueError, match="secret"):
        Tracker(WandbConfig(mode="offline", project="x"), {"api_key": "secret"}, tmp_path, wandb_module=fake)
    assert fake.kwargs is None


@pytest.mark.parametrize("metrics", [{"loss": float("nan")}, {"loss": [1.0]}, {"raw_data": "private"}])
def test_tracker_rejects_non_scalar_metrics(tmp_path, metrics):
    tracker = Tracker(WandbConfig(), {}, tmp_path)
    with pytest.raises(ValueError, match="scalar"):
        tracker.log(metrics, step=1)


def test_tracker_rejects_regressing_step(tmp_path):
    tracker = Tracker(WandbConfig(), {}, tmp_path)
    tracker.log({"loss": 1.0}, step=3)
    with pytest.raises(ValueError, match="monotonic"):
        tracker.log({"loss": 2.0}, step=2)


def test_installed_wandb_settings_accept_privacy_controls():
    wandb = pytest.importorskip("wandb")
    # Constructing settings does not initialize a run or make a network request.
    settings = wandb.Settings(disable_code=True, console="off", disable_git=True,
                              x_disable_stats=True, x_disable_meta=True)
    assert settings.disable_code and settings.x_disable_meta
