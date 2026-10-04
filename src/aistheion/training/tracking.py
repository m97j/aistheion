"""Optional scalar experiment tracking; disabled means no SDK/network startup."""
from dataclasses import dataclass
import math
from pathlib import Path

from .checkpoints import public_config


@dataclass(frozen=True)
class WandbConfig:
    mode: str = "disabled"
    project: str | None = None
    entity: str | None = None
    run_id: str | None = None
    resume: bool = False
    name: str | None = None


class Tracker:
    def __init__(self, config, public_config_payload, directory, *, persisted_run_id=None, wandb_module=None):
        self.config, self.run = config, None
        self.run_id = persisted_run_id if config.resume else config.run_id
        self.last_step = -1
        if config.mode not in {"disabled", "offline", "online"}:
            raise ValueError("W&B mode must be disabled/offline/online")
        if config.resume and (not persisted_run_id or (config.run_id and config.run_id != persisted_run_id)):
            raise ValueError("W&B resume requires the matching persisted run id")
        if config.mode == "disabled":
            return
        if not config.project:
            raise ValueError("enabled W&B tracking requires an explicit project")
        payload = public_config(public_config_payload)
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        if wandb_module is None:
            import wandb as wandb_module
        # Code and console upload are disabled: use reviewed public metadata and
        # finite scalar metrics, never raw Hydra configs or host environment dumps.
        self.run = wandb_module.init(project=config.project, entity=config.entity,
                                     id=self.run_id, name=config.name, mode=config.mode,
                                     resume=("must" if config.resume and config.mode == "online" else None),
                                     dir=str(directory), config=payload, save_code=False,
                                     settings=wandb_module.Settings(disable_code=True, console="off",
                                                                   disable_git=True,
                                                                   x_disable_stats=True,
                                                                   x_disable_meta=True))
        self.run_id = self.run.id

    def log(self, metrics, *, step):
        if type(step) is not int or step < 0 or step < self.last_step:
            raise ValueError("metrics step must be nonnegative and monotonic")
        values = {}
        for key, value in metrics.items():
            if not isinstance(key, str) or type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError("W&B adapter accepts named finite scalar metrics only")
            values[key] = value
        self.last_step = step
        if self.run is not None:
            self.run.log(values, step=step)

    def state_dict(self):
        return {"run_id": self.run_id, "last_step": self.last_step, "mode": self.config.mode}

    def finish(self):
        if self.run is not None:
            self.run.finish()

