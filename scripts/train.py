"""Hydra entry point. Uses local configs; no remote activity unless explicitly enabled."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import hydra
from hydra.utils import to_absolute_path
from omegaconf import DictConfig, OmegaConf
from aistheion.training.run import run_experiment


@hydra.main(version_base="1.3",config_path="../configs",config_name="train")
def main(config:DictConfig):
    cfg=OmegaConf.to_container(config,resolve=True,throw_on_missing=True)
    cfg["data"]["manifest"]=to_absolute_path(cfg["data"]["manifest"])
    cfg["output_root"]=to_absolute_path(cfg["output_root"])
    for key in ("resume","weights_from"):
        if cfg.get(key): cfg[key]=to_absolute_path(cfg[key])
    output,profile=run_experiment(cfg)
    print({"output":str(output),"final_step":profile["final_step"],"best_dev_total":profile["best_dev_total"],
           "frames_per_second":profile["transition_frames_per_second"]})


if __name__=="__main__":
    main()
