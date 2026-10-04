"""Runtime-boundary regressions for the registered paired pilot."""
import importlib.util
from pathlib import Path
import json
import pytest
import torch
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("paired_runtime",ROOT/"scripts/run_block_dynamics_pair.py")
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

def test_state_hash_handles_scalar_optimizer_slots_and_identity():
    value={"step":torch.tensor(1001.),"moment":torch.arange(6.).reshape(2,3),"nested":[None,1]}
    assert m.state_hash(value)==m.state_hash({k:v.clone() if torch.is_tensor(v) else v for k,v in value.items()})
    changed={**value,"step":torch.tensor(1002.)}
    assert m.state_hash(changed)!=m.state_hash(value)
    assert m.state_hash(torch.ones(2,3))!=m.state_hash(torch.ones(3,2))

@pytest.mark.parametrize("key,value",[("additional_updates",201),("batch_size",16),("precision","fp32"),("checkpoint_every",200)])
def test_registered_exposure_changes_fail(key,value):
    r=json.loads((ROOT/"configs/experiments/block_dynamics_pair_v1.json").read_text())
    m.validate_recipe(r);r["common"][key]=value
    with pytest.raises(ValueError):m.validate_recipe(r)

def test_treatment_weight_cannot_be_retuned():
    r=json.loads((ROOT/"configs/experiments/block_dynamics_pair_v1.json").read_text())
    r["arms"]["treatment"]["block_weight"]=2.
    with pytest.raises(ValueError):m.validate_recipe(r)
