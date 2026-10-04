from copy import deepcopy
import json
import sys
from pathlib import Path
import pytest
import torch
from test_candidate_centered_h4 import sample
from aistheion.training.mean_control_h4 import MeanControlledH4Trainer
from aistheion.training.block_dynamics import module_hash
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from run_endpoint_balance import Budget, measure


def test_beta100_complete_recovery_and_snapshot_isolation():
    model,head,source,native=sample()
    def make():return MeanControlledH4Trainer(deepcopy(model),head,source,native,seed=5114,mean_weight=100,identity="beta100",candidates=2)
    a=make();a.update();snap=a.state_dict();original=deepcopy(snap)
    expected=a.update();b=make();b.load_state_dict(deepcopy(snap))
    assert expected==b.update() and module_hash(a.model)==module_hash(b.model)
    for k,v in original["optimizer"]["state"].items():
        for name,value in v.items():assert torch.equal(value,snap["optimizer"]["state"][k][name])


def test_failed_optimizer_attempt_is_charged_and_preserved(tmp_path):
    budget=Budget(tmp_path/"ledger.json","same")
    class Failure:
        def update(self):raise FloatingPointError("fixture")
    with pytest.raises(FloatingPointError):budget.update(Failure(),"pair")
    disk=json.loads(budget.path.read_text())
    assert disk["pair"]==1 and disk["rows"]==81
    resumed=Budget(budget.path,"same")
    assert resumed.state["pair"]==1
    with pytest.raises(ValueError):Budget(budget.path,"different")


@pytest.mark.parametrize("kind,cap",[("pair",1600),("qualification",24)])
def test_exhausted_budget_does_not_call_optimizer(tmp_path,kind,cap):
    budget=Budget(tmp_path/"ledger.json","x");budget.state[kind]=cap
    class Forbidden:
        def update(self):raise AssertionError("optimizer called after cap")
    with pytest.raises(RuntimeError):budget.update(Forbidden(),kind)
    assert budget.state["rows"]==0


@pytest.mark.parametrize("roles",[["fit"],["audit"],["calibration","audit"]])
def test_endpoint_measurement_refuses_disallowed_roles(roles):
    with pytest.raises(ValueError,match="calibration-only"):
        measure(None,None,{"role":roles},"actual")
