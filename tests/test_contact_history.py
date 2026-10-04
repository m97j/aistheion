import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from evaluate_contact_dynamics import observe_prefix


class PrefixProbe:
    def __init__(self): self.calls=[]
    def observe(self,rgb,proprio,previous,cache=None):
        self.calls.append(previous.clone())
        value=torch.cumsum(proprio+previous,dim=1)
        if cache is not None:value=value+cache
        return value,torch.zeros_like(value),value[:,-1:]


def observations():
    return [SimpleNamespace(rgb=np.zeros((3,8,8),dtype=np.uint8),
              proprio=np.array([256.,256.,0,0]),step_id=i,episode_id="episode") for i in range(3)]


def test_complete_prefix_uses_applied_actions_and_zero_reset():
    model=PrefixProbe()
    belief,_,error=observe_prefix(model,observations(),[[.1,.2],[.3,.4]])
    assert error<1e-7
    assert torch.allclose(model.calls[0],torch.tensor([[[0.,0.],[.1,.2],[.3,.4]]]))
    assert torch.allclose(belief,torch.tensor([[.4,.6]]))


@pytest.mark.parametrize("defect",["missing_action","skipped_tick","other_episode","unbounded"])
def test_prefix_rejects_invalid_history(defect):
    obs=observations(); applied=[[.1,.2],[.3,.4]]
    if defect=="missing_action":applied=applied[:1]
    elif defect=="skipped_tick":obs[1].step_id=2
    elif defect=="other_episode":obs[1].episode_id="different"
    else:applied[1]=[2,0]
    with pytest.raises(ValueError):observe_prefix(PrefixProbe(),obs,applied)
