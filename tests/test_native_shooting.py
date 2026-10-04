import copy
import numpy as np
import pytest
from aistheion.diagnostics.native_shooting import (
    contract,validate_contract,expand,candidates,update,seed)
from aistheion.diagnostics.contact_action_bank import contact_cases


def test_prefix_phase_timing_rotation_and_withdrawal():
    p=np.array([[.1,0],[0,.2],[-.1,0],[0,-.2]])
    out=expand(p,np.pi/2)
    np.testing.assert_array_equal(out[:2],np.zeros((2,2)))
    np.testing.assert_allclose(out[2:6],np.tile([0,.1],(4,1)),atol=1e-8)
    np.testing.assert_allclose(out[6:12],np.tile([-.2,0],(6,1)),atol=1e-8)
    np.testing.assert_allclose(out[18:],np.tile([.2,0],(6,1)),atol=1e-8)
    assert out.dtype==np.float32


def test_diagonal_rotated_commands_clip_in_world_frame():
    out=expand(np.full((4,2),.4),np.pi/4)
    assert np.max(abs(out))<=np.float32(.4)


def test_repeat_same_seed_and_incumbent_preserved_without_input_mutation():
    mean=np.zeros((4,2));std=np.full((4,2),.1);inc=np.full((4,2),-.2)
    p=candidates(np.random.default_rng(5),mean,std,inc)
    q=candidates(np.random.default_rng(5),mean,std,inc)
    np.testing.assert_array_equal(p,q);np.testing.assert_array_equal(p[0],inc)
    np.testing.assert_array_equal(mean,np.zeros((4,2)))
    assert np.max(abs(p))<=.4


def test_stable_elites_and_variance_floor():
    p=np.zeros((32,4,2));p[:8]=.2
    mean,std,best=update(p,np.zeros(32))
    np.testing.assert_allclose(mean,.2)
    np.testing.assert_allclose(std,.015)
    assert best==0


def test_paired_cases_share_search_randomness_and_physics_contract():
    cs=contact_cases();c=contract()
    assert c["cases"]==cs and c["horizon"]==24
    for a,b in zip(cs[::2],cs[1::2]):assert seed(a)==seed(b)
    assert c["budget"]["native_attempts"]==2*8*(7+4*32+1)*24
    assert c["budget"]["full_resets"]==2*8*(7+4*32+1)


@pytest.mark.parametrize("p",[np.zeros((3,2)),np.full((4,2),np.nan),np.full((4,2),.5)])
def test_invalid_parameters_rejected(p):
    with pytest.raises(ValueError):expand(p,.3)


@pytest.mark.parametrize("key",list(contract()))
def test_contract_changes_rejected(key):
    c=copy.deepcopy(contract());validate_contract(c);c[key]=None
    with pytest.raises(ValueError):validate_contract(c)
