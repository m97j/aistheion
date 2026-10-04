import numpy as np
import pytest
from types import SimpleNamespace
from aistheion.control.cost_diagnostics import (
    average_ranks, rank_correlation, ranking_diagnostic, candidate_bank,
    target_coordinates, command_to_absolute_target, AgentBlockContacts,
)


def test_frozen_absolute_target_survives_observed_agent_motion():
    relative=np.array([[[.5,-.25],[.5,-.25]]])
    targets,actions=target_coordinates([256,256],relative)
    np.testing.assert_allclose(targets,[[[276,246],[276,246]]])
    for agent in ([256,256],[267,251]):
        command=command_to_absolute_target(targets[0,1],agent)
        np.testing.assert_allclose(np.array(agent)+100*command,targets[0,1])
    np.testing.assert_allclose(actions.numpy(),targets/256-1,atol=1e-7)


def test_command_rejects_contract_violation_instead_of_clipping():
    with pytest.raises(ValueError):
        command_to_absolute_target([500,500],[50,50])


@pytest.mark.parametrize("bad",[np.nan,np.inf])
def test_nonfinite_candidate_rejected(bad):
    with pytest.raises(ValueError):
        target_coordinates([256,256],[[bad,0]])


def test_candidate_bank_local_rng_deterministic_and_hold_present():
    before=np.random.get_state()
    names,first=candidate_bank(seed=91)
    _,second=candidate_bank(seed=91)
    np.testing.assert_array_equal(first,second)
    assert names[0]=="hold" and first.shape==(41,4,2)
    assert not first[0].any() and np.max(np.abs(first))<=1
    after=np.random.get_state()
    assert before[0]==after[0]
    np.testing.assert_array_equal(before[1],after[1])


def test_tie_ranks_and_constant_data_are_not_invented_correlations():
    np.testing.assert_array_equal(average_ranks([5,1,1,3]),[4,1.5,1.5,3])
    assert rank_correlation([1,1,1],[1,2,3]) is None
    assert rank_correlation([1,2,3],[3,2,1])==pytest.approx(-1)


def test_separates_wrong_dynamics_ranking_from_good_goal_metric():
    result=ranking_diagnostic([0,1,2],[2,1,0],[30,20,10])
    assert result["prediction_to_realized_cost_spearman"]==pytest.approx(-1)
    assert result["realized_cost_to_physical_distance_spearman"]==pytest.approx(1)
    assert result["physical_regret"]=={"predicted_choice":20.0,"realized_metric_choice":0.0}


def test_separates_wrong_goal_metric_from_exact_predictor():
    result=ranking_diagnostic([0,1,2],[0,1,2],[30,20,10])
    assert result["prediction_to_realized_cost_spearman"]==pytest.approx(1)
    assert result["realized_cost_to_physical_distance_spearman"]==pytest.approx(-1)
    assert result["physical_regret"]["realized_metric_choice"]==20


def test_flat_block_distances_have_no_rank_evidence():
    result=ranking_diagnostic([0,1,2],[1,2,3],[30,30,30])
    assert result["realized_cost_to_physical_distance_spearman"] is None
    assert result["physical_distance_range"]==0


def test_contacts_preserve_original_handler_and_ignore_walls():
    agent,block,wall=object(),object(),object()
    callbacks={}; original=[]
    env=SimpleNamespace(agent=agent,block=block,
        _handle_collision=lambda a,s,d:original.append(a),
        space=SimpleNamespace(on_collision=lambda a,b,post_solve:callbacks.update(handler=post_solve)))
    observer=AgentBlockContacts(env)
    for first,second in [(agent,block),(block,agent),(agent,wall),(block,wall)]:
        arb=SimpleNamespace(shapes=[SimpleNamespace(body=first),SimpleNamespace(body=second)],
                            contact_point_set=SimpleNamespace(points=[1,2]))
        callbacks["handler"](arb,None,None)
    assert observer.count==4 and len(original)==4


@pytest.mark.parametrize("args",[([1],[1],[1]),([1,2],[1],[1,2]),([1,np.nan],[1,2],[1,2])])
def test_invalid_rank_pairs_fail_closed(args):
    with pytest.raises(ValueError):
        ranking_diagnostic(*args)


def test_chained_targets_accumulate_and_clip_and_reduce_to_anchored_at_one_step():
    relative=np.array([[[1.,0.],[1.,0.],[1.,0.]]])
    anchored,_=target_coordinates([400,256],relative,40.)
    chained,actions=target_coordinates([400,256],relative,40.,chained=True)
    np.testing.assert_allclose(anchored[0,:,0],[440,440,440])
    np.testing.assert_allclose(chained[0,:,0],[440,480,492])  # cumulative, clipped to the 20-unit margin
    np.testing.assert_allclose(chained[0,:,1],[256,256,256])
    assert float(actions.abs().max())<=1
    one,_=target_coordinates([100,100],relative[:,:1],40.)
    one_chained,_=target_coordinates([100,100],relative[:,:1],40.,chained=True)
    np.testing.assert_allclose(one,one_chained)
    with pytest.raises(ValueError):
        target_coordinates([100,100],np.array([[[1.5,0.]]]),40.,chained=True)
