import numpy as np
import pytest
from aistheion.diagnostics.control_contract_audit import pd_reconstruct,trace_metrics,motion_geometry
from aistheion.diagnostics.contact_action_bank import contact_cases


def test_zero_command_stationary_agent():
    p=pd_reconstruct([100,200,0,0],np.zeros((24,2)))
    np.testing.assert_array_equal(p,np.tile([100,200,0,0],(25,1)))


def test_pd_first_control_matches_matrix_power():
    u=np.zeros((24,2),np.float32);u[0]=[.1,-.2]
    initial=np.array([100.,200.,5.,-7.]);target=initial[:2]+u[0]*100
    matrix=np.array([[.99,.008],[-1.,.8]])
    for axis in range(2):
        end=np.linalg.matrix_power(matrix,10)@np.array([initial[axis]-target[axis],initial[axis+2]])
        actual=pd_reconstruct(initial,u)[1,[axis,axis+2]]
        np.testing.assert_allclose(actual,[end[0]+target[axis],end[1]],atol=1e-12,rtol=0)


def test_counts_are_cumulative_not_independent_collisions():
    counts=np.zeros(24);counts[5:]=3;counts[8:]=9
    u=np.zeros((24,2));p=pd_reconstruct([0,0,0,0],u)
    result=trace_metrics(p,u,np.zeros((25,2)),np.zeros(25),counts)
    assert result["contact_action_count"]==2
    assert result["gap_contact_actions"]==1
    assert result["reveal_or_later_contact_actions"]==1
    assert result["first_contact_action"]==5


def test_nonmonotone_counts_rejected():
    counts=np.zeros(24);counts[2]=1
    with pytest.raises(ValueError):
        trace_metrics(np.zeros((25,4)),np.zeros((24,2)),np.zeros((25,2)),np.zeros(25),counts)


def test_ballistic_correction_preserves_signs_and_rotates_axes():
    for c in contact_cases():
        m=motion_geometry(c,c["matched_com"],c["block_velocity"],c["block_velocity"])
        np.testing.assert_allclose(m["required_mean_velocity_local"],[0,60/2.2],atol=1e-12)
        np.testing.assert_allclose(m["net_velocity_change_local"],[0,0],atol=1e-12)
        np.testing.assert_allclose(np.array(m["required_velocity_correction_local"])+m["initial_velocity_local"],
                                   m["required_mean_velocity_local"],atol=1e-12)


@pytest.mark.parametrize("initial",[[0,0], [0,0,0,float("nan")]])
def test_bad_pd_state_rejected(initial):
    with pytest.raises(ValueError):pd_reconstruct(initial,np.zeros((24,2)))


def test_native_scalar_rounding_differs_from_ideal_double_equations():
    from aistheion.diagnostics.control_contract_audit import native_pd_reconstruct
    state=[260.09091229821803,171.05009148610486,0,0]
    u=np.zeros((24,2),np.float32);u[2:6]=[.1,-.2]
    native,delta=native_pd_reconstruct(state,u)
    ideal=pd_reconstruct(state,u)
    assert delta>0 and np.max(abs(native-ideal))>0
    np.testing.assert_array_equal(native_pd_reconstruct(state,u)[0],native)


def test_integer_zero_state_has_no_rounding_drift():
    from aistheion.diagnostics.control_contract_audit import native_pd_reconstruct
    out,delta=native_pd_reconstruct([100,200,0,0],np.zeros((24,2)))
    np.testing.assert_array_equal(out,np.tile([100,200,0,0],(25,1)))
    assert delta==0
