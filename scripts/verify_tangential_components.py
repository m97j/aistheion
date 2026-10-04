"""Independent scalar-projection audit for the registered T83 variant."""
import numpy as np
from aistheion.control.contact_feedback import ContactFeedback, contacts, rotation
from aistheion.diagnostics.contact_response_audit import push_components, projected, net_wrench, stats


def audit_components(records, arrays):
    rows=[]
    for key, record in sorted(records.items()):
        if record["arm"] not in ("immediate","delayed","baseline"):
            continue
        base=ContactFeedback(record["friction"],access="evaluator_only")
        count=dict(pushes=0,tangential_reduced=0,reduced_without_contact=0,
            pushes_no_contact=0,occupied_substeps=0,negative_projected_actual_dot=0,speed_capped=0)
        residuals,normal_errors,tangents,postcap_normal_changes=[],[],[],[]
        for state in record["telemetry"]:
            assert state["space_damping"]==1 and state["gravity"]==[0.,0.]
            assert state["block_mass"]==1 and state["block_moment"]==3000
            assert state["block_force"]==[0.,0.] and state["block_torque"]==0
        for tick,observed in enumerate(record["decisions"]):
            if record["arm"]=="delayed" and tick<7:
                continue
            state=record["telemetry"][tick]
            original_command,original=base.command(arrays[key]["proprio"][tick],state,
                record["case"]["goal_state"],tick,access="evaluator_only")
            if original["mode"]!="push":
                assert observed==original
                np.testing.assert_array_equal(arrays[key]["commands"][tick],original_command)
                continue
            count["pushes"]+=1
            pieces=push_components(original,state)
            assert pieces["target_reconstruction_error"]<1e-10
            c,d,surface=(np.array(pieces[k]) for k in ("correction","impulse","surface"))
            _,_,normal,tangent=contacts()[original["contact_id"]]
            r=rotation(state["block_angle_unwrapped"])
            n,t=r@normal,r@tangent
            cn,ct=float(c@n),float(c@t)
            bound=.5*float(np.linalg.norm(d))
            scale=min(1.,bound/max(abs(ct),1e-12))
            applied=c.copy()
            variant=record["arm"]!="baseline"
            if variant and scale<1.:
                applied=cn*n+(ct*scale)*t
            target=surface+d+applied
            speedscale=min(1.,140./max(float(np.linalg.norm(target)),1e-12))
            count["speed_capped"]+=int(speedscale<1.)
            np.testing.assert_allclose(observed["desired_agent_velocity"],target*speedscale,atol=1e-10,rtol=0)
            if variant:
                meta=observed["tangential_control"]
                for name,value in (("normal_world",n),("surface",surface),("impulse",d),("original",c),("applied",applied)):
                    np.testing.assert_allclose(meta[name],value,atol=1e-10,rtol=0)
                restored=dict(observed);restored.pop("tangential_control")
                restored["desired_agent_velocity"]=meta["original_velocity"]
                assert restored==original
                actual=np.array(meta["applied"])
                normal_error=abs(float((actual-c)@n))
                normal_errors.append(normal_error)
                assert normal_error<1e-10
                assert abs(float(actual@t))<=bound+1e-10
                tangents.append(abs(float(actual@t)))
                if np.array_equal(meta["applied"],meta["original"]):
                    np.testing.assert_array_equal(arrays[key]["commands"][tick],original_command)
            else:
                assert observed==original
                np.testing.assert_array_equal(arrays[key]["commands"][tick],original_command)
            reduced=bool(variant and abs(float(applied@t))<abs(ct)-1e-10)
            selected=[e for e in record["events"] if e["agent_block"] and e["tick"]==tick]
            count["tangential_reduced"]+=int(reduced)
            count["pushes_no_contact"]+=int(not selected)
            count["reduced_without_contact"]+=int(reduced and not selected)
            count["occupied_substeps"]+=len({e["substep"] for e in selected})
            actual_wrench=net_wrench(state,record["telemetry"][tick+1])
            plan=projected(original)
            count["negative_projected_actual_dot"]+=int(plan@actual_wrench<0)
            residuals.append(float(np.linalg.norm(plan-actual_wrench)))
            postcap_normal_changes.append(float((np.asarray(observed["desired_agent_velocity"])-original["desired_agent_velocity"])@n))
        rows.append(dict(key=key,case_id=record["case"]["case_id"],friction=record["friction"],
            arm=record["arm"],**count,normal_preservation_error=stats(normal_errors),
            applied_tangent_norm=stats(tangents),realization_residual=stats(residuals),
            postcap_normal_velocity_change=stats(postcap_normal_changes)))
    return dict(rows=rows,arithmetic_verified=True,
        limitation="Normal correction is preserved before the speed cap only. No whole-vector nonreversal or native contact guarantee.")


def verify_pair_flags(report,records):
    """Recompute finite common/wait flags without the runner summarizer."""
    for p in report["pairs"]:
        prefix=f"m{int(p['friction'])}_"
        keys=[k.removesuffix("_immediate") for k,r in records.items()
            if r["arm"]=="immediate" and r["friction"]==p["friction"] and r["case"]["family_id"]==p["family_id"]]
        assert len(keys)==2
        wait=all(records[k+"_delayed"]["metrics"]["success"] and
            records[k+"_delayed"]["metrics"]["cost"]-records[k+"_immediate"]["metrics"]["cost"]<=5 for k in keys)
        common=any(all(records[k+f"_donor{d}"]["metrics"]["success"] and
            records[k+f"_donor{d}"]["metrics"]["cost"]-records[k+"_immediate"]["metrics"]["cost"]<=5 for k in keys) for d in (0,1))
        competent=all(records[k+"_immediate"]["metrics"]["success"] and
            records[k+"_hold"]["metrics"]["cost"]>0 and
            records[k+"_immediate"]["metrics"]["cost"]<=.8*records[k+"_hold"]["metrics"]["cost"] for k in keys)
        assert wait==p["delayed_privileged_comparable"] and common==p["bounded_common_comparable"]
        assert p["finite_screen"]==bool(competent and p["matched"] and not wait and not common)
