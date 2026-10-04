"""Registered group-diverse sampling qualification and matched comparison."""
from pathlib import Path
from copy import deepcopy
import argparse, io, json, sys, time
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"src"), str(ROOT/"scripts")]
from run_anchored_dynamics_pair import (read, sha, save, arrays, assemble, subset, equal, predict, scores)
from run_displacement_dynamics_pair import setup, legacy_evaluate
from aistheion.training.block_dynamics import freeze_coordinates, module_hash
from aistheion.training.cached_h4 import parameter_gradient, frozen_hash
from aistheion.training.diverse_h4 import DiverseH4Trainer, corrected_slot_loss, components
from aistheion.diagnostics.mean_residual import subset_correction
from aistheion.models.objectives import latent_loss_terms, ObjectiveConfig
from aistheion.diagnostics.paired_utility import paired_metrics
from aistheion.diagnostics.block_support import bootstrap_gain


def make_trainer(parent, head, data, reg, weight, seed):
    return DiverseH4Trainer(deepcopy(parent), head,
        subset(data["source"], "fit"), subset(data["native"], "fit"),
        seed=seed, weight=weight, identity=reg["_hash"])


def qualify(reg, output):
    started = time.time()
    parent, head = setup(reg)
    before, head_before = module_hash(parent), module_hash(head)
    data, windows = assemble(reg, parent, head, audit=False)
    native = subset(data["native"], "fit")
    manifest_path = ROOT/reg["collection_manifest"]
    checked_rows, excluded, group_sizes = 0, 0, {}
    for entry in read(manifest_path)["groups"]:
        if entry["role"] != "fit":
            continue
        # No audit payload is opened. Compare every surviving native endpoint.
        raw = arrays(manifest_path.parent/entry["path"])
        mask = raw["future_valid"][:, -1] & raw["prefix_valid"][2]
        keep = np.flatnonzero(mask)
        rows = np.flatnonzero(native["group"] == entry["group_id"])
        if len(rows) != len(keep):
            raise ValueError("candidate validity mask mismatch")
        for key, expected in (
            ("centroid", raw["future_centroid"][keep, -1]),
            ("actions", raw["actions"][keep]),
            ("proprio", raw["future_proprio"][keep, -1]),
            ("anchor", np.broadcast_to(raw["prefix_centroid"][2], (len(keep), 2)))):
            np.testing.assert_array_equal(native[key][rows], expected)
        checked_rows += len(rows); excluded += len(mask)-len(keep)
        group_sizes[entry["group_id"]] = len(rows)
    if (checked_rows, excluded, len(group_sizes)) != (2351, 1, 48):
        raise ValueError("native fit population differs")

    model = deepcopy(parent); freeze_coordinates(model)
    full = {k:torch.cat([w[k] for w in windows]) for k in windows[0]}
    config = read(ROOT/reg["snapshot"]/"config.json")
    if config["policy_weight"] != 0:
        raise ValueError("inactive policy branch required")
    full["policy_loss_mask"][:, 2] = True
    base, _, out = latent_loss_terms(model, full, config["prediction_weight"], config["policy_weight"],
                                    ObjectiveConfig(**config["objective"]), return_output=True)
    # Inherited fixture: two source windows followed by two descendants of one
    # native prefix. Only native candidates contribute to the centered auxiliary.
    if len(windows) != 4 or not torch.equal(full["rgb"][2, :3], full["rgb"][3, :3]):
        raise ValueError("reference windows must share the native prefix")
    group = torch.zeros(2, dtype=torch.long); valid = torch.ones(2, dtype=torch.bool)
    xy = head(out["next_latent"][2:, 2].float())
    labels = full["block_centroid"][2:, 6].detach()
    # Independent two-candidate formula rather than the centered loss helper.
    explicit = subset_correction(49,2)*(((xy[0]-xy[1]) - (labels[0]-labels[1]))/512).square().mean()
    manual = {"belief":out["belief"][:, 2].detach(), "actions":full["actions"][:, 2:],
              "latent":out["target_latent"][:, 2].detach(), "proprio":full["proprio"][:, 6],
              "centroid":full["block_centroid"][:, 6], "source_count":2,
              "native_group":group, "native_valid":valid, "native_population":torch.tensor([49])}
    gb = parameter_gradient(base, model, True); ge = parameter_gradient(explicit, model)
    cb, ce = components(model, head, manual)
    gcb = parameter_gradient(cb, model, True); gce = parameter_gradient(ce, model)
    gaps = {"base":float((gb-gcb).abs().max()), "auxiliary":float((ge-gce).abs().max())}
    if max(gaps.values()) > 2e-5:
        raise ValueError("full-window cached gradient mismatch")

    trainer = make_trainer(parent, head, data, reg, 0., reg["seeds"][0])
    rows = []; first = None
    for _ in range(4):
        batch, indices = trainer.batch()
        if first is None:
            first = batch
        b, e = components(trainer.model, head, batch)
        bg = parameter_gradient(b, trainer.model, True); eg = parameter_gradient(e, trainer.model)
        if not torch.isfinite(eg).all() or min(float(bg.norm()), float(eg.norm())) <= 1e-12:
            raise ValueError("unusable fit-only objective scale")
        rows.append({"base_norm":float(bg.norm()), "auxiliary_norm":float(eg.norm()),
                     "ratio":float(bg.norm()/eg.norm()), "indices":indices})
    weight = float(reg["weight"])
    if weight != 100.: raise ValueError("T54 weight must remain fixed")
    b, e = components(trainer.model, head, first)
    fp = b + weight * e
    fg = parameter_gradient(fp, trainer.model, True)
    fe = parameter_gradient(e, trainer.model)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        b, e = components(trainer.model, head, first)
        bf = b + weight * e
    bg = parameter_gradient(bf, trainer.model, True)
    be = parameter_gradient(e, trainer.model)
    precision = {
        "total_cosine":float(torch.nn.functional.cosine_similarity(fg, bg, dim=0)),
        "auxiliary_cosine":float(torch.nn.functional.cosine_similarity(fe, be, dim=0)),
        "loss_relative_gap":abs(float((bf-fp).detach()))/max(abs(float(fp.detach())), 1e-12),
        "auxiliary_gradient_relative_gap":float((be-fe).norm()/fe.norm())}
    if min(precision["total_cosine"], precision["auxiliary_cosine"]) < .98 or max(
            precision["loss_relative_gap"], precision["auxiliary_gradient_relative_gap"]) > .1:
        raise ValueError("CPU BF16 qualification failed")

    # Analytic position gradient versus finite differences on a real fit group.
    with torch.no_grad():
        from aistheion.training.cached_h4 import core_outputs
        z, _ = core_outputs(trainer.model, first["belief"], first["actions"])
        pos = head(z[32:].float())
    pos.requires_grad_(True)
    target = first["centroid"][32:].clone().requires_grad_(True)
    group = first["native_group"]; valid = first["native_valid"]
    loss = corrected_slot_loss(pos, target, group, first["native_population"], valid)
    grad = torch.autograd.grad(loss, pos)[0]
    direction = grad / grad.norm()
    expected = float((grad*direction).sum()); epsilon = .1
    fn = lambda p: corrected_slot_loss(p, target, group, first["native_population"], valid).detach()
    numerical = float((fn(pos.detach()+epsilon*direction)-fn(pos.detach()-epsilon*direction))/(2*epsilon))
    relative = abs(numerical-expected)/max(abs(expected), 1e-12)
    offset = torch.tensor([[13., -7.]]*7, requires_grad=True)
    shifted = corrected_slot_loss(pos+offset[group], target, group, first["native_population"], valid)
    offset_grad, target_grad = torch.autograd.grad(shifted, (offset, target), allow_unused=True)
    if relative > .01 or float(offset_grad.abs().max()) > 1e-8 or target_grad is not None:
        raise ValueError("centering derivative or label boundary failed")

    recovery = []
    for w in (0., weight):
        a = make_trainer(parent, head, data, reg, w, reg["seeds"][0])
        frozen_before = frozen_hash(a.model)
        a.update(); stream = io.BytesIO(); torch.save(a.state_dict(), stream)
        expected_update = a.update(); state = a.state_dict()
        b = make_trainer(parent, head, data, reg, w, reg["seeds"][0])
        stream.seek(0); b.load_state_dict(torch.load(stream, weights_only=False, map_location="cpu"))
        if b.update() != expected_update or not equal(state, b.state_dict()):
            raise ValueError("RAM recovery differs")
        if frozen_hash(a.model) != frozen_before or frozen_hash(b.model) != frozen_before:
            raise ValueError("frozen representation changed")
        recovery.append({"weight":w, "exact_model_optimizer_sampler_rng":True})

    if module_hash(parent) != before or module_hash(head) != head_before:
        raise ValueError("parent/readout changed")
    result = {"schema":"aistheion.diverse-qualification.v1", "status":"qualified",
              "passed":True, "registration_sha256":reg["_hash"], "weight":weight,
              "fit_only_gradient_probes":True, "weight_recalibrated":False, "audit_scored":0, "target_rows_verified":checked_rows,
              "invalid_endpoints_excluded":excluded, "native_group_sizes":group_sizes,
              "gradient_equivalence":gaps, "gradient_calibration":rows, "cpu_bf16":precision,
              "directional_derivative_relative_error":relative,
              "common_position_offset_gradient_max":float(offset_grad.abs().max()),
              "target_gradient_detached":target_grad is None, "recovery":recovery,
              "contract":trainer.contract, "parent_sha256":before, "readout_sha256":head_before,
              "elapsed_seconds":time.time()-started}
    save(output/"qualification.json", result)
    print(json.dumps({"phase":"qualified", "weight":weight, "precision":precision}), flush=True)



def pair(reg, output, qualification_path):
    started=time.time(); qualification=read(qualification_path)
    if qualification["registration_sha256"]!=reg["_hash"] or qualification["passed"] is not True:
        raise ValueError("same-registration qualification required")
    parent,head=setup(reg); before=module_hash(parent); head_before=module_hash(head)
    data,_=assemble(reg,parent,head,audit=False); trained={};updates={}
    historical_trace=read(ROOT/reg["T54_training"])
    for seed in reg["seeds"]:
        paired=[]
        for arm,w in (("base",0.),("centered",qualification["weight"])):
            trainer=make_trainer(parent,head,data,reg,w,seed); frozen_before=frozen_hash(trainer.model)
            trace=[trainer.update() for _ in range(reg["updates"])]
            prior=historical_trace[f"{seed}_{arm}"]["trace"]
            if len(trace)!=len(prior) or any(a["indices"][0]!=b["indices"][0] for a,b in zip(trace,prior)):
                raise ValueError("source sample stream changed from T54")
            if frozen_hash(trainer.model)!=frozen_before: raise ValueError("frozen coordinates changed")
            key=f"{seed}_{arm}"; state_hash=module_hash(trainer.model)
            updates[key]={"trace":trace,"contract":trainer.contract,"final_model_sha256":state_hash,
                          "trainable_parameters":sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)}
            trained[key]=trainer.model;paired.append([r["indices"] for r in trace])
            print(json.dumps({"phase":"trained","arm":key,"updates":reg["updates"]}),flush=True)
        if paired[0]!=paired[1]: raise ValueError("matched sampler mismatch")
    # No fitting/selection follows this first access to audit episode images.
    audit,_=assemble(reg,parent,head,audit=True)
    all_data={f"{d}_calibration":subset(data[d],"calibration") for d in data}
    all_data.update({f"{d}_audit":audit[d] for d in audit})
    predictions={};results={};models={"parent":parent,**trained}
    for name,d in all_data.items():
        predictions[name+"_target"]=d["centroid"]-d["anchor"]
        predictions[name+"_endpoint_target"]=d["centroid"]
        predictions[name+"_latent_target"]=d["latent"]
        predictions[name+"_group"]=d["group"]
    for key,model in models.items():
        results[key]={}
        for name,d in all_data.items():
            results[key][name]={}
            for mode in ("actual","zero"):
                p,z,anchor=predict(model,head,d,mode)
                results[key][name][mode]=scores(p,z,anchor,d)
                prefix=key+"_"+name+"_"+mode
                predictions[prefix]=p-anchor;predictions[prefix+"_endpoint"]=p
                predictions[prefix+"_latent"]=z
    legacy=legacy_evaluate(models,head,reg,predictions)
    comparisons={}
    for seed in reg["seeds"]:
        bk,tk=f"{seed}_base",f"{seed}_centered"
        base=results[bk]["native_audit"]["actual"]; treat=results[tk]["native_audit"]["actual"]
        zero=results[tk]["native_audit"]["zero"]["displacement"]
        gain=bootstrap_gain(base["displacement"]["all"]["episode_mse"],treat["displacement"]["all"]["episode_mse"],seed=5114)
        action=bootstrap_gain(zero["centered"]["episode_mse"],treat["displacement"]["centered"]["episode_mse"],seed=5114)
        y=predictions["native_audit_target"];g=predictions["native_audit_group"]
        persistence=paired_metrics(np.zeros_like(y),y,g,np.ones(len(y),bool))["all"]["episode_macro_rms"]
        centered_gain=bootstrap_gain(base["displacement"]["centered"]["episode_mse"],
            treat["displacement"]["centered"]["episode_mse"],seed=5114)
        checks={"candidate_centered_gain_ge10pct":centered_gain["gain"]>=.1,
            "candidate_centered_interval_positive":centered_gain["bootstrap_95_interval"][0]>0,
            "mse_gain_ge10pct":gain["gain"]>=.1,"gain_interval_positive":gain["bootstrap_95_interval"][0]>0,
            "centered_action_gain_ge10pct":action["gain"]>=.1,"action_interval_positive":action["bootstrap_95_interval"][0]>0,
            "prediction_over_persistence_le08":treat["displacement"]["all"]["episode_macro_rms"]<=.8*persistence}
        guards={"absolute_endpoint_rms_le110pct_base":treat["endpoint"]["episode_macro_rms"]<=1.1*base["endpoint"]["episode_macro_rms"],
            "latent_mse_le105pct_base":treat["latent_mse"]<=1.05*base["latent_mse"],
            "legacy_regret_not_worse":legacy[tk]["mean_regret"]<=legacy[bk]["mean_regret"]+1e-8}
        comparisons[str(seed)]={"gain":gain,"candidate_centered_gain":centered_gain,"centered_action_gain":action,"persistence_rms":persistence,
            "utility_checks":checks,"guardrails":guards,"utility_passed":all(checks.values()),
            "adoption_passed":all(checks.values()) and all(guards.values())}
    if module_hash(parent)!=before or module_hash(head)!=head_before: raise ValueError("parent/readout changed")
    historical=read(ROOT/reg["T54_result"])
    sampler_comparisons={}
    for key in trained:
        old=historical["results"][key]["native_audit"]["actual"]
        new=results[key]["native_audit"]["actual"]
        sampler_comparisons[key]={
            "displacement_gain":bootstrap_gain(old["displacement"]["all"]["episode_mse"],new["displacement"]["all"]["episode_mse"],seed=5114),
            "endpoint_gain":bootstrap_gain(old["endpoint"]["episode_mse"],new["endpoint"]["episode_mse"],seed=5114),
            "centered_gain":bootstrap_gain(old["displacement"]["centered"]["episode_mse"],new["displacement"]["centered"]["episode_mse"],seed=5114),
            "legacy_regret_change":legacy[key]["mean_regret"]-historical["legacy"][key]["mean_regret"]}
    np.savez_compressed(output/"predictions.npz",**predictions)
    save(output/"training.json",updates)
    result={"schema":"aistheion.diverse-h4-pair.v1","unit":"T56","status":"measured",
        "registration_sha256":reg["_hash"],"qualification_sha256":sha(qualification_path),"qualification":qualification,
         "results":results,"comparisons":comparisons,"legacy":legacy,
        "sampler_comparisons_T54":sampler_comparisons,"source_stream_matches_T54":True,
        "weight_recalibrated":False,
        "control_reproduces_T51":False,"matched_sampling":True,"audit_opened_after_all_endpoints_fixed":True,
        "parent_readout_unchanged":True,"elapsed_seconds":time.time()-started,"torch":str(torch.__version__),
        "device":"CPU FP32","updates_per_arm":reg["updates"],"seeds":reg["seeds"],
        "predictions_sha256":sha(output/"predictions.npz"),"training_sha256":sha(output/"training.json"),
        "t49_gate_retained":False,"scope":"exploratory objective alignment, not main v1 or control success"}
    save(output/"result.json",result)
    print(json.dumps({"phase":"complete","comparisons":comparisons}),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--phase", choices=("qualify", "pair"), required=True)
    parser.add_argument("--qualification", type=Path)
    args = parser.parse_args()
    reg = read(args.registration)
    if reg["registered_unix"] >= time.time():
        raise ValueError("prior registration required")
    for path, digest in reg["pins"].items():
        if sha(ROOT/path) != digest:
            raise ValueError("pinned input changed: " + path)
    if not read(ROOT/reg["qualification_result"])["readout_gate"]["passed"]:
        raise ValueError("original image-readout qualification required")
    reg["_hash"] = sha(args.registration)
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2); torch.use_deterministic_algorithms(True); torch.manual_seed(5614)
    if args.phase == "qualify":
        qualify(reg, args.output)
    else:
        if args.qualification is None:
            raise ValueError("same-registration qualification required")
        pair(reg, args.output, args.qualification)


if __name__ == "__main__":
    main()

