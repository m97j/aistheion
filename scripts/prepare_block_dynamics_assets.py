"""Seal the previously qualified readout and frozen native evaluation inputs.

No new model fit/selection is performed: exact T41 readout recovery is required.
Native evaluator states verify replay and define scores, never training inputs.
"""
from pathlib import Path
import argparse,json,hashlib,sys,time
import numpy as np
import torch
from safetensors.torch import save_file
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"src"),str(ROOT/"scripts")]
from qualify_block_goal import train_readout,score
from diagnose_control_costs import load_model,encode_frames
from evaluate_contact_dynamics import replay_anchor,observe_prefix
from aistheion.control.block_goal import qualified_target,block_goal_cost
from aistheion.control.latent_mpc import imagine_latent
from aistheion.control.cost_diagnostics import target_coordinates,command_to_absolute_target
from aistheion.environments.pusht import make_pusht,array_hash
from aistheion.training.block_dynamics import module_hash

def read(p):return json.loads(Path(p).read_text(encoding="utf-8"))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):
    with Path(p).open("x",encoding="utf-8") as f:json.dump(x,f,indent=2,allow_nan=False)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--registration",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    a=ap.parse_args();reg=read(a.registration)
    if reg["registered_unix"]>=time.time():raise ValueError("prior registration required")
    for p,h in reg["inputs"].items():
        if sha(ROOT/p)!=h:raise ValueError("input changed: "+p)
    a.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    prior=read(ROOT/reg["readout_registration"])
    with np.load(ROOT/reg["readout_features"],allow_pickle=False) as c:
        head,fit=train_readout(c["T36"],c["targets"],c["roles"].tolist(),prior)
    if fit!=read(ROOT/reg["readout_selection"])["fit"]["T36"]:raise ValueError("readout recovery differs")
    save_file(head.state_dict(),str(a.output/"readout.safetensors"))
    model,_=load_model(ROOT/reg["parent_snapshot"]);model.eval()
    initial=module_hash(model)
    raw=read(ROOT/reg["contact_report"]);t41=read(ROOT/reg["t41_report"])
    arrays={};rows=[];adapter=make_pusht(horizon=32,resolution=96,action_mode="reject")
    try:
        with torch.no_grad():
            for index,row in enumerate(raw["cases"]):
                case=row["case"];cs=row["diagnostic"]["candidates"]
                expected={"commands":row["anchor"]["prefix_commands"],"trace":row["anchor"]["prefix_trace"],
                          "state":np.array(row["anchor"]["state"]),"rgb_sha256":row["anchor"]["rgb_sha256"]}
                anchor=replay_anchor(adapter,case,case["id"]+"-t43-anchor",expected)
                belief=observe_prefix(model,anchor["observations"],anchor["actions"])[0]
                relative=np.array([c["relative"] for c in cs],dtype=np.float32)
                targets,requested=target_coordinates(anchor["actor"].proprio[:2],relative)
                frames=[];labels=[];hashes=[]
                for k,c in enumerate(cs):
                    actor=replay_anchor(adapter,case,case["id"]+"-t43-"+str(k),expected)["actor"]
                    for target,step in zip(targets[k],c["trace"]):
                        out=adapter.step(command_to_absolute_target(target,actor.proprio[:2]));actor=out.actor
                        if not np.array_equal(out.evaluator["state"],step["state"]) or array_hash(actor.rgb)!=step["rgb_sha256"]:
                            raise ValueError("native replay differs")
                    frame=np.array(actor.rgb,copy=True);label=qualified_target(frame)
                    if not label["accepted"]:raise ValueError("native label not qualified")
                    frames.append(frame);labels.append(label["centroid"]);hashes.append(array_hash(frame))
                actual=encode_frames(model,frames);goal=encode_frames(model,[anchor["goal"].rgb])
                anchor_z=encode_frames(model,[anchor["actor"].rgb])
                pred=imagine_latent(model,belief.expand(43,-1),requested)["latent"][:,-1]
                prior_row=t41["rows"][index]
                if prior_row["id"]!=case["id"] or hashes!=prior_row["native_rgb_sha256"]:
                    raise ValueError("T41 native identity mismatch")
                for name,value in (("actual_xy",head(actual)),("predicted_xy",head(pred)),("anchor_xy",head(anchor_z)[0])):
                    gap=float(np.max(abs(value.numpy()-np.array(prior_row["models"]["T36"][name]))))
                    if gap>1e-5:raise ValueError("T41 readout differs: "+name)
                for name,value in {"belief":belief,"actual":actual,"goal":goal,"anchor":anchor_z,
                                   "actions":requested,"relative":torch.from_numpy(relative),
                                   "parent_predicted":pred}.items():
                    arrays[f"case{index:02d}_{name}"]=value.cpu().numpy()
                arrays[f"case{index:02d}_image_xy"]=np.array(labels,dtype=np.float32)
                rows.append({"id":case["id"],"mode":case["mode"],"physical_distances":[c["distance"] for c in cs],
                    "contact":[c["contacts"]>0 for c in cs],"moving":[c["block_displacement"]>1. for c in cs],
                    "image_xy":labels,"native_rgb_sha256":hashes,"primary_count":41})
                print(json.dumps({"phase":"sealed_native_case","cases":len(rows)}),flush=True)
    finally:adapter.close()
    if module_hash(model)!=initial:raise ValueError("frozen parent changed")
    np.savez_compressed(a.output/"evaluation_features.npz",**arrays)
    save(a.output/"evaluation_cases.json",{"cases":rows,"primary_candidates":41,"all_candidates":43,
        "moving_definition":"physical block displacement > 1 canvas unit","evaluation_only":True,
        "parent_model_state_sha256":initial,"native_source":adapter.source_evidence})
    save(a.output/"assets_receipt.json",{"status":"sealed","torch":str(torch.__version__),"registration_sha256":sha(a.registration),
        "readout_state_sha256":module_hash(head),"readout_kind":head.kind,"exact_T41_recovery":True,
        "native_cases":len(rows),"verified_candidate_replays":len(rows)*43,"parent_model_state_sha256":initial,
        "files":{n:{"sha256":sha(a.output/n),"bytes":(a.output/n).stat().st_size} for n in
                 ("readout.safetensors","evaluation_features.npz","evaluation_cases.json")},
        "storage_note":"Local head reconstructs existing CPU readout; no new GPU-trained weights downloaded."})
if __name__=="__main__":main()
