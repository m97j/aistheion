"""Run a registered fill-color-only reference correction on the fixed T39 anchors."""
import argparse,json,pathlib,sys,time
import numpy as np
import torch
ROOT=pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"));sys.path.insert(0,str(ROOT/"src"))
from evaluate_contact_dynamics import read,save,sha,replay_anchor,angle_error
from aistheion.control.visual_push_filled import visual_push_filled_command
from aistheion.environments.pusht import make_pusht,array_hash
from aistheion.control.cost_diagnostics import AgentBlockContacts


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registration",type=pathlib.Path,required=True)
    parser.add_argument("--output",type=pathlib.Path,required=True)
    args=parser.parse_args();reg=read(args.registration)
    if args.output.exists() or reg["registered_unix"]>=time.time():raise ValueError("prior registration and new output required")
    for p,h in reg["sha256"].items():
        if sha(ROOT/p)!=h:raise ValueError("pinned identity changed: "+p)
    raw=read(ROOT/reg["original_report"]);torch.set_num_threads(2)
    adapter=make_pusht(horizon=32,resolution=96,action_mode="reject")
    result={"status":"running","registered_sha256":sha(args.registration),"started_unix":time.time(),"rows":[]}
    try:
        for original in raw["cases"]:
            case=original["case"];anchor=original["anchor"]
            expected={"commands":anchor["prefix_commands"],"trace":anchor["prefix_trace"],
                      "state":np.array(anchor["state"]),"rgb_sha256":anchor["rgb_sha256"]}
            current=replay_anchor(adapter,case,case["id"]+"-filled-reference",expected)
            actor,goal=current["actor"],current["goal"]
            counter=AgentBlockContacts(adapter.env);trace=[]
            desired=np.array(case["pair"]["goal_state"])
            for tick in range(16):
                if adapter.ended:break
                command,diagnostic=visual_push_filled_command(actor.rgb,actor.proprio,goal.rgb)
                out=adapter.step(command);actor=out.actor;state=np.array(out.evaluator["state"])
                trace.append({"tick":tick+1,"command":command.tolist(),"state":state.tolist(),
                    "distance":float(np.linalg.norm(state[2:4]-desired[2:4])),
                    "angle_error":angle_error(state[4],desired[4]),"policy_diagnostic":diagnostic,
                    "rgb_sha256":array_hash(actor.rgb),"terminated":out.trace["terminated"],"truncated":out.trace["truncated"]})
            last=trace[-1]
            row={"id":case["id"],"mode":case["mode"],"final_distance":last["distance"],
                 "angle_error":last["angle_error"],"within20":last["distance"]<20,
                 "within20_and_angle20deg":last["distance"]<20 and last["angle_error"]<np.pi/9,
                 "contacts":counter.count,"trace":trace}
            result["rows"].append(row)
        result["status"]="measured"
        result["summary"]={}
        for mode in ("all","near_reset","approach_prefix"):
            rows=[r for r in result["rows"] if mode=="all" or r["mode"]==mode]
            old=raw["summary"][mode]["controls"];mean=float(np.mean([r["final_distance"] for r in rows]))
            count=sum(r["within20_and_angle20deg"] for r in rows)
            result["summary"][mode]={"cases":len(rows),"mean_distance":mean,
               "median_distance":float(np.median([r["final_distance"] for r in rows])),
               "within20":sum(r["within20"] for r in rows),"within20_and_angle20deg":count,
               "competency":count>=.75*len(rows) and all(old[a]["distance"]["mean"]-mean>=10 for a in ("hold","random"))}
    except Exception as exc:
        result["status"]="failed";result["error"]=str(exc);raise
    finally:
        adapter.close();result["elapsed_seconds"]=time.time()-result["started_unix"]
        save(args.output,result)
    print(json.dumps(result["summary"],indent=2))


if __name__=="__main__":main()
