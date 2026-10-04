"""Registered native engineering admission, with no study/final family execution."""
from pathlib import Path
import argparse,hashlib,json,sys,time
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from aistheion.environments.task_admission import validate_contract,family_plan,engineering_cases,validate_lineage,scene_input,admission_state
from aistheion.environments.pusht import make_pusht,array_hash
from aistheion.control.visual_push_filled import visual_push_filled_command
from aistheion.control.cost_diagnostics import AgentBlockContacts
from aistheion.diagnostics.paired_native import protected_identities,state_key


def read(p):return json.loads(Path(p).read_text(encoding="utf-8"))
def sha(p):
 h=hashlib.sha256()
 with Path(p).open("rb") as f:
  for chunk in iter(lambda:f.read(1024*1024),b""):h.update(chunk)
 return h.hexdigest()
def save(p,d):
 with Path(p).open("x",encoding="utf-8") as f:json.dump(d,f,indent=2,allow_nan=False);f.write("\n")


def write_budget(path, value):
 """Retry transient Windows rename locks; never repeat the physics action."""
 pending=path.with_suffix(".pending.json")
 pending.write_text(json.dumps(value,indent=2),encoding="utf-8")
 for attempt in range(10):
  try:
   pending.replace(path)
   return
  except PermissionError:
   if attempt==9:raise
   time.sleep(.01)


class NativeBudget:
 def __init__(self,path,identity):
  self.path=path;self.d=read(path) if path.exists() else dict(identity=identity,transitions=0,seconds=0.,runs=[])
  if self.d["identity"]!=identity:raise ValueError("budget identity changed")
  if sum(r["status"]=="complete" for r in self.d["runs"])>=2:raise ValueError("registered repeat already complete")
  self.prior=self.d["seconds"];self.start=time.monotonic()
 def flush(self):
  self.d["seconds"]=self.prior+time.monotonic()-self.start
  write_budget(self.path,self.d)
 def check(self):
  if self.prior+time.monotonic()-self.start>=300:raise RuntimeError("CPU phase budget exhausted")
 def step(self,env,command):
  self.check()
  if self.d["transitions"]>=1600:raise RuntimeError("native transition budget exhausted")
  self.d["transitions"]+=1;self.flush()
  return env.step(command)


def run(reg,out,budget):
 c=validate_contract(read(ROOT/reg["config"]))
 plan=family_plan(c);cases=engineering_cases(c)
 if cases!=reg["engineering_cases"] or plan!=reg["family_plan"]:raise ValueError("registered cases changed")
 states,images,seeds=set(),set(),set()
 for path in reg["protected_evidence"]:
  a,b,d=protected_identities(read(ROOT/path));states|=a;images|=b;seeds|=d
 limit=reg.get("verification_family_limit",8)
 if type(limit) is not int or not 1<=limit<=8:raise ValueError("invalid verification subset")
 cases_to_run=cases[:limit]
 env=make_pusht(horizon=c["horizon"],resolution=c["resolution"],action_mode="reject")
 store={};records=[];lineages=[];reset_refs={};reset_owners={};image_owners={}
 def reset(case,label):
  budget.check()
  if case["seed"] in seeds or state_key(case["state"]) in states or state_key(case["goal_state"]) in states:raise ValueError("protected identity reused")
  actor,goal=env.reset(seed=case["seed"],episode_id=case["family_id"]+"-"+label,options={"state":np.array(case["state"]),"goal_state":np.array(case["goal_state"])})
  actual=np.asarray(env.env._get_obs());delta=float(np.max(np.abs(actual[:5]-np.array(case["state"])[:5])))
  if delta>c["criteria"]["reset_tolerance"]:raise ValueError("native reset settling exceeded tolerance")
  pk=state_key(actual);rh=array_hash(actor.rgb);gh=array_hash(goal.rgb)
  if pk in states or rh in images or gh in images:raise ValueError("protected rendered/reset identity reused")
  for key,owners in ((pk,reset_owners),(rh,image_owners)):
   if key in owners and owners[key]!=case["family_id"]:raise ValueError("engineering family collision")
   owners[key]=case["family_id"]
  signature=dict(state=actual.tolist(),rgb=rh,goal=gh,proprio=actor.proprio.tolist())
  if case["family_id"] in reset_refs and reset_refs[case["family_id"]]!=signature:raise ValueError("reset replay mismatch")
  reset_refs[case["family_id"]]=signature
  lineages.append(dict(ancestor_family_id=case["family_id"],role="engineering",episode_id=actor.episode_id,reset_pose_key=str(pk),reset_rgb_sha256=rh))
  return actor,goal,actual,delta
 try:
  for case in cases_to_run:
   for mode in c["modes"]:
    actor,goal,initial,deviation=reset(case,mode);first=actor.rgb.copy();counter=AgentBlockContacts(env.env)
    raw=[actor.rgb.copy()];props=[actor.proprio.copy()];evaluator_states=[initial.copy()];actions=[];applied=[];observed=[];trace=[]
    while not env.ended:
     tick=actor.step_id;seen=scene_input(actor.rgb,tick,mode,first,c)
     raw_before=array_hash(actor.rgb);seen_before=array_hash(seen);prop=actor.proprio.copy();goal_image=goal.rgb.copy()
     command,diagnostic=visual_push_filled_command(seen,prop,goal_image)
     if array_hash(seen)!=seen_before or array_hash(actor.rgb)!=raw_before or not np.array_equal(prop,actor.proprio) or not np.array_equal(goal_image,goal.rgb):raise ValueError("controller mutated input")
     if np.max(np.abs(command))>.400001:raise ValueError("reference exceeded radius40 action budget")
     step=budget.step(env,command)
     if step.trace["control_tick"]!=tick or not np.isclose(step.trace["time_after"]-step.trace["time_before"],.1):raise ValueError("action/observation timing mismatch")
     np.testing.assert_allclose(step.trace["PD_target_canvas_xy"],actor.proprio[:2]+np.array(step.trace["applied_command"])*100,atol=1e-9)
     observed.append(seen);actions.append(command);applied.append(step.trace["applied_command"])
     trace.append(dict(tick=tick,consumed_rgb=seen_before,live_rgb=raw_before,goal_rgb=array_hash(goal.rgb),controller_status=diagnostic["status"],terminated=step.trace["terminated"],truncated=step.trace["truncated"],ending_reason=step.trace["ending_reason"],applied_target=step.trace["PD_target_canvas_xy"]))
     actor=step.actor;raw.append(actor.rgb.copy());props.append(actor.proprio.copy());evaluator_states.append(np.array(step.evaluator["state"]))
    state=evaluator_states[-1];target=np.array(case["goal_state"])
    distance=float(np.linalg.norm(state[2:4]-target[2:4]));angle=float(abs((state[4]-target[4]+np.pi)%(2*np.pi)-np.pi))
    success=distance<c["criteria"]["success_distance"] and angle<np.deg2rad(c["criteria"]["success_angle_degrees"])
    key=case["family_id"]+"_"+mode
    for name,value in dict(rgb=raw,actor_rgb=observed,proprio=props,states=evaluator_states,command=actions,applied_command=applied).items():store[key+"_"+name]=np.asarray(value)
    records.append(dict(family_id=case["family_id"],mode=mode,steps=len(actions),reset_deviation=deviation,distance=distance,angle_error=angle,success=bool(success),contacts=counter.count,trace=trace))
   branches=[]
   for i,command in enumerate(c["candidate_commands"]):
    actor,goal,initial,deviation=reset(case,f"branch{i}");counter=AgentBlockContacts(env.env);steps=[]
    for tick in range(c["candidate_horizon"]):
     if env.ended:raise ValueError("branch ended before H4")
     step=budget.step(env,np.array(command,dtype=np.float32));actor=step.actor
     steps.append(dict(state=step.evaluator["state"],rgb=array_hash(actor.rgb),applied_command=step.trace["applied_command"],applied_target=step.trace["PD_target_canvas_xy"]))
    distance=float(np.linalg.norm(np.array(steps[-1]["state"])[2:4]-np.array(case["goal_state"])[2:4]))
    branches.append(dict(index=i,command=command,contacts=counter.count,distance=distance,trace=steps))
   records.append(dict(family_id=case["family_id"],mode="H4_branches",branches=branches,distance_range=max(b["distance"] for b in branches)-min(b["distance"] for b in branches)))
  validate_lineage(lineages,[dict(family_id=c["family_id"],role="engineering") for c in cases],purpose="engineering")
  coverage=sum(r["distance_range"]>=c["criteria"]["branch_range_min"] and any(b["contacts"]>0 for b in r["branches"]) for r in records if r["mode"]=="H4_branches")
  success=sum(r["success"] for r in records if r["mode"]=="visual_feedback")
  competent=len(cases_to_run)==8 and coverage>=c["criteria"]["branch_coverage_count_min"] and success>=c["criteria"]["feedback_success_count_min"]
  result=dict(schema="aistheion.task-admission-native.v1",unit="T67",status="executed",registration_sha256=reg["_hash"],backend=env.contract,source=env.source_evidence,reset_signatures=reset_refs,lineages=lineages,records=records,engineering_checks=dict(reset_replay=True,protected_identity_exclusion=True,lineage=True,causal_action_timing=True,controller_input_immutability=True,branch_coverage=coverage,visual_success=success),admission=admission_state(c,competent),study_family_payloads_opened=0,training_updates=0,verification_family_count=len(cases_to_run),complete_fixture=len(cases_to_run)==8)
  np.savez_compressed(out/"engineering_arrays.npz",**store);save(out/"result.json",result)
  print(json.dumps(dict(phase="complete",engineering_checks=result["engineering_checks"],admission=result["admission"])),flush=True)
 finally:env.close()


def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--registration",type=Path,required=True);ap.add_argument("--output",type=Path,required=True);ap.add_argument("--ledger",type=Path,required=True)
 args=ap.parse_args();reg=read(args.registration)
 if reg["unit"]!="T67" or reg["registered_unix"]>=time.time():raise ValueError("prior T67 registration required")
 for p,h in reg["pins"].items():
  if sha(ROOT/p)!=h:raise ValueError("pinned input changed: "+p)
 reg["_hash"]=sha(args.registration);args.output.mkdir(parents=True,exist_ok=False)
 budget=NativeBudget(args.ledger,reg["_hash"]);budget.d["runs"].append(dict(output=args.output.name,status="started"));budget.flush()
 try:
  run(reg,args.output,budget);budget.check();budget.d["runs"][-1]["status"]="complete"
 except Exception as exc:
  budget.d["runs"][-1]["status"]="failed";save(args.output/"failure.json",dict(type=type(exc).__name__,message=str(exc)));raise
 finally:budget.flush()


if __name__=="__main__":main()
