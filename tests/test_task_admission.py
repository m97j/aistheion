from copy import deepcopy
from pathlib import Path
import json
import numpy as np
import pytest
from aistheion.environments.task_admission import family_plan,engineering_cases,validate_lineage,scene_input,admission_state,validate_contract
ROOT=Path(__file__).resolve().parents[1]
def config():return json.loads((ROOT/"configs/evaluation/contact_feedback_admission_v1.json").read_text())
def test_split_precedes_materialization_and_engineering_is_disjoint():
 c=config();p=family_plan(c)
 assert p==family_plan(c)
 assert {r:sum(x["role"]==r for x in p) for r in c["split_counts"]}==c["split_counts"]
 assert not any(x["geometry_materialized"] for x in p)
 assert not set(x["family_id"] for x in p)&set(x["family_id"] for x in engineering_cases(c))
def entry(family,role,name="episode",pose="pose",image="image"):
 return dict(ancestor_family_id=family,role=role,episode_id=name,reset_pose_key=pose,reset_rgb_sha256=image)
def test_family_descendants_keep_role_and_duplicate_reset_cannot_cross_family():
 p=[dict(family_id="a",role="fit"),dict(family_id="b",role="fit")]
 assert validate_lineage([entry("a","fit"),entry("a","fit","branch")],p,purpose="fit")==2
 with pytest.raises(ValueError):validate_lineage([entry("a","fit"),entry("b","fit","b")],p,purpose="fit")
 with pytest.raises(ValueError):validate_lineage([entry("a","developer")],p,purpose="developer")
@pytest.mark.parametrize("purpose",["final_reserved","final","training"])
def test_final_and_unknown_access_denied(purpose):
 with pytest.raises(ValueError):validate_lineage([],family_plan(config()),purpose=purpose)
@pytest.mark.parametrize("tick",[0,5,6,9,10,24])
def test_blackout_boundaries_independence_and_no_mutation(tick):
 c=config();rgb=np.full((3,96,96),71,dtype=np.uint8);first=np.full_like(rgb,29)
 got=scene_input(rgb,tick,"blackout_reactive",first,c)
 assert np.all(got==(0 if 6<=tick<10 else 71))
 got[:]=99;assert np.all(rgb==71)
 assert np.all(scene_input(rgb,tick,"frozen_first_scene",first,c)==29)
@pytest.mark.parametrize("tick",[-1,25,True,6.0])
def test_noncontract_ticks_rejected(tick):
 with pytest.raises(ValueError):scene_input(np.zeros((3,96,96),dtype=np.uint8),tick,"visual_feedback",np.zeros((3,96,96),dtype=np.uint8),config())
def test_engineering_pass_cannot_promote_scientific_admission():
 out=admission_state(config(),True)
 assert out["engineering_passed"] and out["pending"] and not out["scientific_training_permitted"] and not out["final_access_permitted"]
@pytest.mark.parametrize("flag",["scientific_training_permitted","final_access_permitted","post_training_permitted","study_family_geometry_materialized"])
def test_unearned_admission_flags_rejected(flag):
 c=deepcopy(config());c[flag]=True
 with pytest.raises(ValueError):validate_contract(c)


def test_budget_write_retries_transient_lock_without_dropping_charge(tmp_path,monkeypatch):
 import sys
 sys.path.insert(0,str(ROOT/"scripts"))
 from validate_task_admission import write_budget
 target=tmp_path/"ledger.json";target.write_text('{"transitions": 4}')
 original=Path.replace;calls=[]
 def flaky(self,destination):
  calls.append(1)
  if len(calls)<3:raise PermissionError("simulated transient Windows lock")
  return original(self,destination)
 monkeypatch.setattr(Path,"replace",flaky)
 write_budget(target,{"transitions":5})
 assert len(calls)==3 and json.loads(target.read_text())["transitions"]==5
