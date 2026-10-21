import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import diagnose_route_execution as dre  # noqa: E402

REQ = [0.0, 0.0, 100.0, 100.0, 0.0, 0.0, 0.0]
OTH = [0.0, 0.0, 100.0, 300.0, 0.0, 0.0, 0.0]


def episode(name, blocks, ending, required=0, treatment="conflict"):
    truncated = ending == "free_control_deadline"
    return {"episode_id": f"fam-a-{name}", "pair_id": "pair-x", "side": 0, "treatment": treatment, "intervention": "full", "family_id": "fam-a",
            "final": {"required_target": required, "truncated": truncated, "success": ending == "correct_first_choice", "ending_reason": ending},
            "records": [{"native_evaluator": {"state": [5.0, 5.0, x, y, 0.0, 0.0, 0.0]}} for x, y in blocks]}


def test_modes_and_summary():
    stall = episode("stall", [(100.0, 200.0)] * 20, "free_control_deadline")
    slow = episode("slow", [(100.0, 200.0 - 2 * i) for i in range(30)], "free_control_deadline")  # ends 42 from the target: below half of 100
    wrong = episode("wrong", [(100.0, 200.0 + 2 * i) for i in range(30)], "free_control_deadline")
    wander = episode("wander", [(100.0 + 3 * i, 200.0) for i in range(20)], "free_control_deadline")
    win = episode("win", [(100.0, 200.0 - 10 * i) for i in range(8)], "correct_first_choice")
    rows = [dre.classify_episode(e, [REQ, OTH], stall_units=10.0, approach_ratio=0.5, motion_units=1.0) for e in (stall, slow, wrong, wander, win)]
    assert [r["mode"] for r in rows] == ["stall", "approach_slow", "misrouted", "wandering", None]
    assert rows[0]["first_motion_tick"] is None and rows[1]["first_motion_tick"] == 1
    assert rows[1]["gain_required"] == 58.0 and rows[2]["gain_other"] == 58.0
    summary = dre.summarize(rows)
    assert summary["deadline_episodes"] == 4 and summary["success_episodes"] == 1
    assert summary["deadline_modes"] == {"stall": 1, "misrouted": 1, "approach_slow": 1, "wandering": 1}
    assert summary["deadline_median"]["never_moved"] == 1 and summary["success_median"]["free_actions_to_success"] == 8
    assert summary["deadline_by_family"] == {"fam-a": {"stall": 1, "misrouted": 1, "approach_slow": 1, "wandering": 1}}


def test_run_filters_treatment_and_writes(tmp_path):
    report = {"checkpoint_step": 1000, "free_horizon": 200, "episodes": [episode("c", [(100.0, 200.0)] * 5, "free_control_deadline"), episode("r", [(100.0, 200.0)] * 5, "free_control_deadline", treatment="retained")]}
    (tmp_path / "report.json").write_text(json.dumps(report), encoding="utf-8")
    (tmp_path / "families.json").write_text(json.dumps({"families": [{"family_id": "fam-a", "targets": [REQ, OTH]}]}), encoding="utf-8")
    args = dre.parse_args(["--report", str(tmp_path / "report.json"), "--family-manifest", str(tmp_path / "families.json"), "--output", str(tmp_path / "out.json"), "--arm", "R", "--seed", "1"])
    result = dre.run(args)
    assert result["summary"]["episodes"] == 1 and result["episodes"][0]["treatment"] == "conflict"
    assert json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))["script_sha256"] == result["script_sha256"]
