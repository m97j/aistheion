import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import diagnose_terminal_segment as dts  # noqa: E402

T0 = [50.0, 50.0, 100.0, 100.0, 0.0, 0.0, 0.0]
T1 = [50.0, 50.0, 100.0, 300.0, 0.0, 0.0, 0.0]


def rec(agent, block, cmd):
    return {"native_evaluator": {"state": [agent[0], agent[1], block[0], block[1], 0.0, 0, 0]}, "native_transition": {"applied_command": cmd}}


def test_read_records_bins_and_block20():
    # block approaches from 130 to 5 in 13 steps of 10; agent closes from 100 to 0; commands decay at the end
    records = [rec((50.0, 50.0 + 100.0 - 100.0 * i / 12), (100.0, 100.0 + 130.0 - 10.0 * i), [0.5, 0.0] if i < 10 else [0.1, 0.0]) for i in range(13)]
    row = dts.read_records(records, T0, episode_id="e", required=0, ending="correct_first_choice", success=True)
    assert row["d_block_start"] == 130.0 and row["d_block_end"] == 10.0 and row["block_within20_tick"] == 12 and row["ticks_from_block20_to_end"] == 1
    assert row["bins"]["100+"]["ticks"] == 4 and row["bins"]["0-20"]["ticks"] == 1 and row["bins"]["0-20"]["norm"] == 0.1 and row["norm_first10"] == 0.5
    assert row["agent_distance_at_block20"] == 0.0


def test_teacher_and_policy_sources(tmp_path):
    family = {"families": [{"family_id": "f", "targets": [T0, T1]}], "episodes": [{"episode_id": "p-0", "family_id": "f", "split": "train", "treatment": "conflict", "required_target": 1}, {"episode_id": "p-1", "family_id": "f", "split": "dev", "treatment": "conflict", "required_target": 0}]}
    (tmp_path / "family_manifest.json").write_text(json.dumps(family), encoding="utf-8")
    corpus = tmp_path / "corpus"; (corpus / "evaluator").mkdir(parents=True); (corpus / "manifest.json").write_text("{}", encoding="utf-8")
    free = [rec((50.0, 50.0), (100.0, 300.0 + 30.0 - 10.0 * i), [0.4, 0.0]) for i in range(4)]
    free_records = [{**r, "task_evaluator": {"ending_reason": None, "success": False}} for r in free]; free_records[-1]["task_evaluator"] = {"ending_reason": "correct_first_choice", "success": True}
    (corpus / "evaluator" / "p-0.json").write_text(json.dumps({"free_records": free_records}), encoding="utf-8")
    (corpus / "evaluator" / "p-1.json").write_text(json.dumps({"free_records": free_records}), encoding="utf-8")
    result = dts.run(dts.parse_args(["--corpus", str(corpus), "--family-manifest", str(tmp_path / "family_manifest.json"), "--output", str(tmp_path / "t.json"), "--label", "teacher"]))
    assert result["kind"] == "teacher" and len(result["episodes"]) == 1 and "required1/success" in result["summary"] and result["summary"]["required1/success"]["n"] == 1
    report = {"episodes": [{"episode_id": "q", "family_id": "f", "intervention": "full", "treatment": "conflict", "final": {"required_target": 1, "ending_reason": "free_control_deadline", "success": False}, "records": free}]}
    (tmp_path / "report.json").write_text(json.dumps(report), encoding="utf-8")
    result = dts.run(dts.parse_args(["--report", str(tmp_path / "report.json"), "--family-manifest", str(tmp_path / "family_manifest.json"), "--output", str(tmp_path / "p.json"), "--label", "R", "--seed", "1"]))
    assert result["kind"] == "policy" and result["summary"]["required1/deadline"]["n"] == 1 and result["summary"]["required1/deadline"]["block_within20_share"] == 1.0
