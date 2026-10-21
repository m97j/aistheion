import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import diagnose_engagement_phase as dep  # noqa: E402

TARGET = [50.0, 50.0, 100.0, 100.0, 0.0, 0.0, 0.0]


def episode(name, states, commands, ending):
    truncated = ending == "free_control_deadline"
    return {"episode_id": name, "family_id": "fam", "pair_id": "p", "treatment": "conflict", "intervention": "full", "final": {"required_target": 0, "truncated": truncated, "ending_reason": ending},
            "records": [{"native_evaluator": {"state": s}, "native_transition": {"applied_command": c}} for s, c in zip(states, commands)]}


def test_terminal_components():
    assert dep.terminal_components([50.0, 50.0, 100.0, 100.0, 0.0, 0, 0], TARGET)["component"] == "inside"
    assert dep.terminal_components([50.0, 50.0, 100.0, 100.0, 0.5, 0, 0], TARGET)["component"] == "angle"
    assert dep.terminal_components([50.0, 90.0, 100.0, 100.0, 0.0, 0, 0], TARGET)["component"] == "agent"
    assert dep.terminal_components([50.0, 50.0, 100.0, 140.0, 0.0, 0, 0], TARGET)["component"] == "block"
    assert dep.terminal_components([50.0, 90.0, 100.0, 140.0, 0.0, 0, 0], TARGET)["component"] == "agent_and_block"
    assert dep.angle_error(2 * math.pi - 0.1, 0.1) < 0.21 and dep.terminal_components([50.0, 50.0, 100.0, 100.0, 2 * math.pi + 0.1, 0, 0], TARGET)["inside_angle"]


def test_engagement_and_summary():
    # late engager: agent far from the block, hedged commands for 30 ticks, then the block moves and ends with an angle miss
    states = [[0.0, 0.0, 100.0, 100.0 + 60.0, 0.0, 0, 0]] * 30 + [[50.0, 50.0, 100.0, 100.0, 0.5, 0, 0]] * 10
    late = episode("late", states, [[0.1, 0.0]] * 30 + [[0.5, 0.5]] * 10, "free_control_deadline")
    # early engager that succeeds with full commands
    states_ok = [[40.0 + i, 50.0, 100.0, 120.0 - 4 * i, 0.0, 0, 0] for i in range(6)]
    ok = episode("ok", states_ok, [[0.0, -0.9]] * 6, "correct_first_choice")
    rows = [dep.read_episode(e, [TARGET, TARGET], motion_units=1.0, early_window=20, terminal_window=100) for e in (late, ok)]
    assert rows[0]["late_engager"] and rows[0]["first_motion_tick"] == 30 and rows[0]["command_norm_pre_engagement"] == 0.1 and rows[0]["approach_rate_pre"] == 0.0
    assert rows[0]["terminal"]["end"]["component"] == "angle" and rows[0]["terminal"]["ever_inside_joint_in_window"] and not rows[0]["terminal"]["ever_inside_both_in_window"]
    assert not rows[1]["late_engager"] and rows[1]["first_motion_tick"] == 1 and rows[1]["command_norm_first10"] == 0.9 and rows[1]["approach_rate_pre"] == 0.0 and "terminal" not in rows[1]
    summary = dep.summarize(rows)
    assert summary["engagement"]["deadline_late"]["n"] == 1 and summary["engagement"]["success_early"]["n"] == 1 and summary["engagement"]["success_late"]["n"] == 0
    assert summary["terminal"]["deadline_with_motion"] == 1 and summary["terminal"]["dominant_end_component"] == "angle" and summary["terminal"]["ever_inside_joint_in_window"] == 1


def test_run_writes(tmp_path):
    states = [[0.0, 0.0, 100.0, 160.0, 0.0, 0, 0]] * 3
    report = {"checkpoint_step": 1, "free_horizon": 200, "episodes": [episode("a", states, [[0.2, 0.0]] * 3, "free_control_deadline")]}
    (tmp_path / "r.json").write_text(json.dumps(report), encoding="utf-8"); (tmp_path / "f.json").write_text(json.dumps({"families": [{"family_id": "fam", "targets": [TARGET, TARGET]}]}), encoding="utf-8")
    result = dep.run(dep.parse_args(["--report", str(tmp_path / "r.json"), "--family-manifest", str(tmp_path / "f.json"), "--output", str(tmp_path / "o.json"), "--arm", "R", "--seed", "1"]))
    assert result["summary"]["deadline"] == 1 and result["summary"]["terminal"]["deadline_with_motion"] == 0 and (tmp_path / "o.json").is_file()
