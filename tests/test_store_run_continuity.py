"""Store continuity across interrupted sessions: listing a run's snapshots and ledger slices, choosing where to resume,
pruning superseded snapshots and uploading ledger slices."""
import json
from types import SimpleNamespace

import pytest

from aistheion.training.checkpoints import (ledger_rows_upto, list_store_run, prune_store_snapshots, resumable_step,
                                            upload_ledger_slice)

PREFIX = "runs/p003/public-run-v1/B/stage1"


class StoreApi:
    def __init__(self, files, conflicts=0):
        self.files, self.conflicts, self.calls = list(files), conflicts, []
    def repo_info(self, **kwargs):
        self.calls.append(("repo_info", kwargs)); return SimpleNamespace(private=True, sha="c" * 40)
    def list_repo_files(self, **kwargs):
        self.calls.append(("list_repo_files", kwargs)); return list(self.files)
    def create_commit(self, **kwargs):
        self.calls.append(("create_commit", kwargs))
        if self.conflicts:
            self.conflicts -= 1
            error = RuntimeError("412 Client Error"); error.response = SimpleNamespace(status_code=412); raise error
        return SimpleNamespace(oid="d" * 40)


def files_for(steps, ledgers=(), extra=()):
    names = []
    for s in steps:
        names += [f"{PREFIX}/step_{s:08d}/{n}" for n in ("manifest.json", "config.json", "model.safetensors", "trainer_state.pt")]
    names += [f"{PREFIX}/ledgers/metrics_upto_{s:08d}.jsonl" for s in ledgers]
    return names + list(extra)


def test_listing_parses_snapshots_and_ledger_slices_and_ignores_the_rest(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "dummy")
    api = StoreApi(files_for([2000, 4000, 6000], ledgers=[2000, 4000], extra=[f"{PREFIX}/run_contract.json", f"{PREFIX}/refs/latest.json", "runs/p003/other-run/B/stage1/step_00002000/manifest.json"]))
    listing = list_store_run("example/store", PREFIX, api=api)
    assert listing["head"] == "c" * 40
    assert listing["snapshots"] == {2000: f"{PREFIX}/step_00002000", 4000: f"{PREFIX}/step_00004000", 6000: f"{PREFIX}/step_00006000"}
    assert listing["ledgers"] == {2000: f"{PREFIX}/ledgers/metrics_upto_00002000.jsonl", 4000: f"{PREFIX}/ledgers/metrics_upto_00004000.jsonl"}
    assert api.calls[1][1]["revision"] == "c" * 40


def test_resumable_step_prefers_the_latest_snapshot_with_a_ledger_slice():
    listing = {"head": "c" * 40, "snapshots": {2000: "a", 4000: "b", 6000: "c"}, "ledgers": {2000: "l2", 4000: "l4"}}
    assert resumable_step(listing, 16000) == ("resume", 4000)
    assert resumable_step(listing, 16000, require_ledger=False) == ("resume", 6000)
    assert resumable_step({"head": "", "snapshots": {}, "ledgers": {}}, 16000) == ("fresh", 0)
    assert resumable_step({"head": "", "snapshots": {16000: "x", 4000: "y"}, "ledgers": {}}, 16000) == ("complete", 16000)
    assert resumable_step({"head": "", "snapshots": {0: "init"}, "ledgers": {}}, 16000) == ("fresh", 0)


def test_prune_keeps_the_probe_steps_and_the_latest_others_and_retries_a_moved_head(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "dummy")
    monkeypatch.setattr("aistheion.training.checkpoints.time.sleep", lambda seconds: None)
    api = StoreApi(files_for([1000, 2000, 3000, 4000, 5000, 6000, 8000, 9000]), conflicts=1)
    deleted = prune_store_snapshots("example/store", PREFIX, keep_steps=(4000, 8000), keep_latest=2, api=api)
    assert deleted == [1000, 2000, 3000, 5000]
    commits = [args for name, args in api.calls if name == "create_commit"]
    assert len(commits) == 2 and [op.path_in_repo for op in commits[-1]["operations"]] == [f"{PREFIX}/step_{s:08d}/" for s in deleted]
    assert all(op.is_folder for op in commits[-1]["operations"])
    assert prune_store_snapshots("example/store", PREFIX, keep_steps=(4000,), keep_latest=0, api=StoreApi(files_for([4000]))) == []


def test_ledger_slice_truncates_to_the_step_and_uploads_under_the_run(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "dummy")
    ledger = tmp_path / "metrics.jsonl"
    ledger.write_text("".join(json.dumps({"step": s, "total": 0.1}) + "\n" for s in range(1, 7)), encoding="utf-8")
    assert [json.loads(l)["step"] for l in ledger_rows_upto(ledger, 4)] == [1, 2, 3, 4]
    with pytest.raises(ValueError, match="reach"):
        ledger_rows_upto(ledger, 9)
    api = StoreApi([])
    remote = upload_ledger_slice(ledger, "example/store", PREFIX, 4, api=api)
    assert remote == f"{PREFIX}/ledgers/metrics_upto_00000004.jsonl"
    op = api.calls[-1][1]["operations"][0]
    assert op.path_in_repo == remote and op.path_or_fileobj.decode("utf-8").count("\n") == 4
