"""Merge a base PO developer corpus with train-only extension corpora into one episode corpus.

The base corpus keeps every episode and split. Each extension corpus contributes training episodes
only; an extension family whose physical alias (initial state, prefix or target pair) matches a
family already merged is dropped so that no held-out physical component can reappear in training.
Episode files are copied byte for byte (their recorded hashes stay valid), the merged episode
manifest is written with the usual canonical hash, the proprioception / action statistics are refit
on all training episodes, and the family manifests of every input are kept beside the result for
provenance. The developer episodes are evaluated with the base family manifest, unchanged.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from aistheion.data import audit_manifest, file_sha256, load_manifest, train_normalization, write_manifest  # noqa: E402
from aistheion.po_manifest import validate_episode_bindings, validate_manifest  # noqa: E402

COPIED_FIELDS = ("source_url", "source_revision", "license", "evidence_tier", "teacher", "normalization_policy", "image_shape")


def _read_corpus(directory: Path) -> dict:
    directory = Path(directory)
    episodes = load_manifest(directory / "manifest.json")
    families = validate_manifest(json.loads((directory / "family_manifest.json").read_text(encoding="utf-8")))
    bindings = validate_episode_bindings(families, episodes)
    return {"dir": directory, "episodes": episodes, "families": families, "bindings": bindings,
            "family_manifest_sha256": families["manifest_sha256"], "family_file_sha256": file_sha256(directory / "family_manifest.json")}


def _alias_keys(families: dict, family_id: str) -> set[str]:
    return set(families["physical_aliases"][family_id].values())


def merge(base_dir: Path, extra_dirs: list[Path], output_dir: Path, *, dataset_id: str) -> dict:
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"{output_dir} exists; a merge never overwrites")
    base = _read_corpus(base_dir)
    extras = [_read_corpus(d) for d in extra_dirs]
    for extra in extras:
        for key in COPIED_FIELDS:
            if extra["episodes"].get(key) != base["episodes"].get(key):
                raise ValueError(f"extension {extra['dir']} differs from the base in {key}")
        if any(record["split"] != "train" for record in extra["episodes"]["episodes"]):
            raise ValueError(f"extension {extra['dir']} must contain training episodes only")
        if extra["families"].get("cue_code", "target_render") != base["families"].get("cue_code", "target_render"):
            raise ValueError("cue code differs between the base and an extension")
    seen_aliases: set[str] = set()
    for family in base["families"]["families"]:
        seen_aliases |= _alias_keys(base["families"], family["family_id"])
    (output_dir / "episodes").mkdir(parents=True, exist_ok=False)
    (output_dir / "family_manifests").mkdir()
    records, dropped, sources, used_paths, used_ids = [], [], [], set(), set()

    def take(corpus: dict, keep_family) -> int:
        count = 0
        family_of = {row["episode_id"]: row["family_id"] for row in corpus["families"]["episodes"]}
        for record in corpus["episodes"]["episodes"]:
            family_id = family_of.get(record["episode_id"])
            if family_id is None:
                raise ValueError(f"episode {record['episode_id']} is not bound to a family")
            if not keep_family(family_id):
                continue
            if record["path"] in used_paths or record["episode_id"] in used_ids:
                raise ValueError(f"episode path or id collides across corpora: {record['path']}")
            used_paths.add(record["path"]); used_ids.add(record["episode_id"])
            source = corpus["dir"] / record["path"]; target = output_dir / record["path"]
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            if file_sha256(target) != record["sha256"]:
                raise ValueError(f"copied episode hash differs: {record['path']}")
            records.append(dict(record)); count += 1
        return count

    n_base = take(base, lambda family_id: True)
    name = base["dir"].name
    shutil.copyfile(base["dir"] / "family_manifest.json", output_dir / "family_manifests" / f"{name}.json")
    sources.append({"corpus": name, "role": "base", "manifest_sha256": base["episodes"]["manifest_sha256"], "family_manifest_sha256": base["family_manifest_sha256"], "episodes": n_base,
                    "split_counts": {s: sum(r["split"] == s for r in base["episodes"]["episodes"]) for s in ("train", "dev", "test")}})
    for extra in extras:
        kept = set()
        for family in extra["families"]["families"]:
            keys = _alias_keys(extra["families"], family["family_id"])
            if keys & seen_aliases:
                dropped.append({"corpus": extra["dir"].name, "family_id": family["family_id"], "reason": "physical alias already merged"})
                continue
            seen_aliases |= keys; kept.add(family["family_id"])
        n_extra = take(extra, lambda family_id, kept=kept: family_id in kept)
        name = extra["dir"].name
        shutil.copyfile(extra["dir"] / "family_manifest.json", output_dir / "family_manifests" / f"{name}.json")
        sources.append({"corpus": name, "role": "extension_train_only", "manifest_sha256": extra["episodes"]["manifest_sha256"], "family_manifest_sha256": extra["family_manifest_sha256"],
                        "episodes": n_extra, "families_kept": len(kept), "families_dropped": len(extra["families"]["families"]) - len(kept)})
    family_binding = hashlib.sha256(json.dumps([s["family_manifest_sha256"] for s in sources], sort_keys=True).encode("utf-8")).hexdigest()
    manifest = {"schema_version": base["episodes"]["schema_version"], "dataset_id": dataset_id, **{key: base["episodes"][key] for key in COPIED_FIELDS if key in base["episodes"]},
                "po_family_manifest_sha256": family_binding, "po_family_manifests": [s["family_manifest_sha256"] for s in sources],
                "merge_policy": "base episodes and splits unchanged; extension episodes train only; extension families with a physical alias already merged are dropped",
                "merged_from": sources, "episodes": records}
    manifest_path = write_manifest(output_dir / "manifest.json", manifest)
    audit = audit_manifest(manifest_path)
    if not audit["valid"]:
        raise ValueError("merged corpus audit failed: " + "; ".join(audit["errors"][:5]))
    normalization = train_normalization(manifest_path)
    (output_dir / "normalization.json").write_text(json.dumps(normalization, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    report = {"status": "passed", "utc_unix": time.time(), "output": str(output_dir), "dataset_id": dataset_id, "manifest_sha256": json.loads(manifest_path.read_text(encoding="utf-8"))["manifest_sha256"],
              "manifest_file_sha256": file_sha256(manifest_path), "split_counts": audit["split_counts"], "episodes": len(records), "sources": sources, "dropped_families": dropped,
              "audit_warnings": audit["warnings"], "normalization_counts": {k: v["count"] for k, v in normalization.items() if isinstance(v, dict)}}
    (output_dir / "merge_manifest.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", type=Path, required=True, help="base corpus directory (manifest.json + family_manifest.json)")
    parser.add_argument("--extra", type=Path, action="append", default=[], help="train-only extension corpus directory (repeatable)")
    parser.add_argument("--output", type=Path, required=True, help="output corpus directory (must not exist)")
    parser.add_argument("--dataset-id", required=True)
    args = parser.parse_args(argv)
    if not args.extra:
        parser.error("at least one --extra corpus is required")
    report = merge(args.base, args.extra, args.output, dataset_id=args.dataset_id)
    print(json.dumps({k: report[k] for k in ("status", "episodes", "split_counts", "manifest_sha256")} | {"dropped_families": len(report["dropped_families"])}))


if __name__ == "__main__":
    main()
