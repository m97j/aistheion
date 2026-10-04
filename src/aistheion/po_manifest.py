"""Developer-only physical-family splits for paired PushT cue treatments.

This metadata layer does not collect trajectories, certify reachability or
validate memory. Evaluator identities and cue assignments are not actor inputs.
"""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import re
from typing import Mapping, Sequence

import numpy as np

from .environments.po_audit import CUE_CODES, POAuditContract, _validate_targets


SCHEMA_VERSION = "sensorimotor.po_families.v1-developer"
SPLITS = ("train", "dev", "test")
_FAMILY_KEYS = frozenset({"family_id", "initial_state", "targets", "prefix_commands",
                         "native_source_sha256", "producer_sha256", "cue_assets_sha256",
                         "family_seed"})


def _digest(value) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _sha(value, field):
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError(f"{field} must be a lowercase SHA256")
    return value


def _name(value, field):
    if not isinstance(value, str) or not re.fullmatch("[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", value):
        raise ValueError(f"{field} requires a safe ASCII identifier")
    return value


def _uint32(value, field):
    if type(value) is not int or not 0 <= value < 2**32:
        raise ValueError(f"{field} must be a uint32 integer")
    return value


def _numeric(value, shape, field):
    array = np.asarray(value)
    if array.shape != shape or array.dtype.kind not in "fiu" or not np.isfinite(array).all():
        raise ValueError(f"{field} requires a finite numeric array of shape {shape}")
    array = array.astype(np.float64)
    # Numeric container dtype, integer spelling and signed zeros are not lineage.
    array[array == 0] = 0
    return array


def make_family_record(*, family_id: str, initial_state, targets, prefix_commands,
                       native_source_sha256: str, producer_sha256: str,
                       cue_assets_sha256: Sequence[str], family_seed: int) -> dict:
    """Register explicit physical values before assigning any cue treatment.

    Target order is retained for cue correspondence, but is ignored by the
    leakage grouping. Cue hashes are renderer outputs, not proof of semantics.
    """
    initial = _numeric(initial_state, (7,), "initial_state")
    goal_values = _numeric(targets, (2, 7), "targets")
    if not 0 <= initial[4] < 2 * np.pi:
        raise ValueError("initial angle must use the native [0,2*pi) convention")
    _validate_targets(goal_values)
    commands = np.asarray(prefix_commands)
    if commands.ndim != 2 or commands.shape[1] != 2 or commands.shape[0] < 1:
        raise ValueError("prefix_commands require a nonempty Tx2 array")
    commands = _numeric(commands, commands.shape, "prefix_commands")
    if np.any(np.abs(commands) > 1):
        raise ValueError("prefix commands must satisfy the bounded action contract")
    if not isinstance(cue_assets_sha256, (list, tuple)) or len(cue_assets_sha256) != 2:
        raise ValueError("exactly two ordered cue asset hashes are required")
    cues = [_sha(value, "cue asset") for value in cue_assets_sha256]
    if cues[0] == cues[1]:
        raise ValueError("paired targets require visibly distinct cue assets")
    return {"family_id": _name(family_id, "family_id"), "initial_state": initial.tolist(),
            "targets": goal_values.tolist(), "prefix_commands": commands.tolist(),
            "native_source_sha256": _sha(native_source_sha256, "native source"),
            "producer_sha256": _sha(producer_sha256, "producer"),
            "cue_assets_sha256": cues, "family_seed": _uint32(family_seed, "family_seed")}


def _family(value):
    if not isinstance(value, dict) or set(value) != _FAMILY_KEYS:
        raise ValueError("family record fields differ from the registered schema")
    return make_family_record(**value)


def _aliases(family):
    """Conservative exact physical aliases, excluding metadata and treatments."""
    initial = family["initial_state"]
    # Native success ignores target velocity. Changing it cannot create an
    # independent target-pair holdout. Agent XY remains part of native success.
    goals = sorted((goal[:5] for goal in family["targets"]))
    return {"initial": _digest(["initial", initial]),
            "prefix": _digest(["prefix", initial, family["prefix_commands"]]),
            "target_pair": _digest(["target_pair", goals])}


def _components(families):
    parents = list(range(len(families)))

    def root(index):
        while index != parents[index]:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    registry = {}
    aliases = [_aliases(family) for family in families]
    for index, keys in enumerate(aliases):
        for key in keys.values():
            if key in registry:
                parents[root(index)] = root(registry[key])
            registry[key] = index
    members = {}
    for index in range(len(families)):
        members.setdefault(root(index), []).append(index)
    result = []
    for indices in members.values():
        identities = sorted({key for i in indices for key in aliases[i].values()})
        result.append({"component_id": "physical-" + _digest(identities),
                       "family_ids": sorted(families[i]["family_id"] for i in indices)})
    return sorted(result, key=lambda row: row["component_id"]), aliases


def _contract(value):
    if isinstance(value, POAuditContract):
        return value
    # reveal_at_decision is omitted from serialized treatments when False, so earlier freezes validate unchanged.
    if not isinstance(value, dict) or set(value) | {"reveal_at_decision"} != set(asdict(POAuditContract())):
        raise ValueError("treatment must be a complete POAuditContract")
    value = dict(value); value.setdefault("reveal_at_decision", False)
    value["cue_windows"] = tuple(tuple(window) for window in value["cue_windows"])
    value["cue_roi"] = tuple(value["cue_roi"])
    return POAuditContract(**value)


def build_developer_manifest(families: Sequence[dict], *,
                             treatments: Mapping[str, POAuditContract | dict],
                             split_counts: Mapping[str, int], split_seed: int,
                             cue_root: int, cue_code: str = "target_render") -> dict:
    """Split connected physical components, then derive both sides per treatment.

    Counts refer to components, not episodes or requested family labels. All
    exact aliases stay together, including aliases connected transitively.
    Input order is immaterial. Adding families requires a new manifest freeze.
    The cue code names the registered cue assets; the default (the target
    render) is omitted from the manifest so earlier freezes validate unchanged.
    """
    if not isinstance(families, (list, tuple)) or not families:
        raise ValueError("families must be a nonempty sequence")
    if cue_code not in CUE_CODES:
        raise ValueError(f"cue_code must be one of {CUE_CODES}")
    families = sorted((_family(value) for value in families), key=lambda row: row["family_id"])
    if len({row["family_id"] for row in families}) != len(families):
        raise ValueError("duplicate family_id")
    if len({row["native_source_sha256"] for row in families}) != 1:
        raise ValueError("one pinned native environment source is required per manifest")
    _uint32(split_seed, "split_seed")
    _uint32(cue_root, "cue_root")
    if split_seed == cue_root:
        raise ValueError("register separate split and cue roots")
    if not isinstance(treatments, Mapping) or not treatments:
        raise ValueError("at least one registered cue treatment is required")
    contracts = {_name(name, "treatment"): _contract(value)
                 for name, value in sorted(treatments.items())}
    if any(len(row["prefix_commands"]) != contract.decision_tick
           for row in families for contract in contracts.values()):
        raise ValueError("every treatment must match the registered physical prefix length")
    if not isinstance(split_counts, Mapping) or set(split_counts) != set(SPLITS):
        raise ValueError("split_counts must explicitly declare train, dev and test")
    if any(type(value) is not int or value < 0 for value in split_counts.values()):
        raise ValueError("split component counts must be nonnegative integers")
    if split_counts["train"] < 1:
        raise ValueError("at least one training component is required")
    components, aliases = _components(families)
    if sum(split_counts.values()) != len(components):
        raise ValueError("split counts must equal the number of connected physical components")
    ranked = sorted(components, key=lambda row: _digest(
        ["po-split-v1", split_seed, row["component_id"]]))
    offset = 0
    assignment = {}
    for split in SPLITS:
        for component in ranked[offset:offset + split_counts[split]]:
            component["split"] = split
            for family_id in component["family_ids"]:
                assignment[family_id] = component
        offset += split_counts[split]
    serialized = {name: {k: v for k, v in asdict(value).items() if k != "reveal_at_decision" or v} for name, value in contracts.items()}
    records = []
    for family in families:
        family_hash = _digest(family)
        component = assignment[family["family_id"]]
        # Target balancing is exact within a pair; hashing is not a proof of
        # statistical independence or of cue semantic correspondence.
        first = int(_digest(["po-cue-v1", cue_root, family_hash]), 16) % 2
        for name, contract in contracts.items():
            pair_id = "pair-" + _digest([family_hash, name, serialized[name], cue_root])
            for side in (0, 1):
                cue_values = [first ^ side ^ (event % 2)
                              for event in range(len(contract.cue_windows))]
                record = {"episode_id": pair_id + f"-{side}", "pair_id": pair_id,
                          "family_id": family["family_id"], "family_sha256": family_hash,
                          "group_id": component["component_id"], "split": component["split"],
                          "treatment": name, "side": side, "cue_values": cue_values,
                          "required_target": cue_values[-1]}
                record["record_sha256"] = _digest(record)
                records.append(record)
    manifest = {"schema_version": SCHEMA_VERSION, "status": "developer_metadata_only",
                "memory_requirement_validated": False, "trajectories_collected": False,
                "cue_assignment_policy": "po-cue-v1_sha256_cue_root_family_hash_low_bit",
                "split_policy": {"method": "physical_connected_components_hash_rank_v1",
                                 "split_seed": split_seed, "component_counts": dict(split_counts)},
                "cue_root": cue_root, "families": families,
                "physical_aliases": {family["family_id"]: alias for family, alias in zip(families, aliases)},
                "components": sorted(components, key=lambda row: row["component_id"]),
                "treatments": serialized,
                "episodes": records}
    if cue_code != "target_render":
        manifest["cue_code"] = cue_code
    # Use JSON-native values for canonical round trips, independent of tuples.
    manifest = json.loads(json.dumps(manifest, allow_nan=False))
    manifest["manifest_sha256"] = _digest(manifest)
    return manifest


def validate_manifest(manifest: dict) -> dict:
    """Recompute components, split assignments and every paired descriptor."""
    if not isinstance(manifest, dict):
        raise ValueError("PO family manifest must be an object")
    try:
        expected = build_developer_manifest(manifest["families"], treatments=manifest["treatments"],
            split_counts=manifest["split_policy"]["component_counts"],
            split_seed=manifest["split_policy"]["split_seed"], cue_root=manifest["cue_root"],
            cue_code=manifest.get("cue_code", "target_render"))
    except (KeyError, TypeError, IndexError) as exc:
        raise ValueError("malformed PO family manifest") from exc
    if manifest != expected:
        raise ValueError("PO manifest differs from recomputed provenance, partitions or canonical hash")
    return expected


def write_manifest(path: str | Path, manifest: dict) -> Path:
    """Validate and create exclusively; never overwrite a registered freeze."""
    manifest = validate_manifest(manifest)
    path = Path(path)
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(manifest, handle, indent=2, allow_nan=False)
        handle.write("\n")
    return path


def load_manifest(path: str | Path) -> dict:
    with Path(path).open(encoding="utf-8") as handle:
        return validate_manifest(json.load(handle))


def validate_episode_bindings(manifest: dict, episode_manifest: dict) -> dict:
    """Check the complete descriptor-to-episode join, without opening arrays.

    The ordinary episode audit must still validate paths, file/content hashes,
    observation/action alignment and array allowlists before training.
    """
    from .data import SCHEMA_VERSION as EPISODE_SCHEMA, canonical_manifest_hash

    manifest = validate_manifest(manifest)
    if not isinstance(episode_manifest, dict) or episode_manifest.get("schema_version") != EPISODE_SCHEMA:
        raise ValueError("bindings require the existing episode manifest schema")
    if episode_manifest.get("manifest_sha256") != canonical_manifest_hash(episode_manifest):
        raise ValueError("episode manifest canonical SHA256 mismatch")
    if episode_manifest.get("po_family_manifest_sha256") != manifest["manifest_sha256"]:
        raise ValueError("episode manifest must bind the exact PO family manifest")
    rows = episode_manifest.get("episodes")
    if not isinstance(rows, list) or not rows or any(not isinstance(row, dict) for row in rows):
        raise ValueError("episode bindings require nonempty episode objects")
    expected = {row["episode_id"]: row for row in manifest["episodes"]}
    seen = set()
    for row in rows:
        episode_id = row.get("episode_id")
        if not isinstance(episode_id, str) or episode_id not in expected or episode_id in seen:
            raise ValueError("bound episodes must have unique registered descriptor IDs")
        seen.add(episode_id)
        descriptor = expected[episode_id]
        if any(row.get(key) != descriptor[key] for key in ("group_id", "split")):
            raise ValueError("episode group or split differs from its physical descriptor")
        if row.get("po_record_sha256") != descriptor["record_sha256"]:
            raise ValueError("episode descriptor hash mismatch")
    if seen != set(expected):
        raise ValueError("collected episode bindings omit registered paired descriptors")
    return {"po_family_manifest_sha256": manifest["manifest_sha256"],
            "episode_manifest_sha256": episode_manifest["manifest_sha256"],
            "bound_episode_count": len(seen), "metadata_bindings_valid": True,
            "trajectory_bytes_verified": False, "memory_requirement_validated": False}


def train_statistics_plan(manifest: dict, *, episode_ids: Sequence[str] | None = None) -> dict:
    """Authorize only registered training episodes, never held-out or windows.

    This does not fit statistics or verify any trajectory bytes. The collector
    must bind these IDs and groups to the separate audited episode manifest.
    """
    manifest = validate_manifest(manifest)
    by_id = {row["episode_id"]: row for row in manifest["episodes"]}
    if episode_ids is None:
        episode_ids = [key for key, row in by_id.items() if row["split"] == "train"]
    if not isinstance(episode_ids, (list, tuple)) or not episode_ids:
        raise ValueError("statistics require a nonempty explicit episode selection")
    if any(not isinstance(value, str) for value in episode_ids) or len(set(episode_ids)) != len(episode_ids):
        raise ValueError("statistics episode IDs must be unique strings")
    selected = []
    for episode_id in sorted(episode_ids):
        record = by_id.get(episode_id)
        if record is None or record["split"] != "train":
            raise ValueError("statistics may use registered train episodes only")
        selected.append({key: record[key] for key in ("episode_id", "record_sha256", "group_id")})
    result = {"manifest_sha256": manifest["manifest_sha256"], "source_split": "train",
              "statistics_fitted": False, "trajectory_bytes_verified": False,
              "weighting": "one_pass_per_selected_episode_before_windowing",
              "episodes": selected}
    result["selection_sha256"] = _digest(result)
    return result
