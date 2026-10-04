# Developer physical-family split manifest

`aistheion.po_manifest` registers physical families before expanding paired
cue treatments. It complements the [episode data contract](../data.md) and
[PO evaluation proposal](../evaluation/po_contract.md). The schema is
`sensorimotor.po_families.v1-developer`. Its generated status remains
`developer_metadata_only`, `trajectories_collected=false` and
`memory_requirement_validated=false`.

This module validates metadata and deterministic partition membership. It does
not collect training data, validate target reachability, fit normalization or
establish learned memory utility. The existing episode loader remains unchanged;
this metadata schema is deliberately distinct from `sensorimotor.episode.v1`.

## Register physical values first

`make_family_record(...)` accepts a seven-value initial native state, two ordered
seven-value targets, bounded `T x 2` prefix commands, a native source hash, a
producer source hash, two ordered cue-image hashes and a family seed. All values
are explicit. It performs no sampling, downloading or simulator calls. The
collector retains the rendered-cue-to-target correspondence and any execution
evidence separately; declaring an image hash does not prove its semantics.

`build_developer_manifest(...)` accepts these family records, named
`POAuditContract` treatments, separate split/cue roots and explicit component
counts for `train`, `dev` and `test`. All treatments currently share the same
registered prefix length and first free decision. A different gap/prefix needs
its own family record; it must not be silently padded or truncated.

```python
from aistheion.environments.po_audit import POAuditContract
from aistheion.po_manifest import build_developer_manifest

# collected_family_records come from the separately audited physical producer.
# These counts require exactly twelve connected physical components.
manifest = build_developer_manifest(
    collected_family_records,
    treatments={
        "retained": POAuditContract(),
        "conflict": POAuditContract(cue_windows=((0, 2), (4, 6))),
    },
    split_counts={"train": 8, "dev": 4, "test": 0},
    split_seed=19,
    cue_root=71,
)
```

This example is not a frozen scientific sample allocation. A zero test count is
explicitly permitted for developer work. A nonempty internal test partition is
not an official benchmark or an authorization to inspect final evaluation data.

## Aliases and partition assignment

Families are connected by any of these exact physical identities:

- The same initial native state, even when the action prefix is changed.
- The same initial state and action prefix. A common zero-action prefix alone
  does not connect unrelated physical states.
- The same unordered pair of native target-success geometries. Target velocity
  is excluded because native success ignores it; target agent XY is retained.

Connections are transitive. For example, a shared initial state connecting A to
B and a shared target pair connecting B to C keep all three in one partition.
Family IDs, seeds, producer labels, cue images, cue roots, treatment names and
target ordering cannot bypass these aliases. One pinned native environment
source is required within a manifest. Conservative grouping by a repeated
initial state prevents shortened/extended prefix variants from becoming an
independent holdout.

Integer/float spelling, array dtype and signed zero are normalized. No arbitrary
rounding tolerance is used. Near duplicates, symmetries, unknown common source
episodes, or one shared target within otherwise different target pairs are not
automatically merged. The physical producer must register upstream family
lineage and review these cases before a scientific split freeze. This exact
alias audit is not a general proof of dataset independence.

Connected components are ordered by a domain-separated hash of the split seed
and physical component identity; explicit counts allocate them to partitions.
Counts refer to independent components, not family labels or episode variants.
Insufficient components cause an error. Input ordering cannot change the result.
Adding or editing physical families changes the manifest and requires a new
freeze; append stability is not promised.

Each treatment then produces both complementary cue assignments. The conflict
treatment changes its authoritative assignment. Each episode descriptor records
its component `group_id`, partition, physical family hash, treatment, pair,
side, assignment and descriptor hash. These are evaluator and data-provenance
fields, never extra actor inputs. Both sides and every treatment stay in the
same component partition. Seed hashing is an implementation discipline, not a
proof of statistical independence.

The manifest explicitly names its assignment policy as
`po-cue-v1_sha256_cue_root_family_hash_low_bit`. This is distinct from the
historical `make_pair_plan(pair_index, family_root, cue_root, contract)` diagnostic
scheme. Using the same numeric roots does not make their assignments equivalent.
Existing diagnostic traces retain their original plan and provenance; they must
not be relabeled as episodes produced from these new descriptors. A prospective
manifest may reuse physically witnessed initial states, targets and cue asset
hashes while still declaring `trajectories_collected=false`.

A future collector must consume each paired descriptor's explicit `cue_values`
and `required_target`, check them against the registered treatment and retain the
manifest and descriptor hashes in its output. It must not call the historical
seed-derived planner again to reconstruct assignments. The new scheme does not
claim a NumPy RNG seed; fabricating one merely to fit the old `PairPlan` container
would misstate provenance. The collector described below uses a separate explicit
assignment dataclass with `cue_seed=None`, descriptor hashes and the declared
policy. Historical diagnostic episodes keep their original plan.

## Validation and train-only statistics

`validate_manifest(...)` recomputes physical components, partitions and every
episode descriptor, then checks the entire canonical manifest. Recomputing only
an envelope checksum cannot hide a moved episode, forged group, missing pair
member or promoted memory-validation flag. `write_manifest(...)` creates a new
file exclusively; it never overwrites a registered artifact.

`train_statistics_plan(...)` accepts only unique registered training episode
IDs, or selects all training descriptors. It returns their exact manifest and
descriptor hashes, retaining `statistics_fitted=false` and
`trajectory_bytes_verified=false`. Held-out, unknown or duplicate IDs fail.
Its declared weighting is one pass over each selected complete episode before
windowing; overlapping windows must not multiply normalization contributions.
Selecting multiple treatments counts each selected episode once and therefore
changes the sampling weights. Record that choice before fitting.

The next collector must bind each descriptor to the actual episode file/hash,
copy the component identity into its `group_id`, preserve the exact episode ID
and split, put `po_record_sha256` in each episode row and
`po_family_manifest_sha256` in the episode manifest. The implemented
`validate_episode_bindings(...)` requires the exact complete descriptor set,
checks those identities and rejects changed group/split assignments, omitted
pair members and duplicate records. It validates metadata only. Run the existing
byte/content/temporal episode audit before training as a separate check. Only
then can the existing train-only population statistics be computed over those
files. This module provides the eligibility and provenance contract; it is not
yet a collected dataset or a trainer integration.

## Bounded scripted developer collector

`scripts/collect_po_developer.py` implements the first concrete consumer of this
manifest. It is restricted to four witnessed physical families, the two paired
cue treatments, sixteen episode descriptors, three training components and one
developer component. It rejects any test partition. The teacher chooses the
recorded correct physical route using evaluator-only target identity; it is not
a trained policy or a revealed-goal learned baseline.

```shell
python scripts/collect_po_developer.py \
  --family-manifest /data/po_families_v1.json \
  --construction /metadata/construction_v1.json \
  --validation /metadata/validation_b_v1.json \
  --output-dir /data/po_scripted_developer_v1
```

Before creating outputs it verifies the source pin map, native package identity,
Python/package versions, the construction-file binding, fresh-process physical
replay, explicit initial state and ordered targets, family seed, cue assets,
prefix and both treatments. The family producer pin is the canonical SHA256 of
the complete scoped physical source map, rather than one source file. It matches
physical values uniquely instead of assuming a correspondence between filenames,
family labels and list positions. Native execution then independently checks
the pinned contract and live cue hashes, and uses the common neutral reset plus
assignment-invariance check.

The writer preserves RGB at `3 x 288 x 224` and emits only RGB, proprioception,
actions, timestamps and termination/truncation arrays. Numeric targets, hidden
state, route identity, goal channels and provenance remain outside learner NPZ
arrays. Separate evaluator JSON retains physical traces, explicit assignments
and reset evidence. Every episode must end at the required first-choice target;
a failed route preserves a failed collection report instead of silently dropping
the episode. Existing outputs are never overwritten.

After all sixteen episodes it checks descriptor bindings, runs the existing
episode file/content/temporal audit, and computes complete-training-episode
normalization. Reports retain `trained_policy=false`,
`memory_requirement_validated=false` and `scientific_holdout=false`. Implementation
and synthetic contract tests do not establish that a particular collection run
passed; inspect that run's report and artifact hashes separately.

Scientific acceptance still requires actual target-level reachability, exclusive
first-choice execution, producer replay, no observable shortcuts, tuned reveal
and reactive controls, equal-history learning comparisons and an independently
registered held-out family distribution.
