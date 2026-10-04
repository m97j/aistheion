# Data provenance and temporal contract

Every episode contains RGB `uint8[T+1,3,H,W]`, proprioception `[T+1,P]`, actions `[T,A]`, timestamps `[T+1]` and termination/truncation `[T]`. Action `a_t` follows observation `o_t` and precedes `o_(t+1)`. The actor sees observations through `t` and actions strictly before `t`; dynamics additionally receives the current/candidate action. Future labels and privileged simulator state are excluded from actor inputs.

Split by source episode and available collection/task/scene groups **before** windowing, augmentation or normalization. Retain immutable source revisions, licenses, hashes, collection lineage, units, action/controller semantics and camera/time alignment. Fit statistics on training episodes only. Exact file/trajectory checks do not resolve near duplicates, unknown collection identities or cross-dataset contamination automatically.

## Current public-data execution case

The converter supports the [immutable LeRobot PushT revision](https://huggingface.co/datasets/lerobot/pusht/tree/7628202a2180972f291ba1bc6723834921e72c19). Its card declares MIT; actual metadata uses LeRobot v3.0. The source contains 206 episodes and 25,650 rows. The engineering subset takes the first 24 source episodes without outcome filtering, converts 3,050 usable transitions to RGB32 and assigns whole episodes to 16 train / 4 developer / 4 test groups by a fixed hash ordering. This internal split is not the official PushT benchmark or an OOD test.

Acquire these exact files from the pinned revision into a new local source directory, preserving relative paths:

```text
README.md
meta/info.json
meta/episodes/chunk-000/file-000.parquet
data/chunk-000/file-000.parquet
videos/observation.image/chunk-000/file-000.mp4
```

Also preserve the [pinned environment source](https://raw.githubusercontent.com/huggingface/gym-pusht/2bdbcc8bda9845f1f822b24bf2a67d61b69605b0/gym_pusht/envs/pusht.py) as `gym_pusht_source.py` in that source directory. Write `gym_pusht_source_provenance.json` with `repository`, `revision`, `source_url` and your actual `retrieved_date`; the revision is `2bdbcc8bda9845f1f822b24bf2a67d61b69605b0`. The converter requires these two geometry-provenance files and includes their hashes in the generated manifest.

The importer pins the three data payload hashes in source code and verifies time/group/shape/range contracts before emitting canonical episodes. It performs no network calls and refuses existing outputs. Install the `public-intake` optional dependencies to decode Parquet/video.

```shell
python scripts/import_lerobot_pusht.py --source work/data/lerobot_pusht_source --output work/data/pusht24_rgb32_v1 --report work/data/pusht24_intake.json --episodes 24 --image-size 32
python scripts/prepare_data.py audit work/data/pusht24_rgb32_v1/manifest.json
```

RGB comes from episode video offsets and row timestamps. The last action lacking a real next observation is dropped; a terminal image is never invented. Truncation marks the conversion boundary rather than inferred environment failure. Source success/done labels are preserved only as auxiliary data, excluded by the actor allowlist.

The [environment source](https://github.com/huggingface/gym-pusht/blob/2bdbcc8bda9845f1f822b24bf2a67d61b69605b0/gym_pusht/envs/pusht.py) defines actions as absolute target XY in a 512×512 workspace. Geometry is mapped by `x/256 - 1`, inverted by `(x+1)*256`; this is not a full-dataset statistical fit. Use `data.normalize=false` for this manifest. Proprioception is the controlled agent's XY, not privileged object pose. The cited environment revision supplies a geometry contract; it is not asserted to be the original collection commit.

## Full-source developer conversion

On 2026-09-10 the same pinned source was also converted on the GPU host using all **206 episodes**, RGB96 images and **25,444 valid transitions** from 25,650 source observations. The previous RGB32 subset was preserved. This is an internal episode-separated developer dataset, not an official benchmark split or a scientific test result. Its canonical manifest identity is `6067aaf8a95c7223c331700ce3cc2b62a069c25c2f4bf2ccff14ce6d70d11f7f`; the separate serialized manifest-file SHA256 is `cb334a7890463d92913e0bb50e12acb124d479ca212b2585e49eebabc6137f00`.

The host's OpenCV AV1 backend could not decode the first frame. The explicit FFmpeg/libdav1d CPU decoder fixed ingestion without transcoding or changing the source video:

```bash
python scripts/import_lerobot_pusht.py \
  --source /remote/data/lerobot_pusht_source \
  --output /remote/data/pusht206_rgb96 \
  --report /remote/metadata/pusht206_intake.json \
  --episodes 206 --image-size 96 --decoder ffmpeg-libdav1d
```

The decoder uses ffprobe presentation timestamps and records decoder provenance. On this actual video, an independent check found all 25,650 `pts_time` and `best_effort_timestamp_time` values identical, finite and strictly increasing, with no missing frames. The source video's SHA256 remained `f58d11857651dad5983c021b56a50a68a6ce19068834c1fb5cac099219fb3a78` before and after conversion. This verifies the inspected file's timestamp path; it does not assume those two timestamp fields are interchangeable for every video. Install FFmpeg with libdav1d support on the execution host before selecting this decoder. [FFmpeg documentation](https://ffmpeg.org/ffmpeg.html), [ffprobe documentation](https://ffmpeg.org/ffprobe.html)

The [capacity probes](gpu_capacity.md) used this conversion. The separate [LeWorldModel author dataset](baselines/lewm.md) contains 18,685 episodes at RGB224 and has a different action-block and normalization contract; it is not relabeled as this LeRobot collection.

The diagnostic CueReach fixture, small PushT subset and short full-source capacity probes test implementation. They do not validate memory necessity, general-purpose representation learning or control transfer. LIBERO HDF5 ingestion support likewise does not establish simulator replay, official evaluation or suitability of an arbitrary occlusion transform. Those require the [research protocol](research_protocol.md).
