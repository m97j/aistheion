# Record integrity

How the records in this repository are stored, how a recorded hash is checked, and what was edited after the fact.

## Byte-for-byte storage

Files are stored byte-for-byte (`.gitattributes`: `* -text`). Some records and sources keep CRLF or mixed line endings as they were written, so do not normalize line endings. A sha256 that a record gives for a file is over the exact bytes of that file. Not every recorded hash is a file hash: a data or corpus manifest carries its own `manifest_sha256`, computed over its canonical JSON without that field, and records often cite that carried value (the `manifest_sha256` of a checkpoint snapshot or a source bundle, by contrast, is the file hash of its `manifest.json`); command, label or condition hashes are over the arrays their records name; and a source-tree hash is over the list that its record's rule defines. Check a recorded value against the kind of hash its record describes. To check a recorded file hash against a committed file:

```bash
git cat-file blob <commit>:<path> | sha256sum
```

A recorded hash whose file version the history rewrite before the first publication changed matches no published commit. The [2026-12-08 redaction record](results/public_record_redactions_20261208.json) lists each such value under `pins` with the hash of the published version (72 rows: 29 distinct recorded hashes in 27 records, among them the replication package's hash of the final-access record and the source-tree hash of the P006 U2 R6 record). Records written before 2026-10-04 name source files under the earlier package path (`src/sensorimotor_lab/...`, now `src/aistheion/...`). The history begins on 2026-10-04 with the renamed tree, so a source version that such a record pins is in the history only if its bytes were unchanged at that commit.

## Edits after the fact

Later versions of a file are ordinary commits. Apart from file versions older than the history (above), edits made to recorded files outside the visible commit history are covered by two public redaction records, so that any earlier citation of a hash can be reconciled:

- [public_record_redactions_20261004.json](results/public_record_redactions_20261004.json) (2026-10-04): an account identifier and private workspace paths replaced by neutral descriptions in ten result records, two configurations and one test, listed file by file with the sha256 before and after each edit, and one working note withdrawn from `docs/protocols/v1/` to the private workspace (listed without hashes).
- [public_record_redactions_20261208.json](results/public_record_redactions_20261208.json) (2026-12-08): the history rewrite before the repository was first published, which restored line endings to the bytes the files were written with, edited wording, in files and in commit messages, and gave private workspace paths the neutral working-directory name `work` in every file version. It lists every recorded hash whose named file version changed, with the hash of the published version (`pins`), and the published id of each earlier commit id that a record cites (`commit_map`).

Neither redaction changed a reading, a number, a decision or a registration hash.

Before the first publication, the documents and records of the P001 development line before the main stage (2026-09-11 to 2026-09-28) that no protocol claim and no public record rests on were withdrawn to the private workspace, in every file version. The [project record](project_record.md) summarizes that line and names those documents without links.

## Timing

Commit dates are author-set metadata, and the history was rewritten before the first publication, so the version history alone does not prove when a registration was written relative to its outcome. Registrations bind their sources, data and readings by content hash; the protocol and unit records state the order in which registrations and outcomes were produced.
