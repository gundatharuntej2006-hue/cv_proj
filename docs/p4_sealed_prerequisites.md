# P4 sealed-run prerequisites

**Status:** P4 proposal for team review (2026-12-11). It defines a record format and the
gate checks. It contains no real values; no exclusions record exists yet.

`p4_eval.gate unlock` issues a sealed-split token only after all of the following pass:

1. Decisions D01-D24 (see `decisions/README.md`): each exists once, matches the C16 schema,
   is locked with `locked_at`, a 40-hex `git_sha`, a reviewer, existing evidence and a
   non-empty `data_used` within its allowed set.
2. D14 holds a full 64-hex SHA-256 for every model. 16-hex values are reported as placeholders.
   When D14's JSON evidence is a P2 registry (`{"models": [...]}`), each entry's
   `weight_sha256` must equal D14, and any `weight_path` present on disk is hashed and compared.
3. D24 carries the record fields below.
4. The exclusions record for the split exists, validates against the C01 file passed in, the
   C01 file's SHA-256 equals the record's `c01_sha256` (the split SHA check), and the record's
   own SHA-256 equals the value recorded at review.

## Exclusions record (`p4_sealed_exclusions`, format 1)

One JSON file per sealed C01 split (`internal_test` or `challenge_test`). `external_test` and
`ood_eval` are refused until P4 defines their manifest rules.

| Field | Rule |
|---|---|
| `record_type` | `"p4_sealed_exclusions"` |
| `format_version` | `1` |
| `split` | the split the token is for |
| `c01_version` | `"v1"`; every C01 row must have `split_version` `v1` |
| `c01_sha256` | 64-hex SHA-256 of the C01 v1 file bytes that will be scored |
| `frozen_at` | ISO-8601 timestamp with timezone, not in the future |
| `viewer_exclusions` | list of `{"image_id", "reason"}`: images of this split that a person viewed or that were otherwise exposed before sealing |
| `duplicate_exclusions` | list of `{"image_id", "duplicate_of", "reason"}`: confirmed duplicates of an image elsewhere in C01 |
| `n_split_rows` | number of C01 rows with this split |
| `n_excluded` | number of distinct excluded images |
| `eligible_denominator` | `n_split_rows - n_excluded` |

Every excluded `image_id` must be a row of this split, each image is listed once across both
lists, and every `duplicate_of` must exist in C01. Gate errors report counts, never IDs.

### Building and validating the local record

Use the independently approved C01 v1 SHA-256 and the reviewed **image-level** exposure CSVs
selected for this evaluation. Repeat `--exposure` to combine sources. Each CSV uses either
`image_id,member` (with optional `kind`) from the release notes workflow or `image_id,who,what`
from the P2 human exposure workflow. An aggregate report cannot identify which cases to exclude.
A header-only CSV represents a reviewed source with no exposed images.

```powershell
python -m p4_eval.gate build-exclusions internal_test --c01 <C01-v1.csv> --c01-sha256 <approved-sha> --exposure <reviewed-exposure.csv> --confirmed-duplicates <confirmed-pairs.csv> --out runs/p4-sealed-exclusions/internal_test.json
python -m p4_eval.gate validate-exclusions internal_test --c01 <C01-v1.csv> --exclusions runs/p4-sealed-exclusions/internal_test.json --exclusions-sha256 <recorded-sha>
```

The optional confirmed-pair CSV has `image_id,duplicate_of` columns. Each confirmed pair
links both images, even across splits. The builder carries exposure through those groups,
counts each excluded image once, and gives direct exposure precedence when both rules apply.
Use only confirmed pairs. The C01 `dup_of` field can also reflect conservative exclusions
made without visual review, so the builder never infers confirmed pairs from that field.
Reconcile any exposure or pair IDs missing from C01 before building.

Keep case-level inputs and the output private. The output goes under gitignored `runs/` or
outside the repository, and an existing record cannot be overwritten. The record includes the
source CSV hashes. Both commands print only counts and hashes and issue no token. An eligible
count of zero records the exposure outcome and leaves no cohort to score. Approval of the
exposure reconciliation and the final record remains a separate review.

### Recording its SHA-256

After review, P4 records `sha256(<record file>)` in the review note that approves the
exclusions (for example the P4 sealed-run sign-off). The same value is passed to the gate
as `--exclusions-sha256`. The gate refuses a missing or different value and copies the
record SHA-256, the C01 SHA-256, the eligible denominator, the full commit and the
decisions digest into the token and into `artifacts/p4/gate/gate_audit.jsonl` (untracked).
Every issued token is also appended as a one-line entry to the tracked `docs/p4_gate_audit.md`,
which the P3 audit checks H2 and H4 read. There is no opt-out: if either audit write fails, the
new token is removed. The token file is created exclusively, so a second or concurrent unlock
for the same split is refused and never replaces an existing token.
The guard (`tbcore.guard.check_split_access`) accepts a token only if `gate_audit.jsonl` in the
same folder has a line with its exact token_id, split, issued_at, commit and the three recorded
hashes; a token written by hand, or a missing or unreadable audit, is refused.

## D24 record fields (locked record)

From `docs/p3_detector_preprocessing_protocol.md` ("Proposed registry and gate change").
Both C16 schema copies apply these rules to a locked D24 and `p4_eval.gate` applies them to any
D24. Owner `p3`; `data_used` within `train`, `development`. In `value`:

| Field | Rule |
|---|---|
| `evidence_split` | `"development"` |
| `view`, `margin`, `clahe` | selected arm; `margin` is `null` for `full`, a number >= 0 for `lung` |
| `approved_arms` | non-empty list of arms; keeps the full-image CLAHE-off baseline; includes the selected arm |
| `protocol_commit` | 40-hex commit of the reviewed protocol |
| `p1_release` | P1 release name |
| `input_digests` | input name -> 64-hex SHA-256 |
| `d21_settings` | `bootstrap_replicates`, `master_seed`, `analysis_id` |
| `comparison_artifacts`, `runtime_interface_evidence` | non-empty path lists, each also in `evidence` |

## Commands

```
py -3 -m p4_eval.gate check
py -3 -m p4_eval.gate prereq internal_test --c01 <C01 v1 csv> --exclusions <record.json> --exclusions-sha256 <recorded sha>
py -3 -m p4_eval.gate unlock internal_test --c01 <C01 v1 csv> --exclusions <record.json> --exclusions-sha256 <recorded sha>
```

Run with `PYTHONPATH=src` from the repository root. `prereq` changes nothing.
## Combined P2, P3, and P4 run

After the 24 decisions and the frozen exclusions have passed review, set up the approved P1
release index, P2 gate bundle and hashes, regional bundle, and locked detector checkpoint.
Use the same reviewed Git commit to issue the token and to start the run.

```text
python -m p3_ops.sealed_run --split internal_test --model-id radino_regional_g12_max_bin --regional-bundle <approved-regional-bundle> --exclusions <frozen-exclusions.json> --exclusions-sha256 <reviewed-SHA-256> --raw-root <private-TBX11K-root>
```

Point `--raw-root` to the private TBX11K root containing `annotations/json/TBX11K_val.json`.
The command claims exactly one P4 token before opening the approved C01 manifest or the
validation annotations. It builds and validates the full-image internal-test C06 in memory
within that same scope, records its hash and counts, and then starts scoring. P2 classifier
and gate predictions, P3 detections and Grad-CAM, and P4 evaluation use the same eligible image IDs.
The run fails if the processed cohort differs from the frozen count. Use the combined command in
place of the standalone P2 scorer, P3 export, and P4 challenge formatter.

Outputs and the audit with artifact SHA-256s are under the ignored
`runs/p4-sealed-combined/<split>/` folder. The internal run saves the eligible scores and
produces Tables 12.1, 12.2, and 12.3 from those scores. Table 12.3 describes the D23 triage rule
on the eligible cohort. The per-image CSV also records the quality/OOD gate result.
After the internal audit records completion, the same command supports `--split challenge_test`
with that split's reviewed exclusions and token and without `--raw-root`. It writes a local submission and ledger using
the saved predictions. Challenge labels stay withheld. Share only approved aggregate outputs or
hashes. A failure after the claim spends the token. Preserve the failure audit and any partial
outputs for review.
