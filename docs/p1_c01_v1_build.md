# C01 v1: how P1-07 review outcomes are applied

**Owner:** P1 · **Date:** 2026-12-05, build record added 2026-12-14 · **Status:** C01 v1 built on
2026-12-11 by conservative exclusion (see "Build record" below). Sections 1–5 describe the tool as written on
2026-12-05; section 4's "not done" list is out of date.

## Build record (2026-12-11)

- Built with `scripts/p1_after_review.ps1 -NoCrop -AllowPendingTrainOnly` at `e885465`, from the conservative
  ledgers of the 2026-12-11 team decision (`scripts/p1_conservative_ledgers.py`): 77 pairs touching
  development, calibration or internal_test set to `DUPLICATE` **without visual review**; 83 train-only pairs
  left `PENDING` for v1.1.
- C01 v1 SHA-256 `05b67b4d0464860603fd9eb6d19cb766bc859139c146eb4a49229353ac9c8d7c`: train 5940,
  development 642, calibration 869, internal_test 872, excluded_duplicate 77; 0 moved; all checks pass;
  `frozen_rows_sha256` `611123a7fc02c24a6f0f9963fe3d3993439452f6a704619f92b9e16a63d0fbfc`.
- Build report (no image IDs): `artifacts/p1/c01_v1_report.json`. Release check: `artifacts/p1/tbx11k-r1_verify.json`.
  The C01 CSV, the change list and the ledgers hold image IDs and stay on the P1 machine.
- Recorded in D01 (`decisions/p1_splits.json`) and D02 (`decisions/p1_dedup_resolution.json`).

This is the C01 v1 documentation required by P1-07 rev 4, R-6 clause 6: the handling rule is written down
before C01 v1 is frozen. The tool is `p1_data.c01_v1`; its tests are in `tests/test_p1_c01_v1.py`.

## 0. Recording a batch after reveal (`p1_data.p107_record`)

After reveal (NID clause 6), the coordinator records each batch:
1. Collect the reviewer's and the approver's verdicts and reason codes, plus any adjudication, by neutral
   label, into `verdicts.csv`. The columns are listed in the module docstring.
2. Run `python -m p1_data.p107_record`. It checks:
   - the revealed mapping's SHA-256 equals the posted commitment (NID clause 4);
   - R-6 is followed: verdict values, the fixed reason codes, `OTHER` with text, adjudication exactly
     when it is required;
   - the batch is complete;
   - every pair is still `PENDING` in the ledger.
3. It writes new ledger copies and a records file with both the neutral and the candidate IDs. The input
   ledger is never modified, and recorded verdicts are never overwritten.

The recorded ledgers are the input to the C01 v1 build below.

## 1. What changes from v0

C01 v1 keeps the v0 assignment (same seed and stratification; C01 v1 proposal P1, accepted by all four on
2026-12-05). Only the P1-07 outcomes change rows, and only the columns `split`, `dup_of` and `split_version`.

| Final verdict (after adjudication) | Effect | Rule | Status |
|---|---|---|---|
| `NOT_DUPLICATE` | none | R-6 clause 1 | agreed |
| `INCONCLUSIVE` (unresolved) | pairs that share an image form one connected group; a group spanning several splits moves to the earliest of them (train, development, calibration, internal_test). Never `excluded_duplicate`. Reason: "unresolved P1-07 group, kept together" | R-6 clauses 4–5 | agreed |
| `DUPLICATE` | the image in the later split becomes `excluded_duplicate`, with `dup_of` = the kept image; within one split, the ledger's `image_id_b` is excluded | proposal 13, open point 1 | agreed (P1, P2, P3, P4; 2026-12-05) |

**Coverage (P4 review of PR #7):** the build needs the agreed candidate inventory, `--inventory`: the
committed `artifacts/p1/p107_review_ledger_v0.csv` (72 pairs) and `p107_within_split_ledger_v0.csv`
(88 pairs). The ledgers must contain every inventory candidate, with the same image pair, and no other
candidate. A missing row, including a header-only ledger, stops the build; it is never read as "no
change". Deferred train-only pairs must be present as `PENDING`.

**Pending pairs** stop the build. With `--allow-pending-train-only`, pending pairs whose two images are both
in `train` are allowed and counted in the report (proposal 13, T2: they follow in C01 v1.1).

**Not covered by any agreed rule, so the tool stops and asks for a team decision:**
- a duplicate chain (an image in more than one `DUPLICATE` pair);
- an image in a `DUPLICATE` pair that is also in an unresolved or pending pair.

The 160 current pairs share no image, so neither case can arise from them.

## 1a. Follow-up releases (v1.1)

Build v1.1 the same way, from v0 and all ledgers, with `--split-version v1.1 --previous <v1 csv>`
(proposal 13, T2, with P3's condition). The build fails unless:
- only `train` rows of v1 change, and only to `excluded_duplicate`;
- every v1 exclusion is unchanged, with the same `dup_of`;
- the development, calibration and internal_test rows are byte-for-byte the same, apart from `split_version`.

Every report gives `frozen_rows_sha256`, a hash of those rows without `split_version`. Equal values across
releases prove that the evaluation splits did not change. Model records should cite the C01
`split_version` and SHA-256 they trained on (P3's T2 condition).

## 2. Outputs

- `tbx11k_splits_v1.csv`: C01 v1, same columns and row order as v0.
- A change list (`image_id`, `candidate_ids`, `from_split`, `to_split`, `dup_of`, `reason`) for the release
  notes. Every row that differs from v0 is in it, and nothing else.
- A JSON report with:
  - the SHA-256s of the v0 manifest and of every ledger;
  - the rules applied, with their status;
  - the verdict counts, the validation checks, the output SHA-256s and the environment.

The build is validation-first. Nothing is written unless every check passes; a failure writes only
`<report>.FAILED.json`. An existing output with different content is replaced only with `--force`, and
both outputs are checked for conflicts before either is written.

## 3. Validation (`validate_v1`)

- Same images, in the same order, as v0.
- Columns other than `split`, `dup_of` and `split_version` are unchanged.
- v1 differs from v0 on exactly the listed images, and each change matches an allowed rule:
  - a move goes to an earlier split;
  - an exclusion points at an image that is kept.
- `dup_of` is set exactly on the `excluded_duplicate` rows.
- No image sits outside its official split's allowed splits, except the listed R-6 moves. (A move can put
  an official-val image in `train`, which the v0 validator would reject.)
- The output also passes `tbcore.validators.validate_c01_splits`.

## 4. Not done here

- No real C01 v0 file or ledger has been read; the tool has not been run on project data.
- The neutral-ID mapping is never an input. Verdicts are entered in the ledger by candidate ID only after
  reveal (NID clause 6).
- Exposure records (C01 v1 proposal P2 and P5) are kept separately.

## 5. Release day: index, notice, checks and notes (`p1_data.release`)

Items 1.3 and 1.4. The index format is the TA-34/35 draft v3. It is **not approved**, so every index is
written as `status: provisional` with an empty `approved_by`. Tested on synthetic data and the committed
mocks only (`tests/test_p1_release.py`).

1. Build C01 v1 (section 2) once every pre-v1 pair is recorded.
2. Write a spec listing the release's files (format in the module docstring). It names C01 v1 with its
   build report, C04 (`pixel_digest: "compute"` decodes every PNG once), and the full-image C06 for train
   and development. C05 and cropped C06 are added only if a crop arm is approved. Then run:

   ```
   python -m p1_data.release build --spec release_spec.json --data-root <data root>
   ```

   This writes `data/releases/<id>.json` and `<id>.NOTICE.md`. The NOTICE carries the TBX11K
   attribution, both licence statements, the interim CC BY-NC-SA rule, the TA-17 limit and the changes
   made; it contains no image IDs. The index is verified before anything is written. A release is
   immutable: the same `release_id` over different files is refused. Pass `--set-current` only once the
   team agrees to move `CURRENT`.
3. Check the release (item 1.4, "verify the release index"):

   ```
   python -m p1_data.release verify --index <data root>/data/releases/<id>.json --data-root <data root> --deep \
       --report artifacts/p1/<id>_verify.json
   ```

   `--index` is read from the current folder; `--data-root` only locates the files the index names.
   It re-hashes every file and checks rows and boxes, `built_from` links, C04 pixel-digest links, that
   the C01 build report is present, passed, and names the file's SHA-256 and frozen-rows hash (a
   release without the report fails; only the committed `mock-` index is exempt), the notice, and that
   no image ID appears in the index or notice.
4. Every recipient runs the same command after an R-7 handoff, adding `--expect C01=<sha256 received>`
   and `--handoff`:

   ```
   python -m p1_data.release verify --index <data root>/data/releases/<id>.json --data-root <data root> \
       --expect C01=<sha256 received> --handoff --deep
   ```

   `--handoff` is the TA-17 item 2.13 scope check (P4, 2026-12-05: core TBX11K train and development
   inputs only). From metadata alone it checks that every C04, C05 and C06 row is a core TBX11K image
   (official train or val) whose C01 split is train or development, that C04 rows say so themselves,
   and that each C06 file is a train or development file. It runs before anything else; if it fails, no
   PNG is read and `--deep` is reported as skipped. Failures give counts by split, never image IDs.
   A release meant for a recipient therefore lists a train+development C04 manifest, not the full store.
5. Fill sections 1–2 of the release notes from the build:

   ```
   python -m p1_data.release notes --index data/releases/<id>.json \
       --c01-report <c01 v1 report> --v0 data/splits/tbx11k_splits_v0.csv --out notes_generated.md
   ```

   The exposure sections are written by hand from the members' declarations.

Hashes are file-byte SHA-256. When the shared hashing rule (TA-36) is agreed, this module should use it.

## 6. Release build in one command (`p1_data.release_v1`)

Once C01 v1 is built and its SHA-256 is published, one command produces every file the detector and
classifier read and verifies the release. Tested end to end on a generated TBX11K-like tree with a stub
segmenter only (`tests/test_p1_release_v1.py`); it has not been run on project data.

```
python -m p1_data.release_v1 --raw-root <TBX11K dir> --data-root . --release-id <id> \
    --c01-sha256 <C01 v1 SHA-256> --c01-report artifacts/p1/c01_v1_report.json \
    --c01-changes artifacts/p1/c01_v1_changes.csv --v0 data/splits/tbx11k_splits_v0.csv \
    --previous-manifest data/processed/v0/manifest.parquet
```

Optional parts:

- `--clahe`: the CLAHE-on store (clip 2.0, 8 x 8, `ingest.apply_clahe`) under `data/processed/v1-clahe/`,
  same schema, its own manifest and pixel digest, index key `c04.clahe`. Only if a CLAHE arm is approved
  (D08 is not locked).
- `--masks data/processed/v0/lung_masks.parquet --masks-report artifacts/p1/c05_masks_v0_validation.json
  --mask-c04 data/processed/v0/manifest.parquet --sanity <thresholds.json>`: C05
  (`data/processed/v1/lung_roi.parquet`, `seg_failure.csv`) and the cropped C06 at `--margin` (0.10),
  with `outside_crop_v1.csv` and `outside_crop_v1_counts.csv`. The masks come from `make_masks` (PSPNet,
  after the P1-08b approvals); masks made on the v0 store are reused only for images whose v1 pixels are
  identical. The thresholds JSON holds D03 (`area_min`, `area_max`, `min_components`, `min_box_frac`,
  `max_edges`); there are no defaults.
- `--exposure <csv>`: members' declarations (`member,image_id[,kind]`, kept outside the repository)
  rendered as counts per member and C01 split in the notes.

Steps: C04 v1 (`make_store --version v1 --c01-sha256 ...`, refresh check against v0), optional CLAHE
store, optional C05 (`p1_data.lung_roi`), C06 for train and development (`p1_data.make_boxes`, sealed
splits refused), `release build` (spec written to `artifacts/p1/<id>_spec.json`; the index carries the
detector's `files` map: `c01`, `c04`, `c05`, `c06.<split>.full`, `c06.<split>.m0.10`, `c04.clahe`),
`release notes` (`artifacts/p1/<id>_notes_generated.md`, with the change list and exposure tables, counts
only) and `release verify --deep --expect C01=<sha>` (`artifacts/p1/<id>_verify.json`). The run stops at
the first failing step; a rerun over unchanged inputs changes nothing.

Each builder also runs on its own (`python -m p1_data.make_store`, `p1_data.lung_roi`,
`p1_data.make_boxes`, `p1_data.release`); see their module docstrings.

Masks for the v1 store: `python -m p1_data.make_masks --version v1 --c01 data/splits/tbx11k_splits_v1.csv
--c04-pixel-digest <C04 v1 digest>` writes `data/processed/v1/lung_masks.parquet` and
`artifacts/p1/c05_masks_v1_validation.json` (the default is still v0). Then pass those as `--masks` and
`--masks-report` without `--mask-c04`.

## 7. Handoff extract for the Kaggle parts (`p1_data.handoff`)

The folder each part uploads to Kaggle as its private dataset. Tested on the synthetic tree only
(`tests/test_p1_handoff.py`, and end to end through the P3 notebook in
`tests/p3_det/test_kaggle_notebook_flow.py`).

```
python -m p1_data.handoff --index data/releases/<id>.json --data-root . --out <new folder>
```

From the verified release it writes a new data root with only the C01 train and development rows:
C01 (rows byte-identical to the release's, plus `artifacts/p1/<id>-handoff_c01_extract_report.json`
naming the source C01 SHA-256), C04 with its own pixel digest computed on the extract, the CLAHE store
when the release has one (its own manifest, and the C04 columns `path_img512_clahe` and
`sha256_img512_clahe` that the P2 and P3 readers use), C05 and the train/development C06 files filtered
to those images, the P1 index and NOTICE, the detector index and `extract_sha256.json` (hash of every
other file). Calibration is left out unless `--include-calibration` is given (then there is no detector
index and `verify --handoff` refuses the folder); sealed splits are never written. The extract is verified
with `release verify --deep --handoff` before it is moved into place.

It prints three values to post with the stage:
- the detector index SHA-256: the notebook's `P1_RELEASE_INDEX_SHA256`;
- the P1 index SHA-256;
- the `extract_sha256.json` SHA-256: every part checks that its upload gives the same value.
  `python -m p1_data.handoff verify <folder>` re-hashes a built, downloaded or attached extract
  file by file against `extract_sha256.json` and prints counts and that SHA-256 only (exit 1 on
  any missing, changed or unlisted file, or any symlink or junction).

Each recipient also runs (`--index` is a path from the current folder, not from `--data-root`):

```
python -m p1_data.release verify --index <extract>/data/releases/<id>-handoff.json --data-root <extract> --handoff --deep
```

The extract's C01 SHA-256 differs from the published C01 v1
SHA-256 (it has fewer rows); the extract report records both.

**Index format (open, TA-34/35).** The P3 reader accepts only `format: "tbx11k_release_v1"` with a
`files` map. Until TA-34/35 picks the canonical format, the extract carries both: the P1 draft v3 index
and `data/releases/tbx11k.json` in the P3 format, derived from it (the detector keys of `files` and
the C04 pixel digest). The P1 index names the detector index with its SHA-256, and `verify` refuses a
detector index that differs from what the P1 index derives.
