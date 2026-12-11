# C01 v1: how P1-07 review outcomes are applied

**Owner:** P1 · **Date:** 2026-12-05 · **Status:** tool implemented and tested on synthetic data only.
C01 v1 has **not** been built: the P1-07 review has not started, and every ledger row is `PENDING`.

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
   python -m p1_data.release verify --index data/releases/<id>.json --data-root <data root> --deep \
       --report artifacts/p1/<id>_verify.json
   ```

   It re-hashes every file and checks rows and boxes, `built_from` links, C04 pixel-digest links, that
   the C01 build report is present, passed, and names the file's SHA-256 and frozen-rows hash (a
   release without the report fails; only the committed `mock-` index is exempt), the notice, and that
   no image ID appears in the index or notice.
4. Every recipient runs the same command after an R-7 handoff, adding `--expect C01=<sha256 received>`
   and `--handoff`:

   ```
   python -m p1_data.release verify --index data/releases/<id>.json --data-root <data root> \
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
