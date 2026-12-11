# P1 handover: what is left, and the one command after the review

**For:** Tharun (P1). Everything P1 still has to build is now one PowerShell command. It can run only
after the P1-07 duplicate review, which has not happened yet.

## 1. What is left: the P1-07 review

A blind review with two people per pair. The full procedure is in
[p1_c01_v1_build.md section 0](p1_c01_v1_build.md#0-recording-a-batch-after-reveal-p1_datap107_record).

| Who | Does what |
|---|---|
| Key holder (Atul) | Keeps the neutral-ID mapping. No copy leaves his custody. Posts the mapping's SHA-256 (the *commitment*) **before** the review starts |
| Reviewer and approver (the two people the team appointed; Ritika is appointed for Batch-01) | Each looks at the blinded packet alone and writes a verdict (`DUPLICATE`, `NOT_DUPLICATE` or `INCONCLUSIVE`) and reason codes per **neutral label**, on paper or on their own laptop. Each records the packet-file hashes at the start |
| Adjudicator | Needed only when the two disagree or one says `INCONCLUSIVE`. Recorded **before** reveal |
| You (P1, coordinator) | After reveal, type the verdicts into `verdicts_<batch>.csv` (columns in the `p1_data.p107_record` docstring), then run the command below |

Nobody sees the mapping until every verdict and adjudication is written down.

## 2. Before you start (once)

1. Install the pinned segmenter library: `py -3 -m pip install torchxrayvision==1.5.7` (this laptop has 1.5.5,
   which `make_masks` refuses).
2. Make a clean project root. The build cannot run inside `D:\tb-triage`, because `data\processed\v1` there is
   an older build and `make_store` refuses to replace it:
   ```
   New-Item -ItemType Directory -Force D:\tb-p1-run\data\splits
   Copy-Item D:\tb-triage\data\splits\tbx11k_splits_v0.csv D:\tb-p1-run\data\splits\
   ```
3. Check the machine: `py -3 scripts\p1_readiness.py --project-root D:\tb-p1-run`. Every line marked
   `yes` must say `PASS`, apart from "Recorded verdicts". That one passes only once the review is done.

## 3. Where the review files go

Put these in `D:\tb-p1-review\`:

- `p107_review_ledger_v0.csv` (72 pairs) and `p107_within_split_ledger_v0.csv` (88 pairs): the committed v0
  ledgers, all rows `PENDING`. They are not in this checkout, so take them from where P1 committed them.
- `verdicts_B01.csv` (one per batch): the verdicts, by neutral label.
- `c05_sanity_thresholds.json`: the D03 lung-mask sanity values, with exactly `area_min`, `area_max`,
  `min_components`, `min_box_frac` and `max_edges`. `decisions/p1_seg_sanity_ranges.json` has no
  `min_box_frac` or `max_edges` yet, so the team must agree those two values first.

The revealed mapping stays with the key holder. Give the script its path only; never copy it.

## 4. The one command

From a PowerShell window in the repository folder:

```
Set-ExecutionPolicy -Scope Process Bypass
.\scripts\p1_after_review.ps1 -ProjectRoot D:\tb-p1-run -RawRoot D:\tb-triage\data\raw\tbx11k\TBX11K `
    -OutDir D:\tb-p1-out `
    -Inventory D:\tb-p1-review\p107_review_ledger_v0.csv, D:\tb-p1-review\p107_within_split_ledger_v0.csv `
    -Batch B01 -Mapping <revealed B01 mapping> -Commitment <posted SHA-256> `
    -Verdicts D:\tb-p1-review\verdicts_B01.csv -Reviewer P3 -Approver P4 `
    -Sanity D:\tb-p1-review\c05_sanity_thresholds.json -AllowPendingTrainOnly
```

- If there are several batches, give comma-separated lists of the same length:
  `-Batch B01, B02 -Mapping <m1>, <m2> -Commitment <s1>, <s2> -Verdicts <v1>, <v2> -Reviewer P3, P3 -Approver P4, P4`.
- `-Reviewer` and `-Approver` are the roles that actually reviewed each batch (P3 and P4 is only an example).
- `-AllowPendingTrainOnly` lets the deferred train-only pairs stay `PENDING` (they follow in C01 v1.1).
- If C05 cannot be built, add `-NoCrop` and leave out `-Sanity`. The team then switches to `no_crop_arms`.

The script runs every step in the documented order: recording, C01 v1 and its check, C04 v1, CLAHE, masks,
C05, C06, release, handoff extract, the two verifications, and the upload zip. It stops at the first failure
and says which step failed. Fix the cause and run **the same command** again: finished steps are kept as
they are.

## 5. How long it takes

Expect about 3 to 6 hours. Most of that is the lung masks: PSPNet runs on the CPU, at roughly 1 to 2 s per
image for 8,400 images. Everything else takes well under an hour. If the masks step is interrupted, the
rerun picks up where it stopped (`--resume`).

## 6. What to post when it finishes

The script ends with `ALL STEPS PASSED` and writes `D:\tb-p1-out\p1_results.txt`.

- **To the three Kaggle accounts (Part A, B, C):** the one zip, `p3_c01v1_extract.zip` (its path is in the
  results file). Share it privately, as the R-7 amendment says. Each part uploads the same file as its private
  dataset. Nobody rebuilds it.
- **To the P3 owner (Ritika):** the SHA-256 values from the results file:
  - the detector index (`P1_RELEASE_INDEX_SHA256`);
  - the P1 index;
  - `extract_sha256.json` (the folder SHA);
  - the upload zip;
  - the C01 v1 file.

## 7. Never share

- `internal_test` or `challenge_test` rows or images, and calibration rows;
- the near-duplicate or within-split pair CSVs, the ledgers, the recorded `p107_*` files, and the verdict sheets;
- the neutral-ID mapping of any batch;
- the full release (`D:\tb-p1-run`): its C01, C04 and C06 hold every split. Share only the extract zip;
- anything with image IDs, pair IDs or patient identifiers. When you post, give counts and SHA-256s only.
