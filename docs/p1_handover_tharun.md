# P1 handover: what is left, and the one command after the review

**For:** Tharun (P1). Everything P1 still has to build is one PowerShell command, run **on your own laptop**, where the review ledgers already are. It can run only after the P1-07 review has been recorded.

## 1. The P1-07 review (TA-05 rev 4)

| Role | Who | Does what |
|---|---|---|
| Reviewer | Ritika | Looks at each blinded packet alone and writes a verdict (`DUPLICATE`, `NOT_DUPLICATE` or `INCONCLUSIVE`) and reason codes per **neutral label**. Records the packet-file hashes at the start |
| Approver | Kunal | The same, independently |
| Key holder | Atul | Keeps the neutral-ID mapping; no copy leaves his custody. Posts the mapping's SHA-256 (the *commitment*) **before** the batch starts, and reveals the mapping only after every verdict is written |
| Adjudicator | as agreed | Only when the two disagree or one says `INCONCLUSIVE`. Recorded **before** the reveal |
| Coordinator | Tharun | **Reviews no pair**, having seen all 160. After the reveal, types the verdicts into `verdicts_<batch>.csv` and runs the recording |

The review runs **batch by batch**:
- TA-17a v4 covers batch 01 only: 6 of the 72 cross-split pairs, viewed in person.
- Every later batch needs its own agreed terms before it starts.
- Which pairs C01 v1 needs, and which can wait for v1.1, is draft 13. It still needs Kunal's vote.

The full procedure is in [p1_c01_v1_build.md section 0](p1_c01_v1_build.md#0-recording-a-batch-after-reveal-p1_datap107_record).

## 2. What stays where

- **The two ledgers** stay on your laptop under `artifacts/p1/`: `p107_review_ledger_v0.csv` (72 pairs) and `p107_within_split_ledger_v0.csv` (88 pairs). They hold both image IDs of every pair, so they are the private pair lists. Never copy them anywhere.
- **The verdict sheets** and the recorded `p107_*` files stay on your laptop too.
- **The mapping** stays with the key holder. Give the script its path only; never copy it.

## 3. Before the first run (once)

1. `git checkout main` and `git pull origin main`. This brings `scripts/p1_after_review.ps1` and `scripts/p1_readiness.py`.
2. Unzip the Kaggle training zip anywhere. Its `build_parts.py` makes the upload zip (`-BuildParts`).
3. Make a clean run folder. The build must not reuse an old `data\processed\v1`. Copy C01 v0 into it:
   ```
   New-Item -ItemType Directory -Force <run>\data\splits
   Copy-Item <repo>\data\splits\tbx11k_splits_v0.csv <run>\data\splits\
   ```
4. Check the machine: `py -3 scripts\p1_readiness.py --project-root <run>`. It shows only counts and hashes.
   - Every required line must say `PASS`, except "Recorded verdicts", which passes once the review is recorded.
   - The lung-mask lines (torchxrayvision 1.5.7, PSPNet weights, the D03 sanity values) matter only for the crop arms. Skip them while the PSPNet licence is open (TorchXRayVision #205).

## 4. After each batch: record it

Record each batch on its own, as soon as it is revealed:

```
py -3 -m p1_data.p107_record --batch B01 --mapping <revealed B01 mapping> --commitment <posted SHA-256> `
    --verdicts <verdicts_B01.csv> --ledger artifacts\p1\p107_review_ledger_v0.csv `
    --ledger artifacts\p1\p107_within_split_ledger_v0.csv --out-dir <out>\recorded --reviewer P3 --approver P4
```

The recording writes updated copies named `<ledger>.<batch>.csv` into `<out>\recorded`, for example `p107_review_ledger_v0.B01.csv`. The originals are never changed. For the next batch, pass those copies as `--ledger`, so earlier verdicts carry forward. The recording checks:
- that the revealed mapping matches the posted SHA-256;
- that every verdict follows R-6.

It never overwrites a recorded verdict.

## 5. When all batches for v1 are recorded: the one command

From PowerShell, in the repository folder:

```
Set-ExecutionPolicy -Scope Process Bypass
.\scripts\p1_after_review.ps1 -ProjectRoot <run> -RawRoot <TBX11K folder with imgs\ and annotations\> `
    -OutDir <out> -BuildParts <unzipped training zip>\build_parts.py `
    -Inventory artifacts\p1\p107_review_ledger_v0.csv, artifacts\p1\p107_within_split_ledger_v0.csv `
    -Batch B01 -Mapping <revealed B01 mapping> -Commitment <posted SHA-256> `
    -Verdicts <verdicts_B01.csv> -Reviewer P3 -Approver P4 -AllowPendingTrainOnly -NoCrop
```

- For several batches, give comma-separated lists of the same length: `-Batch B01, B02 -Mapping <m1>, <m2> ...`.
- `-Reviewer P3 -Approver P4` is Ritika and Kunal under TA-05.
- `-AllowPendingTrainOnly` lets the deferred train-only pairs stay `PENDING` (they follow in v1.1, as draft 13 says).
- **`-NoCrop` stays on while the PSPNet licence is open.** It skips the lung masks and C05; the Stage 1 plan is `no_crop_arms`. If the licence clears, drop `-NoCrop`, add `-Sanity <D03 thresholds JSON>`, and tell Ritika so the plan switches to `all_arms`.

The script runs the steps in the documented order:
1. recording;
2. C01 v1 and its check;
3. C04 v1 and CLAHE;
4. C06 (plus the masks and C05 when crop is on);
5. the release;
6. the handoff extract;
7. the two verifications;
8. the upload zip.

It stops at the first failure and names the step. Fix the cause and run **the same command** again; finished steps are kept.

Without masks, the run takes well under an hour. With masks, it is about 3 to 6 hours, because PSPNet runs on the CPU.

**Real data:** the run reads the real TBX11K images on your laptop and writes only into `<run>` and `<out>`. Start it only when the team agrees the batches for v1 are complete.

## 6. What to post when it finishes

The script ends with `ALL STEPS PASSED` and writes `<out>\p1_results.txt`.

- **To the three Kaggle accounts (Part A, B, C):** the one zip, `p3_c01v1_extract.zip`. Share it privately, as the R-7 amendment says. Each part uploads the same file; nobody rebuilds it.
- **To Ritika (P3):** the SHA-256 values from the results file: the detector index (`P1_RELEASE_INDEX_SHA256`), the P1 index, `extract_sha256.json`, the upload zip and the C01 v1 file.

## 7. Never share

- `internal_test`, `challenge_test` and calibration rows or images.
- The ledgers, the near-duplicate and within-split pair CSVs, the recorded `p107_*` files and the verdict sheets.
- Any batch's neutral-ID mapping.
- The full release in `<run>`: its C01, C04 and C06 cover every split. Share only the extract zip.
- Anything with image IDs, pair IDs or patient identifiers. Post counts and SHA-256s only.
