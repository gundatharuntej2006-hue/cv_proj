# P4 handover: what is left, and the commands in order

**For:** Kunal (P4). The P4 code from `p4-finish` is integrated into `main`. What is left either waits for data (C01 v1, Stage 1, trained models) or is yours to decide. Run every command from the repository root in PowerShell, after `$env:PYTHONPATH = "src"`.

## 1. What changed on `p4-finish`

- **The gate checks D24 against D21.** D21 is locked, so `p4_eval.gate` now refuses a D24 whose `d21_settings` differ from D21: `bootstrap_replicates` 2000, `master_seed` 42, `analysis_id` `p3_detector_preprocessing_v1`.
- **D21 seeds for the P4 tables.** `p4_stats.ci.d21_derived_seed("<analysis id>")` gives the D21 per-analysis seed. Tables 12.1 and 12.2 and the external table take `seed=`. The default is still 42, so nothing changes until you agree the IDs (section 2).
- **`fit_triage --model-id`** already works. Until D11 picks a primary model, C08 marks none, and the refusal lists the model IDs to choose from.

## 2. P4 decisions and open actions

| Item | What to decide | Where |
|---|---|---|
| P1-07 batch 01 | Paused. Tharun is the batch-01 approver and Ritika reviews independently if it resumes. P4 has no viewing or verdict action. | [Team decisions](team_decisions_2026-12-11.md) |
| Draft 13 | P4's acceptance is recorded. C01 v1 uses the later conservative-exclusion decision. Atul needs the approved manifest and its verified hash for the rerun. | [Team decisions](team_decisions_2026-12-11.md) |
| Table analysis IDs | P4 position: use `p4_t12_1_internal_test_v1` and `p4_t12_2_internal_test_v1`, with D21-derived seeds 492437406 and 3516093397. Team adoption is pending. | [p4_open_proposals.md](p4_open_proposals.md) section 1 |
| Old gate-audit lines | Option A applied. H2 and H4 use the current-gate section; the historical entries remain verbatim. | [p4_open_proposals.md](p4_open_proposals.md) section 2 |
| Your exposure declaration | Whether you ever opened or scored `internal_test` or `challenge_test`. It stays `unsure` until you confirm | [p4_coordination_2026-12-03.md](p4_coordination_2026-12-03.md) |
| "D03 thresholds" wording | Corrected in the team record. D03 is P1's lung-mask sanity range. D22 uses development scores and D23 uses calibration scores. | [team_decisions_2026-12-11.md](team_decisions_2026-12-11.md) |
| Calibration C08 export | D23 needs calibration-split scores. P2 exports them only with `--allow-calibration`, which is still a team decision | `scripts/p2_44_export_c08_v2.py` |
| **Sealed-run outputs** | `p2_14_score_sealed.py score --exclusions <record.json>` applies both exclusion lists and checks embedding coverage and the final prediction count against the gate denominator. The same pass writes summary metrics and a gitignored eligible-score CSV in `runs/p4-sealed-scores/` for Tables 12.1 and 12.2. Its SHA-256 is in the summary. Publish aggregate metrics and intervals. Track 872 as the reported split size pending verification; the final denominator comes from the frozen exclusions record. | `scripts/p2_14_score_sealed.py`, `src/p4_eval/tables.py` |
| Challenge cohort | Confirm the cohort before the one submission. C01 v1 holds no official test images, so the `challenge_test` exclusions record needs its own source | HUMAN_TODO item 8 |

## 3. After C01 v1 and the P2 model: D22, then D23

P2 gives you a C08 file (`scripts/p2_44_export_c08_v2.py`) with development rows, and calibration rows once the team allows it. It must hold no sealed rows; `fit_triage` refuses them. Labels come from C01 by `image_id`.

```
py -3 -m p4_stats.fit_triage temperature --c08 <C08 file> --c01 <C01 v1 csv> --model-id <model id>
py -3 -m p4_stats.fit_triage thresholds --c08 <C08 file> --c01 <C01 v1 csv> --model-id <model id> `
    --temperature-fit artifacts\p4\calibration\dev_temperature_fit.json
```

- Leave out `--model-id` once D11 marks a primary model.
- The default output folders, `artifacts\p4\calibration` and `artifacts\p4\triage`, are the paths D22 and D23 cite as evidence. Both commands refuse to overwrite.
- Each writes a `d22_proposal_DRAFT.json` / `d23_proposal_DRAFT.json`. They are never locked. Copy the values into `decisions/p4_temperature.json` and `decisions/p4_triage_thresholds.json` by hand, after review. Then set `reviewed_by`, `locked`, `locked_at` and the 40-hex `git_sha` of the commit that holds the evidence.
- Checked on synthetic files: without `--model-id` it refuses and lists the models; with it, both steps write their evidence and drafts.
- Review Atul's C01 v1 D13 draft against the agreed margin and flooring rule once the rerun is available. Record D13, D22 and D23 sign-offs after reviewing each decision's evidence.

## 4. After Stage 1: D24, then D16 and D17

P3 runs these locally, and you review them. Stage 1 is `no_crop_arms`: the baseline, full with CLAHE on, and the baseline replicate.

```
py -3 -m p3_det.compare_preprocessing --baseline <baseline run> --resamples 2000 --seed 42 `
    --create-resampling-csv <draws.csv>
py -3 -m p3_det.compare_preprocessing --baseline <baseline run> --candidate <full CLAHE-on run> `
    --available-arms-only --baseline-replicate <replicate run> --resamples 2000 --seed 42 `
    --resampling-csv <draws.csv> --out <compare.json>
```

- `--seed 42` is D21's master seed; the tool derives the analysis seed itself. Exit status 2 means the study is invalid. Fix the cause and rerun the whole study.
- **D24 review:** wait for Ritika's B1 and Tharun's C1 evidence and the comparison record. Check the A1, B1 and C1 input digests and runtime provenance. Keep CLAHE only if the paired AP50 gain is at least 0.01 and the lower bound of its 95% interval is above zero. The record must have the fields in [p4_sealed_prerequisites.md](p4_sealed_prerequisites.md). Its `d21_settings` must be `2000` / `42` / `p3_detector_preprocessing_v1`; the gate refuses anything else. The replicate is descriptive only.
- **D16, then D17** (P3 tools, after D24 is locked): `py -3 -m p3_det.select_size compare --run512 <dir> --run640 <dir> --lock`, then `py -3 -m p3_det.lock_checkpoint result --run <dir> --lock`. Review the evidence before `reviewed_by: p4` goes into either record. See [p3_d16_d17_proposed_revision.md](p3_d16_d17_proposed_revision.md).

## 5. The sealed run (once, after every decision is locked)

1. `py -3 -m p4_eval.gate check`. Today it fails on D01–D20 and D22–D24; D21 passes. It must say `[GATE PASS]`. The `RuntimeWarning` about `sys.modules` can be ignored.
2. Write the exclusions record for the split, as in [p4_sealed_prerequisites.md](p4_sealed_prerequisites.md). Record its SHA-256 in your sign-off note: `(Get-FileHash <record.json> -Algorithm SHA256).Hash.ToLower()`.
3. `py -3 -m p4_eval.gate prereq internal_test --c01 <C01 v1 csv> --exclusions <record.json> --exclusions-sha256 <sha>`. This changes nothing.
4. Only when step 3 passes and section 2's sealed-run item is settled: the same command with `unlock` instead of `prereq`. **It works once per split, ever.** Never try it to practise: use a throwaway copy of the repo, or the tests in `tests/p4_eval/`.
5. P2 seals the model (`p2_14_score_sealed.py seal`). You check the seal, then issue the signed token: `py -3 scripts\p2_14_score_sealed.py issue --seal-id <id> --key-file <key outside the repo>`. P2 then scores once.
6. Tables: verify the local CSV against `per_image_scores_sha256` in the summary. Load it with `pandas.read_csv(..., dtype={"image_id": str})` and check that its row count matches the gate denominator. Pass it to `generate_table_12_1_classification(..., seed=d21_derived_seed("<agreed id>"))` and `generate_table_12_2_calibration(..., temperature=<sealed temperature>, seed=d21_derived_seed("<agreed id>"))`, using the sealed model ID.

The challenge submission follows the same gate, with `challenge_test`. It is allowed exactly once (`p4_eval.challenge`).

## 6. Never share

- Anything from `internal_test`, `challenge_test` or calibration images, the Vietnam report set or the TBX11K test set.
- The exclusions records. They hold image IDs; share only their SHA-256 and counts.
- The signing key for `p2_14_score_sealed.py issue`, and the gate tokens in `artifacts\p4\gate`.
- The P1-07 ledgers, pair lists, mappings and verdict sheets. Your verdicts go only through the agreed review steps.
- Image IDs, pair IDs or patient identifiers in any message. Post counts and SHA-256s only.
