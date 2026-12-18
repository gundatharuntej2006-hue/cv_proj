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
| Your exposure declaration | Kunal declared `unsure` for both `internal_test` and `challenge_test`. Carry this uncertainty into the exposure reconciliation. | [P4 personal exposure declaration](p4_coordination_2026-12-03.md#p4-personal-exposure-declaration-2026-12-11) |
| "D03 thresholds" wording | Corrected in the team record. D03 is P1's lung-mask sanity range. D22 uses development scores and D23 uses calibration scores. | [team_decisions_2026-12-11.md](team_decisions_2026-12-11.md) |
| Calibration C08 export | D23 needs calibration-split scores. P2 exports them only with `--allow-calibration`, which is still a team decision | `scripts/p2_44_export_c08_v2.py` |
| **Sealed-run outputs** | The combined runner applies both exclusion lists, checks prediction coverage against the frozen denominator, and saves the local eligible-score CSV and aggregate tables with SHA-256s. Track 872 as the reported split size pending verification. | [Combined run](p4_sealed_prerequisites.md#combined-p2-p3-and-p4-run) |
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

## 5. Sealed-run readiness and execution

The read-only gate check on the P4 branch still requires D19 and D20. D23 is locked from the reviewed calibration evidence.

| Owner | Outstanding before internal-test scoring |
|---|---|
| P4 | Review the C01 v1 exposure reconciliation, including the recorded `unsure` declarations, and freeze the exclusions with the reviewed private manifest, exact counts, and full hashes. Use the verified denominator in place of the reported split size. |
| P4 with P1 and P2 | Review the final model configuration against D14, D22, D23 and the approved C01 digest. [D23](../decisions/p4_triage_thresholds.json) locks 0.1929 and 0.7996 from 869 calibration images (97 TB). The C08 metadata links the fit to the locked D14 head and the fit cites the locked D22 evidence at `T = 0.8231`. |
| P3 and integration | Review the D19 development validation evidence and record the D19 lock. Integrate the D20 lock and its revised decision procedure together. |
| Team | Confirm the D21 analysis IDs before publishing the tables. |

P4 approved the D19 amendment for development validation and the full-frame V2 orchestrator changes at `67ec435`. Use that commit as the exclusive history boundary for D19. The first D19 decision commit after it records the amended criterion with an empty result and an unlocked status. The approved limits are 0.02 absolute logit error per case, mean absolute Spearman below 0.5 for head randomisation, and at most 5.5 GB peak reserved memory on the RTX 4050. Report seed-region mismatches and track constant trained maps for review. [D19 amendment and orchestrator](https://github.com/gundatharuntej2006-hue/cv_proj/commit/67ec4351688e38a98ed5fc49742ba406704b6e07)

P4 approved the D20 licence evidence at `67ec435` after verifying all three code licence hashes and the bundled COCO checkpoint. D20 is locked on `ritika` at `a5e041c`. Its record preserves the approved private R-7 scope and D05's conservative TBX11K treatment. The revised procedure makes separate acknowledgement optional and retains team review, evidence and provenance. Integrate the procedure commit with the lock so the schemas and regional loader use the same rule. [Revised procedure](https://github.com/gundatharuntej2006-hue/cv_proj/commit/1a346e0) · [D20 lock](https://github.com/gundatharuntej2006-hue/cv_proj/commit/a5e041c)

1. Run `py -3 -m p4_eval.gate check` and confirm `[GATE PASS]`.
2. Verify the final regional bundle against D14 and D19, the gate bank against D14 and its threshold against D13, and the detector against D16–D18 and D24. The [combined run](p4_sealed_prerequisites.md#combined-p2-p3-and-p4-run) uses those locked inputs.
3. Use `p4_eval.gate build-exclusions` and `validate-exclusions` with the approved C01 v1 and reconciled exposure inputs. Record the output SHA-256 in the sign-off. See [P4 sealed-run prerequisites](p4_sealed_prerequisites.md#building-and-validating-the-local-record).
4. Run `py -3 -m p4_eval.gate prereq internal_test --c01 <C01 v1 csv> --exclusions <record.json> --exclusions-sha256 <sha>`. This issues no token.
5. After the reviews and prerequisite check pass, use `unlock` with those same arguments once, then run the combined command on the same reviewed commit. It claims the split token before opening the manifest and runs P2, P3, and P4 on the frozen cohort.
6. Review the completed audit and aggregate tables under `runs/p4-sealed-combined/internal_test/`. The run records the CSV and table hashes and uses the D21 analysis IDs for Tables 12.1 and 12.2. Keep the predictions local.

The challenge submission follows the same gate, with `challenge_test`. It is allowed exactly once (`p4_eval.challenge`).

## 6. Never share

- Anything from `internal_test`, `challenge_test` or calibration images, the Vietnam report set or the TBX11K test set.
- The exclusions records. They hold image IDs; share only their SHA-256 and counts.
- The signing key for `p2_14_score_sealed.py issue`, and the gate tokens in `artifacts\p4\gate`.
- The P1-07 ledgers, pair lists, mappings and verdict sheets. Your verdicts go only through the agreed review steps.
- Image IDs, pair IDs or patient identifiers in any message. Post counts and SHA-256s only.
