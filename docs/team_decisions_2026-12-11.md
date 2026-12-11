# Team decisions, 2026-12-11

The whole team (P1 Tharun, P2 Atul, P3 Ritika, P4 Kunal) agreed these decisions together. The guide reviewed and accepted D21.

| Item | Decision | Where it is recorded |
|---|---|---|
| D21 statistics plan | Locked as drafted: B = 2000, master seed 42, derived per-analysis seed, PCG64, paired stratified percentile 95% CI, 10 equal-width ECE bins. Guide acknowledgement recorded | `decisions/p4_analysis_plan.json` |
| Stage 1 arms | `all_arms`: the baseline, full with CLAHE on, lung 0.10 with CLAHE off, lung 0.10 with CLAHE on, and the baseline replicate. If C05 cannot be built, switch to `no_crop_arms` and rebuild the Kaggle package before any run | `src/p3_det/configs/kaggle_plan.json` |
| Learning-rate schedule | Kept as the D-FINE config sets it: no decay over the 75 epochs, and no rescaling for batch 16. All arms and finals use the same schedule, so the comparison stays fair | this file |
| Baseline replicate | Descriptive run-to-run noise only. It is never part of the D24 selection rule | `kaggle_plan.json` (`replicate_declaration`) |
| Release index format (TA-34/35) | `tbx11k_release_v1` (the format the detector reads) is canonical. P1 also writes its own index | this file |
| CLAHE schema (D08) | CLAHE images are a separate store in the release. The columns `path_img512_clahe` and `sha256_img512_clahe` exist only in the Kaggle extract's C04 | this file |
| D24 record and exclusions record | The fields that `p3_det.compare_preprocessing` writes, as they are now | this file |
| Exposure CSV | The format that `scripts/p2_47_exposure_v1.py` writes | this file |
| PSPNet weights for C05 | Approved for the lung ROI | this file |
| D13 OOD margin | The `p2_48` draft rule (margin > 0, flooring). The value is locked after it has been run on C01 v1 | this file |
| D03 thresholds | Fitted with `p4_stats.fit_triage` on C01 v1 development scores, then locked | this file |

Values that depend on data (D13, D03, D24, D16 and D17) are locked only after the data step that produces them. Agreeing a rule here does not stand in for its result.
