# Team decisions, 2026-12-11

The whole team (P1 Tharun, P2 Atul, P3 Ritika, P4 Kunal) agreed these decisions together. The guide reviewed and accepted D21.

The P1-07 duplicate review is not decided here. It follows TA-05 (rev 4): Ritika reviews, Kunal approves, Atul holds the key, and Tharun coordinates without reviewing any pair. It runs batch by batch; TA-17a v4 covers batch 01 only, and the later batches need their own agreed terms. The review ledgers stay on the P1 owner's machine.

Batch 01 (decided together by all four, 2026-12-11): the guide has acknowledged TA-17a v4 and all four accept it. For the batch-01 session only, P1 copies the six batch-01 rows (`candidate_id`, `image_id_a`, `image_id_b`) to a private folder on Atul's laptop, outside every repository; the full ledgers stay with P1. The key holder makes the mapping with `scripts/p2_42_neutral_ids.py make --out <private>/b01_mapping.csv` (the format `p1_data.p107_record` checks), posts its SHA-256, and builds the packets with `scripts/p2_43_p107_packets.py`. The mapping and the pair rows then leave the laptop before any viewing.

Draft 13 (C01 v1 from the 77 reviewed pairs, the remaining pairs in v1.1): Kunal (P4) accepted it in person, 2026-12-11, with the rest of the team. Kunal will not take part in the batch-01 viewing; all four (Kunal included) accepted Tharun (P1) as the batch-01 approver in his place. The 5 Dec batch-01 draw is replaced by a new draw; nobody viewed anything under the old commitment. This changes TA-05 for batch 01 only, and it has a limit that goes into the record and the report: Tharun had already seen all 160 candidate pairs as coordinator, so his batch-01 view is not blind. Ritika's review stays fully blind.

| Item | Decision | Where it is recorded |
|---|---|---|
| D21 statistics plan | Locked as drafted: B = 2000, master seed 42, derived per-analysis seed, PCG64, paired stratified percentile 95% CI, 10 equal-width ECE bins. Guide acknowledgement recorded | `decisions/p4_analysis_plan.json` |
| Stage 1 arms | `no_crop_arms` for now: the baseline, full with CLAHE on, and the baseline replicate. The lung-crop arms need C05, and C05 needs the PSPNet weights licence (below). If the licence clears before Stage 1, switch to `all_arms` and rebuild the Kaggle package before any run | `src/p3_det/configs/kaggle_plan.json` |
| Learning-rate schedule | Kept as the D-FINE config sets it: no decay over the 75 epochs, and no rescaling for batch 16. All arms and finals use the same schedule, so the comparison stays fair | this file |
| Baseline replicate | Descriptive run-to-run noise only. It is never part of the D24 selection rule | `kaggle_plan.json` (`replicate_declaration`) |
| Release index format (TA-34/35) | `tbx11k_release_v1` (the format the detector reads) is canonical. P1 also writes its own index | this file |
| CLAHE schema (D08) | CLAHE images are a separate store in the release. The columns `path_img512_clahe` and `sha256_img512_clahe` exist only in the Kaggle extract's C04 | this file |
| D24 record and exclusions record | The fields that `p3_det.compare_preprocessing` writes, as they are now | this file |
| Exposure CSV | The format that `scripts/p2_47_exposure_v1.py` writes | this file |
| PSPNet weights for C05 | **Open.** This is an outside licence question (TorchXRayVision issue #205, unanswered), so the team cannot settle it alone. Until it is answered, no lung masks are built and the no-crop plan is used | this file |
| D13 OOD margin | The `p2_48` draft rule (margin > 0, flooring). The value is locked after it has been run on C01 v1 | this file |
| D03 lung-mask sanity ranges | Set by P1 from the mask sanity run, then locked. Needed only for the crop arms, so not while the PSPNet licence is open | this file |
| D22 temperature and D23 triage thresholds | Fitted with `p4_stats.fit_triage` (D22 on C01 v1 development scores, D23 on calibration scores), then locked | this file |

**C01 v1 by conservative exclusion (all four, 2026-12-11).** To start training now, C01 v1 is built without waiting for the visual review: `scripts/p1_conservative_ledgers.py` sets every unreviewed pair that touches development, calibration or internal_test to `DUPLICATE`, so its later-split image is excluded and nothing can leak into evaluation. Those pairs stay `NOT_STARTED` and their comments say they were not visually reviewed; train-only pairs stay `PENDING` for C01 v1.1. The cost is a smaller evaluation set, reported as such. The batch-01 review is paused; it can still run later as a check of how many excluded pairs were real duplicates, but it cannot bring excluded evaluation images back (v1.1 may change only train rows).

**R-7 amendment: three Kaggle accounts (all four, 2026-12-11).** Parts A, B and C each run on one team member's own Kaggle account. Only the train+development C01 v1 extract (`p3_c01v1_extract.zip`, built once by P1), the code bundle and the deps zip are uploaded, each as a private dataset. The extract goes from P1 to each account holder by pendrive in person, never by chat or cloud link, and is deleted from the pendrive after upload. Sealed splits, calibration data, pair lists and mappings never go to Kaggle. `R7_APPROVAL_REF` is the commit that adds this paragraph.

Values that depend on data (D13, D03, D24, D16 and D17) are locked only after the data step that produces them. Agreeing a rule here does not stand in for its result.

**Stage 2 schedule shortened to 35 epochs (agreed before any Stage 2 run).** To fit each final run in about 4 hours on one T4, both final runs (512 and 640) train for 35 epochs instead of 75, with everything else unchanged (seed, batch 16, flat learning rate, augmentation, the locked D24 preprocessing). The D16 and D17 criteria and both configs say 35. Stage 1 (the D24 study) used 75 epochs; the report states this difference, and D17 can only pick a checkpoint within the 35 epochs. Agreed by P4 (Kunal) and P3 (Ritika, owner of D16 and D17) before any Stage 2 run; criteria are only changed through P4. The Stage 2 Kaggle package is built from commit cd25af98873e998a0f624e36ceb238c4ce2f58a4 (code bundle manifest SHA-256 44dab5d4f33aece97a069a8aa411cbbb771f9896ae15660a82baa38429b84547).
