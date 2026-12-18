# P3 Stage 1 review and Stage 2 decision drafts

Review record dated 12 December 2026. P3 owns D24. Tharun (P1) approved **full image, CLAHE off, crop margin null**, and P3 recorded the lock in [D24](../decisions/p3_detector_preprocessing.json).

## D24 development evidence

A1, B1 and C1 each completed 75 epochs in one session. All three run folders passed `verify_download.py` against the handoff SHA-256 recorded for their respective Kaggle runs. The saved comparison reports no environment mismatches and covers 642 development images with 99 original lesion boxes.

| Run | Preprocessing | Final-epoch development AP50 |
| --- | --- | ---: |
| A1 | Full image, CLAHE off | 0.570808 |
| B1 | Full image, CLAHE on | 0.550268 |
| C1 | Full image, CLAHE off, same-seed replicate | 0.563853 |

B1 minus A1 is **−0.020540 AP50** (paired 95% percentile bootstrap CI **−0.122961 to +0.065419**). The comparison used 2,000 image-level draws stratified by TB status, master seed 42 and derived seed 380664076. The promotion rule requires a gain of at least 0.01 and a strictly positive lower CI bound. B1 did not meet either condition. C1 minus A1 is −0.006955 AP50 and is descriptive only.

The study used the `no_crop_arms` plan. Record the eligibility decision and the licence status of the lung-crop arms in the D24 lock. Keep the per-image detections, ground truth and resampling CSV in the private evidence store. The saved comparison SHA-256 is `3fac1778f0a2abc9d7d4eeaa52462ff0a7ab26177f7ad8b5bbb4c523f4928fd0`.

The guide-approved [D21 record](../decisions/p4_analysis_plan.json) matches the bootstrap settings used in the saved comparison. The [team decision record](team_decisions_2026-12-11.md) confirms the two full-image arms while the PSPNet licence is open. Tharun checked the gate, verified the evidence hashes, and reproduced the canonical draws. The comparison retains its original provisional status and checksum from before sign-off.

## Serving interface and runtime

Ran `python -m p3_det.profile_preprocessing --arm full-off --arm full-on --out <new-json>` on Windows CPU using the branch checkout at `bbf12e30ac1119bf472e4b81bf952a9705f2d50b`. The C01 v1 extract was verified against its manifest (13,173 listed files). The release index SHA-256 was `fb0443fb99e1944b38f63d207d35f367fb5443abda8a5851c749a16d42444cf5`.

| Arm | Exact pixels | Exact geometry | Median (ms) | p95 (ms) |
| --- | ---: | ---: | ---: | ---: |
| Full image, CLAHE off | 50/50 | 50/50 | 0.00510 | 0.01098 |
| Full image, CLAHE on | 50/50 | 50/50 | 2.77170 | 15.76657 |

The profiler used the same fixed development sample for both arms, seed 0 and three warm-up calls per arm. These timings cover the preprocessing provider and interface checks. E6 measures end-to-end runtime separately.

## D16 and D17 wording for prospective registration

- **D16 (input size)** compares 512 and 640 using final-epoch EMA development AP50, the same locked D24 preprocessing and a matched 75-epoch flat learning-rate schedule. Keep the seed, initialization, batch size, learning rates, augmentations and data splits matched. Score all original boxes in full 512-image coordinates. Choose the higher unrounded AP50, with 512 on an exact tie. Report the paired 95% interval for 640 minus 512 using approved D21 settings. If the winning AP50 is below 0.05, leave D16 unlocked and raise the detector contingency with P4.
- **D17 (checkpoint)** uses `ckpt_best.pt` from the D16-selected run. Choose the epoch with the highest development EMA AP50 and the earliest epoch on an exact tie. Record the epoch, checkpoint SHA-256 and development AP50 with the approved D21 interval. Inference uses the selected EMA weights.

P3 and P4 should record the agreed criteria, registration date and reviewed Git boundary before Stage 2 training. The earlier D16–D19 entries remain in Git under the [history disposition](p3_decision_history_conflict.md). Once D24 and the required approvals are recorded, rebuild the Stage 2 Kaggle bundle from the registered commit and distribute its manifest SHA-256. Ritika runs 640 and Tharun runs 512.

## D20 evidence for review

- The pinned D-FINE Git licence blob at `956d1709314c2c6a4df6f34de232054578a7449f` matches the D20 SHA-256 `c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4`.
- The offline `dfine_s_coco.pth` artifact hashes to `48a6c8cc43eb57186843f752e2e8461ddd3326e0d3c575e71e6e960844683e89`, matching the initialization hash in the Stage 1 comparison.
- The [D20 record](../decisions/p3_licences.json) lists the Grad-CAM and RT-DETRv2 licence evidence. The D-FINE weight terms require separate review. The original separate acknowledgement step was superseded on 18 December by the [decision procedure](../decisions/README.md). P4 reviewed the code, checkpoint and dataset terms at `67ec435`.

## Remaining acceptance work

After the verified Stage 2 runs, apply D16 and D17, fit and review the D18 development threshold, then complete D19 Grad-CAM validation and guide review with the reviewed classifier bundle and development C12. Complete real development integration evidence (C10, C11, C15 and PDFs), coordinate CPU/GPU E6 measurements, and update the detector and explainability reports. The [P3 handoff](p3_handoff.md#acceptance-evidence-still-due) lists the owner dependencies.
