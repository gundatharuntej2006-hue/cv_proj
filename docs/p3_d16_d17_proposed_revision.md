# D16/D17 Stage 2 registration on locked D24

D16 and D17 were re-registered on 12 December 2026 before the Stage 2 runs. The decision JSON files and their result tools carry the same criteria. Both decisions remain unlocked pending final-run evidence and review. The 512 and 640 runs use the same locked [D24 preprocessing](../decisions/p3_detector_preprocessing.json) and guide-reviewed [D21](../decisions/p4_analysis_plan.json).

## D16 input size

> The D-FINE TB-lesion detector input size is chosen between 512 and 640 by development AP at
> IoU 0.50 (methodology section 7), computed with p3_det.metrics.ap50 (pycocotools-equivalent,
> full 512-image coordinates, all original ground-truth boxes) on each run's FINAL-epoch EMA
> weights. Both runs use configs identical except input size (same schedule hash: seed, 75
> epochs, batch size, flat learning-rate schedule and augmentation) and the same approved,
> LOCKED D24 detector preprocessing; runs on provisional preprocessing, and D24 study arms,
> are not eligible. The size with the higher point estimate is kept; an exact tie keeps 512
> (native TBX11K resolution). 95% CIs: percentile bootstrap over development images,
> stratified TB/non-TB, with B and seed from the guide-reviewed D21; the paired bootstrap CI
> of AP50(640) - AP50(512) is reported and does not change the rule. Contingency: if the
> chosen size has development AP50 < 0.05, D16 is not locked, tuning stops, and the detector
> contingency is raised with P4 (negative result reported, link rule disabled, Grad-CAM as the
> main localisation evidence).

## D17 checkpoint

> The D-FINE detector checkpoint (training length) is the epoch with the highest development
> AP at IoU 0.50 (p3_det.metrics.ap50 on the EMA weights, as logged after every epoch in
> train_log.csv to five decimal places) within the fixed 75-epoch flat-learning-rate P3-06
> schedule of the D16-chosen input size, trained on the same approved, LOCKED D24
> preprocessing as the D16 runs; ties on the logged value go to the earliest epoch. Only train
> (training) and development (selection) are used. The checkpoint is that epoch's
> ckpt_best.pt, identified by its SHA-256; inference uses its EMA weights. Its development
> AP50 is reported with a 95% percentile bootstrap CI over images, stratified TB/non-TB, with
> B and seed from the guide-reviewed D21.

## Evidence and history

Both final runs use the agreed 75-epoch flat learning-rate schedule at batch 16. Compare only verified final-run evidence. Record environment differences and resumed sessions with the comparison. The Stage 1 baseline replicate remains descriptive. Final runs retain native precision for development detections and boxes so the selection tools can reproduce AP50.

The active D16/D17 registration history starts after D24 lock commit `a6fb35862aa82031b6b343f0e6f6d6ad67ab3773`. The earlier D08/D09 rules and unsupported scaffold results remain visible in Git under the [P4 disposition](p4_p3_decision_disposition_2026-11-20.md). Rebuild the Stage 2 Kaggle code bundle from the registration commit before training.
