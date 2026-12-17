# Lesion detection (D-FINE)

*Owner: P3. Reviewer: P4. Every number cites its source in square brackets; "TBD: waiting on ..." marks results
that do not exist yet.*

## Why D-FINE

The detector localises TB lesions and supplies the evidence for the link rule, which can move
a NOT TB case to REFER (methodology section 9.3). We use D-FINE, a recent DETR-family detector that predicts box
edges as refined probability distributions instead of single numbers. It is released under the Apache-2.0
licence, verified from the licence file at the pinned commit `956d170` [decisions/p3_licences.json]. That
replaces the copyleft detector named in the proposal [README.md, section 8]. The comparison detector RT-DETRv2 (an extension) is also
Apache-2.0 [decisions/p3_licences.json].

## Task set-up

- **Single class.** All radiologist boxes form one class, `tb_lesion`. The active / latent / combined labels are
  kept only for the stratified analysis (methodology section 7).
- **Training data.** Both runs used 5,939 images, including 539 positives and 5,400
  negatives. One label-withheld row was skipped. The [handoff summary](../artifacts/p3/det/stage2_handoff.json)
  records the counts for each run.
- **Input.** [D24](../decisions/p3_detector_preprocessing.json) selected the full image with
  CLAHE off. Both sizes use the same preprocessing. Development AP50 uses all original boxes
  in the 512 by 512 image coordinate system.
- **Augmentation.** Mild scale and shift plus brightness and contrast only. Augmentation never removes a box. No
  flips, because a mirrored chest X-ray is anatomically implausible [src/p3_det/data/augment.py].
- **Pretrained start.** D-FINE-S starts from the official COCO-only checkpoint, loaded where parameter shapes
  match. The COCO class head does not fit one class and is re-initialised [src/p3_det/configs/dfine_512.yaml].
  Both runs used the same [COCO starting weights](../artifacts/p3/det/stage2_handoff.json),
  SHA-256 `48a6c8cc43eb57186843f752e2e8461ddd3326e0d3c575e71e6e960844683e89`.
- **Training plan.** Both D-FINE-S input sizes use the same AMP schedule, training seed 0,
  and batch size 16. Stage 1 used 75 epochs. For Stage 2 the team shortened both schedules
  to 35 epochs before training, keeping the other settings fixed
  ([schedule change](../docs/team_decisions_2026-12-11.md), [team agreement](https://github.com/gundatharuntej2006-hue/cv_proj/commit/8486d34)).
- **Feasibility evidence.** On synthetic inputs, the timed T4 epoch peaked at 8.60 GB for
  the 512 config and 11.75 GB for the 640 config. The separate Kaggle CPU recovery test
  recovered the epoch 6 checkpoint from Drive and finished at epoch 19.
- **Measured training costs.** Summed epoch times were 7,465.2 seconds at 512 and
  10,011.8 seconds at 640. Peak memory was 7.709 GB and 11.255 GB respectively.
  [Stage 2 logs and hashes](../artifacts/p3/det/stage2_handoff.json)

## Input size selection (D16)

P3 reproduced [Atul's comparison](../docs/p3_stage2_review.md) using the final EMA
weights of both 35-epoch runs. The two runs shared the same schedule and development
ground truth, with 642 images (60 TB and 582 non-TB) and 99 boxes.
Part C used R7 reference `30cb80f` and Part B used `e885465`.

| Final EMA comparison | Development AP50 | 95% CI |
|---|---:|---:|
| 512 | 0.73307 | 0.63938 to 0.82576 |
| 640 | 0.72492 | 0.62304 to 0.82417 |
| 640 minus 512, paired | -0.00815 | -0.08647 to +0.06532 |

[D16](../decisions/p3_det_input_size.json) locked **512 px** by the higher final-epoch
point estimate. The [paired interval](../artifacts/p3/det/select_size/d16_comparison.json)
includes zero, so the comparison does not establish superiority.

AP50 is computed as in pycocotools. Our implementation matches pycocotools to within 1e-3 on three test
fixtures [tests/p3_det/test_det_metrics.py]. It is evaluated in full-image 512 coordinates against the original
boxes (D21). CIs are percentile bootstrap over images, stratified TB / non-TB [src/p3_det/metrics/stats.py].

## Checkpoint and confidence threshold (D17, D18)

- **Checkpoint (D17).** The epoch with the highest development AP50; the earliest wins on ties. The checkpoint is
  identified by its SHA-256 [decisions/p3_det_checkpoint.json, criterion].
  - [D17](../decisions/p3_det_checkpoint.json) locked **epoch 24** (zero-based, 25 completed
    epochs) with development AP50 **0.75678** (95% CI 0.65996 to 0.84629).
    P3 verified `ckpt_best.pt` against the [checkpoint evidence](../artifacts/p3/det/lock/d17_evidence.json).
    This maximum was used only for checkpoint selection.
- **Confidence threshold (D18), pre-registered rule:** "the lowest confidence threshold such that at most 5% of
  development non-TB images have any detection box above it" [decisions/p3_det_conf_threshold.json]. It is searched on a 0.001 grid with `score >= t`
  [decisions/p3_det_conf_threshold.json, criterion].
  - P3 and P4 independently reproduced **0.011** for the 512 px checkpoint.
    On the 642 development images, 28 of 582 non-TB images had at least one box
    (4.81%, Wilson 95% CI 3.35% to 6.87%). Image-level lesion sensitivity was
    60 of 60 TB images (100%, Wilson 95% CI 93.98% to 100%). Each had at least one
    detection overlapping an annotated lesion at IoU of 0.50 or higher. The rule uses the
    observed share. Its upper confidence limit exceeds 5%. P4 confirmed the
    [registration history](../docs/p3_decision_history_conflict.md#d18-history-review).
    P3 removed the guide acknowledgement requirement after measuring the result. No guide approval is claimed.

### Limitation on public images

At the unchanged threshold of 0.011, the detector returned **45, 172 and 97 boxes**
on three of six public X-rays outside TBX11K. The development rule counts each image
once regardless of how many boxes it contains. A high box count can therefore trigger
the lesion-count referral rule even when the classifier score is low. This six-image
check cannot estimate how often that happens in a new population. We did not retune
the threshold or use these images for model selection.

For D04, report the distribution of box counts and the number and proportion of
cases referred by the lesion rule at the locked settings. Compare the classifier-only
decision with the final decision to isolate additional referrals. Keep the six-image
observation separate from those external evaluation results.

## Results on the sealed internal test (from P4's tables)

Detection must be run once under P4's gate token (P3-13), after decisions are locked. No P3 sealed-run result
is currently available. The tables below are pending; they do not describe an executed evaluation.

| Measure | Value | 95% CI | n (TB / non-TB images, boxes) | Source |
|---|---|---|---|---|
| AP at IoU 0.50 | TBD | TBD | TBD | TBD: waiting on artifacts/p4/tables/t12_4_detection.csv |
| Image-level lesion sensitivity (at D18) | TBD | TBD | TBD | TBD: waiting on artifacts/p4/tables/t12_4_detection.csv |
| FROC lesion sensitivity @ 1 FP/image | TBD | TBD | TBD | TBD: waiting on artifacts/p4/tables/t12_4_detection.csv |
| FROC lesion sensitivity @ 2 FP/image | TBD | TBD | TBD | TBD: waiting on artifacts/p4/tables/t12_4_detection.csv |
| FROC lesion sensitivity @ 4 FP/image | TBD | TBD | TBD | TBD: waiting on artifacts/p4/tables/t12_4_detection.csv |

**FROC definition.** Lesion sensitivity is the best value reachable while averaging at most k wrong boxes per
image, counted over all images (TB and non-TB), with no interpolation. A second box on an already-found lesion
counts as a false positive [src/p3_det/metrics/detection.py].

### Subtype-stratified results (secondary)

Each subtype row uses that subtype's TB images plus all non-TB images, so false positives on healthy and
sick-non-TB images still count [src/p3_det/metrics/detection.py].

| Subtype | AP50 (95% CI) | Image-level sensitivity (95% CI) | FROC @ 1 / 2 / 4 FP | n TB images | Source |
|---|---|---|---|---|---|
| Active TB | TBD | TBD | TBD | TBD | TBD: waiting on artifacts/p4/tables/t12_4_detection_subtype.csv |
| Latent TB | TBD | TBD | TBD | TBD | TBD: waiting on artifacts/p4/tables/t12_4_detection_subtype.csv |
| Active + latent | TBD | TBD | TBD | TBD | TBD: waiting on artifacts/p4/tables/t12_4_detection_subtype.csv |

## Latent TB caveat

**The latent and combined results are not reliable.** The whole TBX11K dataset contains only 212 latent-TB
images and 54 images with both active and latent findings [docs/methodology.md, section 1.1 table]. Our sealed
internal test is half of the official validation split [docs/methodology.md, section 1.2], and that whole split
holds only 36 latent and 7 combined images [docs/methodology.md, section 1.1 table]. With so few images the
confidence intervals are very wide. Our metrics
code labels every latent row "not reliable (very small n)" and any subtype row with fewer than 30 TB images as
"small n" [src/p3_det/metrics/detection.py]. These rows are reported for completeness only; no conclusion about
latent TB should be drawn from them.
