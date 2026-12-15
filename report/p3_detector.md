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
- **Training data.** The training split has about 540 TB images, all with radiologist boxes, out of about 5,940
  training images [docs/methodology.md, section 1.2]. Non-TB images are included as negatives with no boxes.
  TB images without boxes ("uncertain TB") are excluded, because they contain disease but have no box to learn
  from [src/p3_det/data/dataset.py]. Exact counts after deduplication: TBD: waiting on
  decisions/p1_splits.json (D01) and the run's `train_data` record in run_meta.json.
- **Input.** [D24](../decisions/p3_detector_preprocessing.json) selected the full image with
  CLAHE off. Both sizes use the same preprocessing. Development AP50 uses all original boxes
  in the 512 by 512 image coordinate system.
- **Augmentation.** Mild scale and shift plus brightness and contrast only. Augmentation never removes a box. No
  flips, because a mirrored chest X-ray is anatomically implausible [src/p3_det/data/augment.py].
- **Pretrained start.** D-FINE-S starts from the official COCO-only checkpoint, loaded where parameter shapes
  match. The COCO class head does not fit one class and is re-initialised [src/p3_det/configs/dfine_512.yaml].
  The SHA-256 of the starting weights is recorded in each run's run_meta.json: TBD: waiting on
  artifacts/p3/det/runs/*/run_meta.json.
- **Training plan.** Both D-FINE-S input sizes use the same AMP schedule, training seed 0,
  and batch size 16. Stage 1 used 75 epochs. For Stage 2 the team shortened both schedules
  to 35 epochs before training, keeping the other settings fixed
  ([schedule change](../docs/team_decisions_2026-12-11.md), [team agreement](https://github.com/gundatharuntej2006-hue/cv_proj/commit/8486d34)).
- **Feasibility evidence.** On synthetic inputs, the timed T4 epoch peaked at 8.60 GB for
  the 512 config and 11.75 GB for the 640 config. The separate Kaggle CPU recovery test
  recovered the epoch 6 checkpoint from Drive and finished at epoch 19. Real training
  duration and peak memory still need the final run logs.

## Input size selection (D16)

Atul reported checking the 512 run hashes, all 35 epochs and agreement with the 640
configuration except for input size. The following development results come from his
Stage 2 handoff. P3 reproduced the 640 final AP50 from the [Part B handoff](../docs/p3_stage2_review.md).
The R7 references are `30cb80f` for Part C and `e885465` for Part B.

| Final EMA comparison | Development AP50 | Paired 95% CI |
|---|---:|---:|
| 512 | 0.7331 | |
| 640 | 0.7249 | |
| 640 minus 512 | -0.008 | -0.086 to +0.065 |

The [D16 rule](../decisions/p3_det_input_size.json) selects **512** by the higher final-epoch
point estimate. The paired interval includes zero, so the comparison does not establish
superiority. The difference is shown at the precision reported by Atul. Individual intervals,
image and box counts await the comparison artifact. P4 confirmed the registration boundary. Both locks await the private Part C run.

AP50 is computed as in pycocotools. Our implementation matches pycocotools to within 1e-3 on three test
fixtures [tests/p3_det/test_det_metrics.py]. It is evaluated in full-image 512 coordinates against the original
boxes (D21). CIs are percentile bootstrap over images, stratified TB / non-TB [src/p3_det/metrics/stats.py].

## Checkpoint and confidence threshold (D17, D18)

- **Checkpoint (D17).** The epoch with the highest development AP50; the earliest wins on ties. The checkpoint is
  identified by its SHA-256 [decisions/p3_det_checkpoint.json, criterion].
  - Atul reported **epoch 24** for the 512 run with development AP50 **0.7568** and
    `ckpt_best.pt` SHA-256 prefix `1f40c31c`. This within-run maximum was used only for
    checkpoint selection. The full digest and confidence interval await D17 evidence.
- **Confidence threshold (D18), pre-registered rule:** "the lowest confidence threshold such that at most 5% of
  development non-TB images have any detection box above it" [decisions/p3_det_conf_threshold.json]. It is searched on a 0.001 grid with `score >= t`
  [decisions/p3_det_conf_threshold.json, criterion]. The guide's acknowledgement is required before locking.
  - Threshold, share of non-TB images with a box (Wilson CI, n) and TB image-level lesion sensitivity at the
    threshold: TBD: waiting on decisions/p3_det_conf_threshold.json (D18, with guide_ack).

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
