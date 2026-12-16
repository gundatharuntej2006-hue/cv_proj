# §5 The final P2 system on the frozen split (C01 v1)

*Owner: Person 2. This section supersedes the provisional-split numbers in §4, §6, §17 and
the abstract wherever they disagree. Every figure here is on the frozen split C01 v1
(SHA-256 `66506f59…7fbf`) and comes from a locked decision record or the artifact it
cites. Only train and development were read. The internal test result comes from the
sealed run (§P4), which has not been done yet.*

## 5.1 What is served

One image passes through these stages (`src/p4_pipeline/api.py`, `src/p2_cls/pipeline_v2.py`):

1. **Quality gate (D07).** Six fixed rules reject blank, under-exposed, over-exposed or
   heavily cropped images: pixel std < 0.02, mean < 0.12 or > 0.88, saturated fraction
   > 0.5, shorter side < 256 px, aspect ratio > 1.6. On development none of these rejected
   a valid image (rejection rate 0.0).
2. **Out-of-distribution gate (D13).** The image's frozen RAD-DINO embedding (full image,
   CLAHE off) is compared with a bank of the 5,940 C01 v1 train embeddings by k-nearest
   neighbours (k = 5). It is refused if its score exceeds **0.7007**. The bank is pinned by
   SHA-256 (`a89fc97d…7cac`, D14), so the gate reports itself unavailable if the file
   changes.
3. **Lung masking.** The TorchXRayVision PSPNet lung segmenter masks the image to the lungs.
   This keeps the classifier from reading the image border (§5.5).
4. **Regional embedding.** Frozen RAD-DINO (`microsoft/rad-dino`, revision `110cbc18…`, MIT)
   embeds the masked 512 px image, and the 37×37 patch grid is pooled to a **12×12 grid of
   regions**.
5. **Classifier (D11, D14).** A linear head scores every region. The image score is the
   **maximum** over the regions, so the highest-scoring region is the reason for the
   decision by construction rather than a saliency map added afterwards. This is model
   `radino_regional_g12_max_bin`, head SHA-256 `2a9fe30b…9a26`, 3,845 trainable
   parameters, averaged over 5 seeds.
6. **Calibration (D22).** Temperature scaling with **T = 0.8231**.
7. **Triage (D23, P4).** Conformal thresholds turn the calibrated probability into TB,
   REFER or NOT_TB. Until D23 is locked, cases get a score but no category.

The backbone is never trained. Only the head (step 5) and the scalar T (step 6) were fitted.

## 5.2 Locked P2 decisions

| ID | Decision | Locked value | Basis (C01 v1 unless stated) |
|---|---|---|---|
| D06 | Near-duplicate threshold | τ = 0.95 (cosine, ≥) on RAD-DINO embeddings | Pre-registered rule: the band [0.95, 0.98) adds 4 pairs, under the limit of 150. All cross-split candidates were excluded by the team's conservative rule (D02) |
| D07 | Quality rules | the six rules in §5.1 | 0% rejection on development |
| D08 | CLAHE | off | Every CLAHE-on variant had lower AUC. Full image: ΔAUC −0.0086 [−0.0176, −0.0019], 5 seeds, 2,000 paired resamples |
| D09 | Lung-box crop margin | 0.10 | Ties with 0.15 at AUC 0.9953. No margin beats the full image (ΔAUC +0.0001 [−0.0014, +0.0013]). Applies only to the legacy crop classifier, which is not served |
| D10 | Training recipe | weighted sampler; at most 120 epochs; early stopping on development AUC, patience 15; train log prior odds added to the bias | Pre-registered |
| D11 | Head type | binary primary, three-class kept as auxiliary | Both reach sensitivity 1.000 [0.940, 1.000] at 70% specificity, a tie under the criterion. Binary keeps the existing choice |
| D12 | Baseline | EfficientNet-B3 (ImageNet), full image, CLAHE off, `470d9b1c…` | Development AUC 0.9999 (optimistic, chosen on development) |
| D13 | OOD threshold | k = 5, threshold 0.7007 | Largest threshold that still rejects 100% of both alien pools, less a 0.04 margin |
| D14 | Model registry | regional head `2a9fe30b…`, baseline `470d9b1c…`, gate bank `a89fc97d…` | Development AUC 0.9454 (seed mean) |
| D15 | Licences | RAD-DINO MIT; timm EfficientNet-B3 Apache-2.0; PSPNet Apache-2.0 (D05); OOD pools under their own terms | Recorded with sources |
| D22 | Temperature | T = 0.8231 | NLL 0.2289 → 0.2236, ECE 0.1014 → 0.0847 (642 images, 60 TB) |

All of these were reviewed and locked by Person 3. The sealed gate checks each record
(`src/p4_eval/gate.py`).

## 5.3 Development results

Development is 642 images, 60 of them TB.

| Model | Role | Development AUC |
|---|---|---|
| `radino_regional_g12_max_bin` | **served** | **0.9454** (per seed 0.9398–0.9457) |
| global-embedding binary head (D11) | not served | 0.9960 |
| EfficientNet-B3 (D12) | baseline, not served | 0.9999 |

Operating points of the served head, fitted on development only: logit −2.0569 at 70%
specificity and −0.3424 at 90% specificity.

**The served model has the lowest development AUC of the three, on purpose.** §5.5 explains
why.

## 5.4 Out-of-distribution gate on C01 v1

The bank is C01 v1 train (5,940 images). The threshold was chosen on development, with no
calibration or test image read.

| Rule | Threshold | False flags, all dev | Sick non-TB | Active TB | Healthy | Aliens rejected |
|---|---|---|---|---|---|---|
| original (flag 5% of development) | 0.5633 | 4.83% | 10.28% | 2.08% | 0.33% | – |
| **amended (locked)** | **0.7007** | **0.31%** | **0.71%** | **0.0%** | **0.0%** | non-medical 100%, laterals 100% |

The original rule flagged one in ten sick-but-not-TB patients, who are exactly the patients
a triage tool must not turn away. The amended rule removes almost all of those false flags
and still rejects every alien image. Only two kinds of alien image were tested: lateral
views (CheXpert Plus, 500) and non-medical photographs (Wikimedia Commons, 246). Other body
parts were never obtained, so the gate is unchecked against them.

## 5.5 Why the served model is not the best-scoring one

On TBX11K the classifier can score well without looking at the lungs:

- **The border shortcut.** A head trained on the outer 12% frame of the image alone reaches
  AUC 0.9094 on TBX11K (`docs/p2_shortcut_probe.md`). That trick does not carry over to
  Shenzhen or Montgomery (`docs/p2_shortcut_does_not_transfer.md`), so part of any TBX11K
  figure is the dataset, not the disease.
- **What happened on screening data.** On a real screening cohort from Vietnam (Codlin et
  al., 2025), whole-image global pooling scored 0.6151 on the full cohort. Masking to the
  lungs raised that to 0.6743. Lungs-masked 12×12 max pooling scored **0.7242
  [0.6843, 0.7618]** on the reserved half (1,356 people, 141 with TB), against **0.7862**
  for the commercial Lunit INSIGHT 3.9.0.1 on the same half (`docs/p2_focal_pooling_final.md`).
  These are earlier heads on the provisional split, and the evaluation sets differ, so the
  figures are not one before-and-after improvement.

The served design keeps the two choices that helped outside TBX11K: lung masking and
regional max pooling. Its lower development AUC is consistent with it no longer reading the
border. We did not test that directly on C01 v1, so it is an interpretation, not a
measurement.

**The external figures above were measured for earlier heads, not for `2a9fe30b…`.** This
head's external performance is unmeasured (bundle `known_external`). The P4 external
evaluation (D04) is the place to measure it.

## 5.6 Limitations to report

1. **Development is not untouched.** Every C01 v1 train and development image was seen by
   earlier provisional P2 models: 572 of 642 development images were used for training and
   70 for model selection (`artifacts/p2/c01_v1_rerun_ws/exposure_c01.md`). The development
   numbers in §5.3 are therefore optimistic. The internal test split was never scored with
   labels, so the sealed run is the honest figure.
2. **Calibration trade-off.** The D10-recipe head ranks better than the earlier
   logit-adjusted head (AUC 0.9454 against 0.9382) but is less well calibrated after
   scaling (ECE 0.0847 against 0.0531).
3. **The baseline was trained differently.** The EfficientNet-B3 run stopped early for
   Kaggle time limits (at most 40 epochs, patience 8, no augmentation, fixed learning rate)
   instead of the D10 recipe. Its 0.9999 was chosen on development, so the fair comparison
   is the sealed test.
4. **PSPNet training data.** The lung segmenter is Apache-2.0 (D05), but which data trained
   the checkpoint is unconfirmed. Cite TorchXRayVision (Cohen et al.) and ChestX-Det
   (Lian et al.).
5. **OOD coverage.** The gate is checked against laterals and non-medical images only. At a
   new site the threshold should be refit conformally on about 25 local normal frontal
   images.
6. **Detector interaction.** On 6 public non-TBX11K X-rays, the detector at D18's preview
   threshold produced 45, 172 and 97 boxes on three images, including two the classifier
   scored low (p = 0.05 and 0.12). Once D23 is locked, the lesion-count link rule would send
   those images to REFER. This is an external-data limitation of the detector, recorded
   rather than tuned away on six images.
7. **Exploratory clinical fusion.** The optional fusion of clinical fields
   (`fusion.json`) was fitted on an exposed cohort and is never a replacement for the image
   score.
