# Explainability (Grad-CAM on RAD-DINO) and the guide review

*Owner: P3. Reviewer: P4. Heatmaps are **attention evidence, not a finding**. Agreement with radiologist boxes is
overlap with incomplete annotations. It is **not** proof that an explanation is clinically correct (methodology
section 10).*

## Reviewed C01 v1 regional head

The [P2 promotion](../artifacts/p2/bundle_v2_regional/promotion.json) supplies the
D14 weighted-sampler head `2a9fe30b` for `radino_regional_g12_max_bin`.
We checked all three [bundle digests](../docs/evidence/p3_d19_c01_hashes.json)
against the promotion record using the committed LF digest for bundle.json.
On deterministic synthetic patch tokens the absolute difference between the
P3 and P2 ensemble logits was 2.38e-7. The largest absolute difference across
the five seed scores was 9.54e-7. Gradients reached the patch tokens and were finite and nonzero.
This isolates the scoring head. Real image preprocessing, encoder parity and heatmap
quality still need development checks. The bundle retains its provisional flag.
[Reproduction steps](../docs/p3_dec15_checks.md)

## Adapting Grad-CAM to a Vision Transformer

The C01 v1 classifier uses PSPNet masks to retain the lungs on the full 512 by 512
canvas. The detector uses the full unmasked image under D24. For the regional
classifier, each of five heads scores a 12 by 12 grid. Each head selects its
highest logit, and the service averages those five logits before clinical fusion.
The [V2 provider](../src/p2_cls/api_v2.py) exposes that logit at output 1.
The [Grad-CAM implementation](../src/p3_xai/gradcam.py) uses the last transformer
block because its patch outputs contribute directly to the regional head.
Heatmaps cover the full 512 by 512 frame. The provider uses float32 while GPU
serving uses float16. Different heads may select
different cells, so the peak of the averaged display map can differ from the
regions that contributed to the score.

The [regional protocol](../docs/p3_regional_protocol_draft.md) calls for matching
the serving mask and pooling, then comparing scores and peak
cells on the same development images. P4 approved the [regional rule](../decisions/p3_gradcam_config.json)
for development validation. The rule-only commit `f4d019b` follows the exclusive
D19 boundary `67ec435`. P2 ran every check at `e85d549` on the RTX 4050
(torch 2.6.0+cu124) with the D14 `radino_regional_g12_max_bin` bundle, whose
three file hashes matched the [handoff record](../docs/evidence/p3_d19_c01_hashes.json).
D19 is locked on this evidence (19 December 2026), with P4 as reviewer.
[Aggregate evidence](../artifacts/p3/xai/d19/d19_aggregate.json)

**Score parity.** On all 642 readable development images (no decode failures),
the largest difference between the float32 Grad-CAM score and the served float16
score was 0.0058 logits, against the 0.02 limit. The largest per-seed peak
difference was 0.0099. On 9 images one seed selected a different region in the
two paths. All 9 were near-ties: the gap between that seed's top two regions was
0.00009 to 0.00080 (median 0.00052), below the numerical difference between the
paths [artifacts/p3/xai/d19/d19_followup.json]. In 3 of the 9 images the displayed
region differs from the served seeds' most common peak. On 439 images the five
served seeds select more than one region between them, a property of the classifier
rather than of the explanation path.

**Target layer.** The target is the output of the last RAD-DINO block,
`backbone.encoder.layer.11`, confirmed at runtime on the served bundle
[artifacts/p3/xai/d19/d19_followup.json].

### Original D19 protocol for the CLS classifier

Grad-CAM was designed for convolutional networks, which produce a 2-D feature map. RAD-DINO is a Vision
Transformer: each block outputs a list of tokens, namely one CLS token, possibly some register tokens, and one
token per image patch. We adapted it in three steps [src/p3_xai/gradcam.py; decisions/p3_gradcam_config.json, D19]:

1. **Target layer.** We use the first LayerNorm (`norm1`, the attention input) of the last transformer block.
   We do not use the block's output. The classifier head reads the CLS token through a final per-token
   LayerNorm, so at the block output the patch tokens receive exactly zero gradient. This is verified by a test
   [tests/p3_xai/test_gradcam.py]. The layer is found by inspecting the classifier module, not hard-coded.
2. **Reshape rule.** We drop the CLS and register tokens; their number is read from the model configuration. The
   remaining patch tokens are reshaped into the patch grid (input size ÷ patch size). A mismatch in the token
   count is an error.
3. **Target and mapping.** The target is the TB logit. The map is computed on the lung crop, resized to the crop,
   normalised to [0, 1] inside it, and pasted into a 512 × 512 canvas that is zero outside the crop.

Peak GPU memory for one heatmap must be at most 5.5 GB on the RTX 4050 [decisions/p3_gradcam_config.json,
criterion]. For the regional model, one explanation after one warm-up peaked at 1.32 GB reserved
(1.20 GB allocated) on the RTX 4050 [artifacts/p3/xai/d19/d19_aggregate.json, vram]. PASS.

## Model-randomisation sanity check

A heatmap that does not change when the model's learned weights are destroyed is explaining the image, not the
model (Adebayo et al., 2018). Pre-registered check [decisions/p3_gradcam_config.json, criterion]:
- re-initialise the classifier head;
- recompute heatmaps on 20 development images (10 TB, 10 non-TB) [decisions/p3_gradcam_config.json];
- require a mean absolute Spearman correlation (|rho|) with the original heatmaps below 0.5, computed inside the
  crop only [decisions/p3_gradcam_config.json];
- report the maximum |rho| and the per-image values, and the same check with the head and last block re-initialised.

The regional rule draws 20 development images (seed 0, 10 TB and 10 non-TB), applies the serving
mask, re-initialises all five head weights and biases, and compares heatmaps over all full-frame
pixels rather than inside a crop. No trained map was constant and no correlation was undefined.
Per-image values stay private. [Regional D19 protocol](../docs/p3_regional_protocol_draft.md)

| Randomised part | Mean abs Spearman (rule) | Max abs Spearman | Mean signed Spearman (not the rule) | n images | Pass (below the pre-registered limit) | Source |
|---|---|---|---|---|---|---|
| Head | 0.120 | 0.261 | 0.085 | 20 | PASS (< 0.5) | [artifacts/p3/xai/d19/d19_aggregate.json](../artifacts/p3/xai/d19/d19_aggregate.json) |
| Head + last block | 0.085 | 0.331 | 0.066 | 20 | (reported) | [artifacts/p3/xai/d19/d19_aggregate.json](../artifacts/p3/xai/d19/d19_aggregate.json) |

Randomising the head changes the maps substantially: the mean |rho| of 0.12 is far below 0.5, so the
heatmaps depend on the trained weights.

Why the absolute value: a signed correlation below 0.5 is also met by an *inverted* map, which still depends on the
weights [decisions/p3_gradcam_config.json, criterion]. Runs on P2's stub or on stand-in models are labelled
"stub, not evidence" and are never cited here [src/p3_xai/sanity.py].

## Localisation agreement (development)

The measures are computed on development TB images that have radiologist boxes [src/p3_xai/metrics.py]
(per-image tables: TBD: waiting on the C11 development tables from python -m p3_xai.export_c11):
- **Pointing accuracy:** the share of images whose heatmap peak lies inside any box.
- **Energy-in-box:** the share of heatmap mass inside the boxes.

CIs are percentile bootstrap over images. The development split has only about 60 TB images
[docs/methodology.md, section 1.2], so these intervals are wide.

| Model | Pointing accuracy (95% CI) | Mean energy-in-box (95% CI) | n images / boxes | Source |
|---|---|---|---|---|
| Primary (lung crop) | TBD | TBD | TBD | TBD: waiting on artifacts/p3/xai/loc_summary_development.json |
| Full-image comparator | TBD | TBD | TBD | TBD: waiting on artifacts/p3/xai/loc_summary_development.json |

## Planned crop comparison (methodology section 14)

The original comparison calls for two approved models on the same images, with paired
bootstrap CIs of the difference (crop − full). The regional D19 proposal uses the served
full-frame lungs-only classifier. Confirm the comparator with P2 and P4 before filling
this table. [Localisation exporter](../src/p3_xai/export_c11.py)

| Difference (crop − full) | Value | 95% CI | n images | Source |
|---|---|---|---|---|
| Pointing accuracy | TBD | TBD | TBD | TBD: waiting on artifacts/p3/xai/loc_summary_development.json |
| Mean energy-in-box | TBD | TBD | TBD | TBD: waiting on artifacts/p3/xai/loc_summary_development.json |

Sealed (internal-test) localisation for section 12.5: TBD: waiting on
artifacts/p3/xai/loc_<model_id>_internal_test_v1.parquet and P4's C18 table t12_5.

## Grad-CAM review with the guide

The pending review will use 40 development cases with the guide: 20 classified correctly and 20 incorrectly, 10 per cell (true
and false positives, true and false negatives) [docs/p3_gradcam_review.md, section 1]. The seeded rule selects
cases before heatmap inspection and shuffles the display order. The final selection awaits the reviewed
development C12 table. The private review packet records the release, C10, C12, bundle,
selection and per-case input and overlay hashes. The guide’s signed record supplies the
session date, selection method, findings and sign-off.
[Guide review protocol](../docs/p3_gradcam_review.md)

Session date, attendees, the guide's comments and agreed actions: TBD: waiting on the signed minutes in
docs/p3_gradcam_review.md. Summary of findings (attention on lesions vs. outside the lungs, patterns on errors,
any sign of shortcut learning): TBD: waiting on docs/p3_gradcam_review.md sections 3–5.
