# Regional explainability migration - draft for P2/P4/guide review

Status: draft only. This does not amend or lock D19 and contains no measured result.

The original work plan specifies a cropped CLS-based classifier with calibrated probabilities.
P2's later service uses lungs-only full-frame features, a 12x12 regional head and development
logit operating points. The original Grad-CAM protocol cannot be claimed unchanged.

## D19 amendment for review, 18 December 2026

The D19 record still describes the original CLS model. Preserve that history.
Kunal should confirm which commit begins the amended rule and how B4 will check it.
Record the reviewer and the agreed rule in Git before collecting formal results.
Atul previously tried one public image. Treat this as a disclosed feasibility check.
No approval, development outcome or guide acknowledgement is implied here.

1. Use the provider from Atul's commit `2a4f25a`. Explain output 1 of
   `[0, logit]` before calibration or fusion. Each of five seeds selects its
   maximum over 144 regions. Average the five maxima.
2. Use the last RAD-DINO block output. Its patch tokens directly supply the regional
   head. The CLS-only justification for norm1 no longer applies. Remove prefix
   tokens by count, retaining the last 37 by 37 patches for 518 px input and 14 px patches.
3. Give P2 the full 512 by 512 grayscale frame, CLAHE off. P2 masks the lungs once.
   Apply Grad-CAM with ReLU, bilinear resize to 512 by 512 and min-max scaling
   over the full frame. Save float16 values. A constant map yields zeros.
4. Compare the float32 provider with served GPU scores over readable development
   images. Proposed absolute logit tolerance is 0.02 per case, following P2's
   integration test. Report the maximum difference and seed-region disagreements.
   Resolve failed comparisons before interpretation. Review this tolerance in advance.
5. Keep the original seed 0 stratified 10 TB and 10 non-TB development sample.
   Reinitialise all five weight and bias buffers with a fresh PyTorch linear layer
   (768 inputs, 5 outputs, default initialization, seed 0). Repeat with the same
   weights and last-block reset as a secondary check. Compare full-frame pixels.
   Require unrounded mean absolute Spearman correlation below 0.5 for head-only.
   Report signed, absolute, maximum and undefined values. Undefined counts as zero
   under the existing rule. Investigate any constant trained map before sign-off.
6. Require peak reserved memory at most 5.5 GB on the RTX 4050 after one warm-up.
   Keep per-case outputs private. Link aggregate evidence and the reviewed model
   digest in D19. Verify the review, history and guide requirements before lock.

## Proposed reproducible target

- Use the served v2 bundle `artifacts/p2/bundle_v2_regional/` and model
  `radino_regional_g12_max_bin` from [D14](../decisions/p2_model_registry.json).
  Verify the [three hashes](evidence/p3_d19_c01_hashes.json) before use.
  The weighted-sampler head replaces the earlier logit-adjusted head.
  Obtain P4 review of the D19 history boundary and commit the regional rule
  before collecting results. The D18 boundary applies only to D18.
- Prepare the same full512 lungs-only image as `pipeline_v2.lungs_only`; do not apply the
  detector preprocessing. D24 applies to the detector only.
- Reproduce pooling and normalisation. Quantify differences from GPU float16 serving.
- Explain the **mean of each seed's maximum region logit**. This generally differs from the
  maximum of the seed-mean displayed region map. Report any per-seed argmax disagreement.
  Compare each seed's selected cell with the displayed peak from the
  [serving implementation](../src/p2_cls/pipeline_v2.py).
- Use the image logit before optional clinical fusion as the differentiable target.
- Select and document the inspected transformer target layer, token layout and full512 mapping.
  `p3_xai.regional` supplies a differentiable adapter, not validation of that choice.
- Verify actual development-image scores against the served bundle before interpreting a CAM.
- Apply an agreed randomisation sanity rule to the real classifier on 20 seeded development
  images (10 TB/10 non-TB); report signed and absolute correlations and constant-map counts.
- Measure peak VRAM on the RTX 4050. Compare development localisation with all original
  annotations and report n/CIs. Keep the 40-case guide review.

## Reporting/contract boundary

- The v2 PDF is a separate research report format. Its score is a logit; it is not a C14
  calibrated-probability report and does not invent TB/REFER/NOT_TB categories.
- The detector supplies independent lesion evidence and additional-review flags to v2.
  It never changes P2's logits, operating-point flags or fusion coefficients.
- Predicted-box/displayed-cell geometric agreement is explicitly exploratory. It is distinct
  from ground-truth lesion accuracy and P2's published patch/cell overlap experiment.
- Keep R3's original `make_pdf`/`log_case` C14/C15 interfaces for P4's calibrated pipeline.
  Any change to those shared contracts follows the team's actual review process.

Record the agreed target, preprocessing, layer, sanity rule, evidence paths and protocol version
in the reviewed decision record. Resolve conflicting legacy D19 history first; preserve the
existing historical evidence and dates.

`python -m p3_xai.regional --bundle <local-v2-bundle> --bundle-hashes <P2-hashes.json> --data-root <P1-root>`
checks the raw served logit, differentiable target, seed peak values, and exact
per-seed peak-region matches on authorised C01 development images. The hash
JSON maps `bundle.json`, `head.npz`, and `fusion.json` to Atul's delivered
SHA-256 hashes. Run it with the compatible P2 code installed and retain the
per-image report in the approved location. Add `--limit 20` for a trial subset.
The score report is provisional. For sealed export,
`p3_ops.sealed_run --regional-bundle <path>` requires the reviewed regional D19,
guide acknowledgement, and the existing P4 gate. The proposed regional D19 value
names the `model_id` and `target_layer`, sets `target` to
`mean_seed_max_region_logit` and `input_mode` to `full512_lungs_only_clahe_off`,
and records the exact SHA-256 digests for `bundle.json` and `head.npz` under
`bundle_sha256`. The sealed export checks these fields before consuming the token.

Use the same verified release and bundle with `python -m p3_xai.regional
--bundle <bundle> --randomisation` for the seeded development sanity check.
It masks each selected input with the serving code before comparing head and
head-plus-last-block randomisation, and records the bundle hashes. For the
40-case guide review, run `python -m p3_xai.review select --c12 <reviewed-development-table>`
followed by `python -m p3_xai.review render --regional-bundle <bundle>`.
Once regional D19 is locked, `python -m p3_xai.regional --bundle <bundle>
--model-id <approved-model> --export-c11 <output-root>` writes the validated
development C11 table, its heatmaps, and a summary JSON beside the table.
The summary records pointing accuracy, energy-in-box, sample and box counts,
95% intervals using the approved D21 settings, and the table checksum.
