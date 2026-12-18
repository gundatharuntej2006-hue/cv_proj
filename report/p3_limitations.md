# Limitations and honest negatives (P3 components)

*Owner: P3. Reviewer: P4.*

- **Few boxed training images.** The detector learns from about 540 TB training images with radiologist boxes,
  out of about 5,940 training images [docs/methodology.md, section 1.2]. Lesion detection is therefore
  data-poor. Model selection on development rests on only about 60 TB images [docs/methodology.md, section 1.2],
  so development CIs are wide.
- **Latent TB.** Only 212 latent and 54 combined active-and-latent images exist in the whole dataset
  [docs/methodology.md, section 1.1 table]. Subtype results for these classes are not reliable and are flagged as
  such [src/p3_det/metrics/detection.py].
- **Detector contingency.** If the chosen detector's development AP50 is below 0.05, D16 is not locked, tuning
  stops and the contingency is raised with P4 [decisions/p3_det_input_size.json, criterion]. The contingency
  means: report the negative result with its CI, disable the link rule, and use Grad-CAM as the main
  localisation evidence. It was not triggered: development AP50 at 512 was 0.733 (95% CI 0.639–0.826; 642
  images, 60 TB, 99 boxes) [decisions/p3_det_input_size.json, value.contingency]. This rule is not written in
  the methodology or README; it was agreed in the P3-06 task.
- **Boxes.** D24 selected the full, uncropped image, so the detector is trained and evaluated on P1's original
  full-image C06 boxes [decisions/p3_detector_preprocessing.json, input_digests]. The earlier gap for boxes lying
  outside the lung crop [docs/p3_contract_notes.md, item 11] does not apply to the locked detector.
- **Many boxes on unfamiliar images.** At the locked threshold 0.011 the detector returned 45, 172 and 97 boxes on
  three of six public non-TBX11K X-rays. The threshold was not retuned [decisions/p3_det_conf_threshold.json,
  limitation]. Lesion counts on images unlike TBX11K should be read with caution.
- **Grad-CAM regions are near-ties.** The regional classifier averages the maximum of five seed heads. On 439 of
  642 development images the seeds select different regions, so the brightest area of the displayed map can differ
  from a region that drove the score. Nine images differed by one seed between the two scoring paths; each was a
  near-tie (gap at most 0.0008) [decisions/p3_gradcam_config.json, value.score_parity].
- **Explanations are not findings.** Localisation agreement is measured against boxes from one radiologist that
  are not exhaustive. High agreement does not prove clinical correctness, and low agreement does not prove error.
- **Sanity check scope.** The pre-registered randomisation check uses the mean absolute Spearman correlation
  [decisions/p3_gradcam_config.json, criterion], because a signed rule would pass an inverted heatmap. It tests
  dependence on the weights, not clinical correctness.
- **Non-determinism.** Runs use a fixed seed, recorded per run, but GPU kernels are not bit-for-bit deterministic,
  so retraining may give slightly different numbers.
- **Latency on our hardware only.** E6 was measured on one laptop (RTX 4050, Ryzen 7 8845HS) with and without its
  GPU; other hardware will differ. The CPU median of 7.16 s is within the 10 s target, but most of it is Grad-CAM
  (3.8 s) and classification (2.3 s) [artifacts/p3/latency/e6/e6_cpu.md].
