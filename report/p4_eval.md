# Evaluation Protocol, Statistical Methodology & Challenge Benchmark (Section 12)

> **Development results and external evaluation plan through 2026-12-16.** Sealed internal-test and challenge benchmark results are TBD. Earlier illustrative figures remain in the report history. [Governance review](../docs/p4_governance_review_2026-11-19.md)


**Author:** Person 4 (`@tb-p4`)  
**Artifacts:** `artifacts/p4/tables/`, `decisions/p4_analysis_plan.json`

---

## 1. Statistical Confidence Intervals & Sample Sizes
In compliance with Section 12 governance rules, every reported metric is accompanied by:
1. Exact sample size breakdown: positive cases ($n_{\text{tb}}$) and negative cases ($n_{\text{non\_tb}}$).
2. Two-sided 95% Confidence Intervals:
   - **Wilson Score Interval** for binomial proportions (Sensitivity, Specificity, PPV, NPV, Referral Rate).
   - **Stratified Bootstrap Percentile Interval** ($B = 2,000$ replicates, PCG64, master seed 42 and a derived seed per analysis) for ROC-AUC, ECE and AP@0.50. Paired comparisons resample the same images for both models.

## 2. C01 v1 development results

The detector comparison used 642 development images (60 TB and 582 non-TB) with 99 ground-truth lesion boxes. Both Stage 2 runs completed 35 epochs under D24's locked full-image, CLAHE-off preprocessing. The v1 detector runs without lung masks or crops and does not use D03 segmentation sanity ranges. [D16 comparison](https://github.com/gundatharuntej2006-hue/cv_proj/blob/3c78d931be9c0223a42e1ed7840bdae3e8ff9e51/artifacts/p3/det/select_size/d16_comparison.json)

| Detector result | Development AP50 or difference | 95% CI |
|---|---:|---:|
| 512 px final-epoch EMA | 0.73307 | [0.63938, 0.82576] |
| 640 px final-epoch EMA | 0.72492 | [0.62304, 0.82417] |
| Paired difference (640 minus 512) | −0.00815 | [−0.08647, 0.06532] |
| 512 px best EMA, epoch 24 (zero-based) | 0.75678 | [0.65996, 0.84629] |

D16 selected 512 px using the higher final-epoch point estimate. The paired interval spans zero. D17 selected the checkpoint at epoch 24 using the highest logged development AP50. The private checkpoint SHA-256 is `1f40c31c5e31ea6b6f762032f8b64d5ba6dc69a128772e8d0798172986d5b8ba`. [D17 evidence](https://github.com/gundatharuntej2006-hue/cv_proj/blob/3c78d931be9c0223a42e1ed7840bdae3e8ff9e51/artifacts/p3/det/lock/d17_evidence.json)

On the same development cohort, the weighted sampler achieved mean ROC-AUC **0.94545** across five seeds, compared with **0.93823** for logit-adjusted loss. These are development point estimates. The D22 fit for the rebuilt weighted-sampler head used **T = 0.8231**. Development NLL fell from 0.2289 to 0.2236 and 10-bin ECE fell from 0.1014 to 0.0847. The earlier logit-adjusted head had lower post-scaling development NLL (0.1988) and ECE (0.0531). D10, D14 and D22 are locked in the integrated decision registry. [D10 comparison](https://github.com/gundatharuntej2006-hue/cv_proj/blob/91d3e9736ba15eafb9c2e33d1f373bb9537fbc52/decisions/p2_training_recipe.json) · [D22 fit](https://github.com/gundatharuntej2006-hue/cv_proj/blob/91d3e9736ba15eafb9c2e33d1f373bb9537fbc52/artifacts/p4/calibration/dev_temperature_fit.json)

The exposure re-check found prior P2 model exposure for all 642 development images. The estimates above describe development performance. The exposure reconciliation for sealed evaluation will also carry P4's declaration that image- or case-level access cannot be ruled out for either sealed split. [Development exposure re-check](https://github.com/gundatharuntej2006-hue/cv_proj/blob/91d3e9736ba15eafb9c2e33d1f373bb9537fbc52/artifacts/p2/c01_v1_rerun_ws/exposure_c01.md) · [P4 declaration](../docs/p4_coordination_2026-12-03.md#p4-personal-exposure-declaration-2026-12-11)

PSPNet is part of the served v1 classifier, `radino_regional_g12_max_bin`. At inference, its regional pipeline runs TorchXRayVision PSPNet for each image reaching the classifier and uses the resulting lung mask before extracting regional features. D05 records Apache-2.0 for the weights based on the maintainer's reply in TorchXRayVision issue #205 and the upstream licence. The training data used for the specific checkpoint remain unconfirmed, a provenance limitation tracked under D15. [Classifier pipeline](https://github.com/gundatharuntej2006-hue/cv_proj/blob/91d3e9736ba15eafb9c2e33d1f373bb9537fbc52/src/p2_cls/pipeline_v2.py) · [D05 licence evidence](https://github.com/gundatharuntej2006-hue/cv_proj/blob/c8ff008674789ee06187bd0a0f6a25c9b207c297/docs/p1_licence_evidence_2026-12-14.md)

## 3. Detector threshold and external evaluation

At the locked D18 threshold of 0.011, 28 of 582 development non-TB images had at least one box (4.81%, 95% Wilson CI 3.35%–6.87%), and 60 of 60 TB images had a lesion hit (95% Wilson CI 93.98%–100%). The evaluation used the epoch 24 detector selected under D17. [D18 decision](../decisions/p3_det_conf_threshold.json)

In a separate six-image check on public non-TBX11K radiographs, the team observed 45, 172 and 97 boxes on three images. The lesion-count rule would have moved two of the low-scoring images to REFER. For the D04 external evaluation, report the share of non-TB images with any box, the box-count distribution, and the number of cases moved to REFER by the lesion-count rule. Use the locked settings. The six-image check is qualitative evidence of a limitation.
