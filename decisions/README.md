# Decisions Registry (D01–D24)

**Steward:** Person 4 (`@tb-p4`)  
**Governance:** Every decision is formally recorded in a versioned JSON file (Schema C16) and must be reviewed with real evidence before locking or evaluating sealed test sets. The legacy locked flags and `c0ffee1` hashes on D01–D05, D08–D12 and D14 were never proof of review; those records are unlocked for re-review, and the gate fails closed until each is reviewed and locked.

---

## Decision Index

Generated from the JSON files by `scripts/p4_decisions_index.py`; `tests/test_p4_decisions_index.py` fails if it drifts. `LOCKED` only repeats the JSON flag: a placeholder `git_sha` or missing evidence still fails the gate.

<!-- BEGIN GENERATED: scripts/p4_decisions_index.py -->
| ID | File | Owner | Title | data_used | locked | git_sha | reviewed_by |
|---|---|---|---|---|---|---|---|
| **D01** | `p1_splits.json` | P1 | Dataset Splits & Stratification | none | unlocked | none | pending |
| **D02** | `p1_dedup_resolution.json` | P1 | Cross-Split Near-Duplicate Resolution | images_only_all_splits | unlocked | none | pending |
| **D03** | `p1_seg_sanity_ranges.json` | P1 | Lung Segmentation Sanity Ranges | development | unlocked | none | pending |
| **D04** | `p1_external_source.json` | P1 | External Cohort Data Sources | none | unlocked | none | pending |
| **D05** | `p1_licences.json` | P1 | Data and Ingest Licences | none | unlocked | `5cf3dd93daae` | pending |
| **D06** | `p2_dedup_tau.json` | P2 | Near-duplicate cosine threshold for the split freeze (handshake H1) | images_only_all_splits | LOCKED | `e0c876598ed7` | p3 |
| **D07** | `p2_quality_rules.json` | P2 | Image-quality rejection rules for the gate (R2 gate, quality half) | development | LOCKED | `91d3e9736ba1` | p3 |
| **D08** | `p2_clahe.json` | P2 | CLAHE Preprocessing On/Off | train, development | LOCKED | `ddc34f85d748` | p3 |
| **D09** | `p2_crop_margin.json` | P2 | Lung Box Crop Margin Selection | train, development | LOCKED | `ddc34f85d748` | p3 |
| **D10** | `p2_training_recipe.json` | P2 | Imbalance Mitigation Recipe | train, development | LOCKED | `91d3e9736ba1` | p3 |
| **D11** | `p2_head.json` | P2 | Primary Classification Head Selection | train, development | LOCKED | `ddc34f85d748` | p3 |
| **D12** | `p2_effnet_baseline.json` | P2 | EfficientNet-B3 Baseline Weights | train, development | LOCKED | `ddc34f85d748` | p3 |
| **D13** | `p2_ood_gate.json` | P2 | kNN OOD gate: threshold rule (R2 gate, OOD half) | train, development | LOCKED | `ddc34f85d748` | p3 |
| **D14** | `p2_model_registry.json` | P2 | Frozen Model Registry Weights | none | LOCKED | `91d3e9736ba1` | p3 |
| **D15** | `p2_licences.json` | P2 | Model licences and pinned revisions (classification side) | none | LOCKED | `e0c876598ed7` | p3 |
| **D16** | `p3_det_input_size.json` | P3 | Detector input size (512 vs 640) | train, development | unlocked | none | pending |
| **D17** | `p3_det_checkpoint.json` | P3 | Detector training length / checkpoint | train, development | unlocked | none | pending |
| **D18** | `p3_det_conf_threshold.json` | P3 | Detector confidence threshold | development | unlocked | none | pending |
| **D19** | `p3_gradcam_config.json` | P3 | Grad-CAM configuration (target layer, reshape rule, target class, crop->512 mapping) | development | unlocked | none | pending |
| **D20** | `p3_licences.json` | P3 | Third-party licences: D-FINE, pytorch-grad-cam, RT-DETRv2 (extension) | none | unlocked | none | pending |
| **D21** | `p4_analysis_plan.json` | P4 | Statistical Analysis Protocol and Governance Plan | none | LOCKED | `3fe5d3973e5e` | p4 |
| **D22** | `p4_temperature.json` | P4 | Temperature Scaling Parameter | development | LOCKED | `91d3e9736ba1` | p3 |
| **D23** | `p4_triage_thresholds.json` | P4 | Triage Decision Thresholds | calibration | unlocked | none | pending |
| **D24** | `p3_detector_preprocessing.json` | P3 | Detector preprocessing at 512 | train, development | LOCKED | `30cb80f88584` | p1 |
<!-- END GENERATED -->
