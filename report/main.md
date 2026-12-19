# Explainable Tuberculosis Triage from Chest X-Rays with Lesion Localisation

*Assembled by `scripts/p2_49_build_main_report.py` from the section files below; edit the section file, never this one, then rerun the script.*

## Assembly status

| Section | Owner | Source | Status |
|---|---|---|---|
| Abstract, Introduction and Literature Review | P2 | `p2_00_abstract_intro.md` | ready |
| §1–§2 Data, splits and leakage control | P1 | `p1_01_data_and_splits.md` | ready |
| §3 Preprocessing, §5 lung segmentation and ROI (with 12.7) | P1 | `p1_02_preprocessing_and_roi.md` | ready |
| §4 Image-quality and out-of-distribution gate | P2 | `p2_04_gate.md` | ready |
| §5 The final P2 system on the frozen split (C01 v1) | P2 | `p2_05_final_system.md` | ready |
| §6 Classification | P2 | `p2_06_classification.md` | ready |
| Lesion detection (D-FINE) | P3 | `p3_detector.md` | 36 placeholder(s) |
| Explainability (Grad-CAM on RAD-DINO) and the guide review | P3 | `p3_explainability.md` | 20 placeholder(s) |
| Probability Calibration & Temperature Scaling (Section 8, Table 12.2) | P4 | `p4_calibration.md` | 5 placeholder(s) |
| Conformal 3-Way Triage & Detector Link Rule (Section 9, Table 12.3) | P4 | `p4_triage.md` | 8 placeholder(s) |
| §11 Worklist and dashboard, §15 user interface, usability and scope honesty | P1 | `p1_03_dashboard_and_usability.md` | ready |
| Operations: report PDF, prediction log and latency (E6) | P3 | `p3_operations.md` | 1 placeholder(s) |
| Evaluation Protocol, Statistical Methodology & Challenge Benchmark (Section 12) | P4 | `p4_eval.md` | 1 placeholder(s) |
| External Validation Protocol (Section 13, Table 13) | P4 | `p4_external.md` | 7 placeholder(s) |
| Comparative Experiments Summary (Section 14, Table 14) | P4 | `p4_comparisons.md` | ready |
| §17 Research comparison, and §14 comparative-experiment summary | P2 | `p2_17_research_comparison.md` | ready |
| Limitations and honest negatives (P3 components) | P3 | `p3_limitations.md` | ready |
| Limitations, Scope Honesty & Governance Audit (Section 21) | P4 | `p4_limitations.md` | 3 placeholder(s) |
| Conclusion | P2 | `p2_99_conclusion.md` | ready |

<!-- source: report/p2_00_abstract_intro.md -->

## Abstract, Introduction and Literature Review

> **Final numbers:** §5 (`p2_05_final_system.md`) has the served model and every locked P2 decision on the frozen split C01 v1. The provisional-split figures in this section are kept as the research history; where they disagree with §5, §5 is current.

*Owner: Person 2 (assigned §abstract, §introduction, §literature, §conclusion). Numbers are
provisional pending the frozen split; every figure cites an artifact.*

---

### Abstract

Tuberculosis remains one of the leading infectious causes of death, and chest radiography is
the primary triage tool in the settings where it is most prevalent. We built an explainable
screening system — a quality and out-of-distribution gate, a classifier, lesion localisation,
calibrated three-way triage, and a reviewing dashboard — and then spent most of our effort
asking whether its headline number meant anything.

On TBX11K, the largest public tuberculosis benchmark, a frozen RAD-DINO backbone with a
linear probe reaches **AUC 0.9949**. We show this figure is inflated: the same model predicts
tuberculosis at **0.9094 from the outer 12% of the image**, a region containing no lung
tissue, and is unaffected by horizontally flipping an anatomically asymmetric organ. That
shortcut is specific to the benchmark — across four independent sites it falls to 0.52–0.62 —
and a lungs-only model carries the external result instead, which is the evidence that the
external numbers reflect pathology.

Those external numbers, however, are not interchangeable. On curated case-control sets of the
kind conventionally used for external validation we reach 0.9382 (Shenzhen, China), 0.8183
(Montgomery, USA) and 0.7932 (DA/DB, India). On a **screening cohort** of 2,708[^cohort]
participants with an Xpert Ultra reference standard we reach **0.6151**, against **0.7827**
for a certified commercial system scored on identical images. At 90% specificity we detect
12% of cases where it detects 45%. The failure traces to the negative class: our model
assigns a median score of 0.886 to screening-cohort negatives, because a benchmark with
curated controls does not prepare a model for a population in which most chests are abnormal.
A nearest-neighbour out-of-distribution gate does not detect the problem, passing 99.2% of
the cohort on which the system fails.

> **Configuration note.** The five figures above are one internally consistent
> configuration: full-image input, global pooling, **all negatives** (healthy + sick_non_tb).
> Under the configuration later adopted — lungs-only masking, **healthy-only negatives**,
> regional 12×12 max-pooling — the curated sites rise substantially (Shenzhen 0.9690,
> Montgomery 0.9690, DA 0.9755, DB 0.9497) while the screening cohort reaches only **0.7242**
> (Vietnam REPORT, n = 1,356, 141 TB). **The ladder is steeper under the newer configuration,
> not shallower**, so the argument of this paper is unaffected. Most of the DA/DB movement is
> the change of training negatives rather than the pooling: refitting with all negatives
> reproduces the original 0.7791 exactly, and healthy-only negatives alone move that cohort
> by about +0.138. Healthy-only negatives make a curated case-control task easier without
> representing the negatives a screening clinic sends. Per-cohort figures, intervals and
> provenance: `docs/p2_external_validation.md` and
> `artifacts/dadb_focal_pooling_20261021_0905/`.

We report the engineering as specified and working — the gate rejects 100% of non-chest and
lateral inputs at a 0.2% false-flag cost, the runtime reproduces exported scores, and
held-out evaluation is enforced by a one-shot sealing procedure — but we do not claim the
system is deployable. Our contribution is the measurement: a single external AUC is not
evidence of deployability, and three cheap additions to the standard protocol distinguish the
cases.

---

### 1. Introduction

#### 1.1 The problem

Tuberculosis killed roughly 1.25 million people in 2023 and remains the leading cause of
death from a single infectious agent outside pandemic years. Case-finding is the bottleneck:
a substantial fraction of cases are never diagnosed, and the WHO recommends chest radiography
as a triage test ahead of confirmatory molecular testing precisely because radiography is
cheap, fast and widely available while Xpert cartridges and laboratory capacity are not.

That makes automated chest-radiograph triage an attractive target, and the literature
reflects it. Reported performance on public benchmarks is high enough that the task can look
solved. The question this project set out to answer is whether it is.

#### 1.2 What we built

A four-person system, of which this report section covers the whole:

- **Data, splits and leakage control** (Person 1) — standardised images, lung regions,
  patient-level splits, duplicate control.
- **Quality and out-of-distribution gate, and classification** (Person 2) — reject what
  cannot be assessed; classify what can.
- **Lesion localisation and explainability** (Person 3) — bounding boxes and heatmaps, so a
  reviewer sees why.
- **Calibration, triage and evaluation protocol** (Person 4) — calibrated probabilities,
  a three-way TB / REFER / NOT-TB decision, and the evaluation discipline.

The design commitments that shaped the work were made early and held: a **frozen** backbone,
so that every experiment is cheap and exactly reproducible on a 6 GB laptop; a **gate that
abstains** rather than guesses; and **held-out data read exactly once**, enforced in code
rather than promised in prose.

#### 1.3 What we found, and why the report is shaped this way

The system works as specified. It also reaches 0.9949 on the benchmark, and most of this
report is about why we do not lead with that number.

Three findings, in increasing order of importance:

**The headline figure is partly an artifact.** Masking experiments show the classifier
predicts tuberculosis at 0.9094 from the image border alone. We trace this to the benchmark's
construction — cases and controls were collected as separate groups, so acquisition
correlates with the label — and we show it does not survive a change of hospital.

**The out-of-distribution gate was mis-thresholded, and its guarantee is narrower than
believed.** A conformal threshold used as a target rather than a bound was discarding 9.67%
of sick patients for no detection benefit. More fundamentally, distance-based gating detects
whether images *look* unfamiliar, not whether the task has changed.

**Benchmark performance does not predict screening performance.** Moving from the benchmark
to curated external sets to a screening cohort, AUC falls 0.9949 → 0.94–0.79 →
0.6151, while a commercial system reaches 0.7827 on the same patients. This is the project's
central result and it is a negative one.

We report it this way deliberately. A student project that reports 0.99 and stops has
produced a number; one that finds out why the number is wrong has produced a finding. The
second is more useful, and it is also more honest about what would happen if anyone installed
this system in a clinic.

#### 1.4 Scope and limitations of the claim

We do not claim a deployable tuberculosis screening tool, and nothing in this report should
be read as clinical validation. We claim: a working, reproducible pipeline; a quantified
account of what its benchmark performance is made of; and measurements that the evaluation
protocol standard in this area would not have surfaced.

---

### 2. Literature review

#### 2.1 Automated tuberculosis detection from chest radiographs

Computer-aided tuberculosis detection predates deep learning, but the modern line begins with
the release of the two NLM collections — **Shenzhen** (662 images) and **Montgomery** (138) —
by Jaeger et al., which for a decade were the de facto benchmark. Their size is their
limitation: 394 cases between them cannot support a confidence interval tight enough to
separate competing methods, and both are curated case-control collections rather than
consecutive cohorts.

**TBX11K** (Liu et al., CVPR 2020; extended in TPAMI) changed the scale of the field: 11,200
radiographs from Chinese hospitals with **culture-confirmed** labels, one image per
individual, and — unusually — *lesion bounding boxes* and a dedicated 5,000-image
sick-but-not-tuberculous class. The accompanying **SymFormer** architecture, which exploits
the bilateral symmetry of the thorax and performs classification and detection jointly,
reports 99.1% AUC with 92.1% sensitivity at 96.7% specificity, and remains the state of the
art.

Two properties of TBX11K deserve more attention than they receive. Its sick-non-TB class is
genuinely valuable: most public tuberculosis datasets are assembled by attaching a
tuberculosis folder to a set of healthy normals from an unrelated source, which permits a
model to score highly by recognising the acquisition pipeline. We confirm the value
empirically — swapping healthy for sick controls costs our model only 0.0139, against
published drops of 0.075–0.306 elsewhere. Conversely, its *distributed archive* contains
properties that affect reproducibility and are not documented: we find 158 near-duplicate
pairs spanning the official split boundaries, 576 images from external datasets reachable
through one of the two shipped list files, and 400 of the 3,302 held-out test images being
copies of publicly labelled radiographs.

#### 2.2 Foundation models for radiology

The dominant recent approach is transfer from a large pretrained backbone. **RAD-DINO**
(Pérez-García et al.) applies DINOv2 self-supervision to chest radiographs alone, without
paired text, and reports that image-only pretraining matches or beats language-supervised
alternatives on segmentation and classification. **TorchXRayVision** packages conventional
supervised DenseNet models trained across several hundred thousand labelled radiographs.

We compare the two directly. With an identical linear head, identical seeds, and byte-identical
inputs, RAD-DINO reaches 0.9949 against 0.9539 for a DenseNet-121 (ΔAUC +0.0409, CI excluding
zero), and an off-the-shelf zero-shot baseline reaches 0.8026. The backbone choice is, on this
benchmark, the only pipeline decision that measurably matters — crop margin, k in the OOD
gate, and binary-versus-three-class heads make no measurable difference.

#### 2.3 Shortcut learning in medical imaging

The concern that medical imaging models exploit non-pathological correlates is
well-established. Models have been shown to infer scanner, hospital and even patient
demographics from radiographs, and to use those signals when they correlate with the label.
Zech et al. demonstrated the canonical case, where pneumonia classifiers partly learned the
portable-scanner marker.

What is less established is a cheap protocol for *detecting* the problem in a given result.
Our region-ablation measurement (§3 of the methodology) is deliberately simple — mask the
anatomy, re-run the same head — and the key addition is to evaluate the ablation *externally*,
which separates a dataset-specific shortcut from a genuine extra-anatomical signal. A recent
audit of medical vision-language models reports the complementary finding from the
control-group side: substituting sick for healthy controls dropped AUROC by 0.075–0.306 across
every model tested, and one supervised model fell from 0.999 internally to 0.629 externally.

#### 2.4 Out-of-distribution detection and its limits

Nearest-neighbour distance in a learned embedding space is a standard and effective
out-of-distribution detector, often combined with conformal prediction to give a
distribution-free bound on the false-flag rate. Our gate follows this design, and on the task
it was built for it works: 100% of non-chest and lateral-view inputs rejected at a 0.2%
in-distribution false-flag cost.

Its limits are the more interesting result, and both are, we believe, general. First,
conformal calibration bounds the false-flag rate but does not *choose* a good threshold: used
as a target it places the threshold at the 95th percentile of in-distribution scores and
therefore produces a 5% rejection rate whether or not any alien input lies nearby. Second,
and more fundamentally, appearance distance does not detect task shift — our screening cohort
sits at the same measured distance as a site where we score 0.9382, and we score 0.6151 on it.

#### 2.5 The evaluation gap

The literature contains a recognised gap between retrospective benchmark performance and
prospective screening performance, and the WHO's own evaluations of commercial CAD products
report figures in the 0.75–0.90 range on screening populations — well below benchmark
numbers. Our work connects the two ends with a single frozen model measured along the whole
ladder, including against a commercial product on identical images, which to our knowledge
has not been reported for an academic system.

---

*Section sources: `docs/p2_shortcut_probe.md`, `p2_shortcut_does_not_transfer.md`,
`p2_vietnam_result.md`, `p2_external_validation.md`, `p2_control_group.md`,
`p2_backbone_baseline.md`, `p2_ood_threshold_is_miscalibrated.md`,
`p2_tbx11k_composition_corrected.md`, `p2_duplicate_finding.md`. Citations to be formalised
at assembly; claims attributed to published work above are from the TBX11K/SymFormer papers,
the RAD-DINO paper, TorchXRayVision, Jaeger et al. on the NLM sets, Zech et al. on shortcut
learning, and the 2026 VLM audit — exact references to be inserted in §references.*

[^cohort]: The screening cohort is the test library released as Dryad
    [10.5061/dryad.5tb2rbpcv](https://doi.org/10.5061/dryad.5tb2rbpcv) and, on the
    evidence recorded in `docs/p2_vietnam_result.md`, the dataset analysed in Codlin AJ,
    Vo LNQ, Dao TP, Forse RJ, Dang HTM, Nguyen LH, Nguyen HB, Dinh LV, Sidney Annerstedt K,
    Lundin J, Lönnroth K, "Comparison of different Lunit INSIGHT CXR software versions when
    reading chest radiographs for tuberculosis," *PLOS Digital Health* 2025;4(4):e0000813,
    [doi:10.1371/journal.pdig.0000813](https://doi.org/10.1371/journal.pdig.0000813).
    Identified by statistical reproduction rather than patient-ID matching. The Lunit
    comparator scores quoted throughout are that paper's published comparator. Enrolment
    was risk-based mobilisation ahead of 127 mobile screening events, not unselected
    consecutive enrolment.


<!-- source: report/p1_01_data_and_splits.md -->

## §1–§2 Data, splits and leakage control

*Owner: Person 1 (Tharun). Reviewer: Person 2 (P1-16). Every number below is taken from the decision
record or artifact named next to it. Image IDs are never listed; the files that hold them stay on the P1
machine, and only their SHA-256 values are committed.*

### 1.1 Datasets

| Dataset | Role | Images used | Source of the figure |
|---|---|---|---|
| TBX11K (official train + val) | train, development, calibration, internal test | 8,400 of 11,200 | `artifacts/p1/c01_v0_validation.json` (`n_rows`), `docs/p1_datasets.md` §2 |
| TBX11K official test | challenge test (labels withheld; scored by P4-13) | not held by P1 | `docs/p1_datasets.md` §2 |
| Shenzhen (NLM) | external test (sealed) | 662 (326 normal, 336 TB) | D04 `decisions/p1_external_source.json` |
| Montgomery (NLM) | external test (sealed) | 138 (80 normal, 58 TB) | D04 |

**TBX11K labels.** The TB category comes from the radiologist box annotations (active, latent, or both);
`healthy` and `sick_non_tb` come from the folder. Across the 8,400 images: healthy 3,800, sick but not TB
3,800, active TB 630, latent TB 139, active and latent 30, and one TB image with no box (`uncertain`),
which is withheld (`artifacts/p1/c01_v0_validation.json`, `source_categories`, `unboxed_tb_policy`).

**One X-ray per individual.** TBX11K and the NLM sets are distributed as one image per file with no
patient identifier, so patient-level grouping is not possible from the data. Near-duplicate images,
which is how a repeated patient would show up, are handled in §2.3.

**External cohorts.** C02 (`data/splits/external_v1.csv`, SHA-256 `3f2c51db…be4aa1`, 800 rows) was built
from file names and PNG headers only; no pixels were decoded (D04). The counts equal those in the 2014
paper (D04 `counts_match_paper_2014: true`). On 2026-12-18 all 800 files were present on the P1 machine and
matched the download checksum list (`docs/p1_external_readiness.md`). They are **not untouched**: the
lungs-only masking choice was informed by them and a rejected experiment (R19) used them as training rows,
so their results are exploratory (D04 `exposure`).

**Licences (D05, `decisions/p1_licences.json`).** TBX11K's sources disagree (project page CC BY 4.0;
annotation files CC BY-NC-SA 2.0), so the stricter CC BY-NC-SA reading is applied to everything derived
from it: non-commercial, attribution, share-alike. The NLM sets carry no named licence; their terms ask
for attribution and no sharing outside the research group. The TorchXRayVision PSPNet lung segmenter is
Apache-2.0 (maintainer's answer, issue #205, 2026-12-10); which data trained that checkpoint is not
confirmed and is a stated limitation.

### 2.1 Split design (D01)

Preregistered 2026-09-21 and locked 2026-12-15 (`decisions/p1_splits.json`):

- fixed seed **20260921**, stratified by the 5 source categories;
- **development** = 10% of official train; official **val** halved into **calibration** and
  **internal test**; the official test set is the **challenge test**;
- every image is in exactly one split (`artifacts/p1/c01_v1_report.json`, checks).

| Split | C01 v0 images (TB) | C01 v1 images | Source |
|---|---|---|---|
| train | 5,940 (539) | 5,940 | v0: `artifacts/p1/c01_v0_validation.json`; v1: D01 |
| development | 660 (60) | 642 | same |
| calibration | 900 (100) | 869 (97 TB) | v1 TB count: D23 calibration metrics (`n_tb`) |
| internal test | 900 (100) | 872 | same |
| excluded (near-duplicate) | — | 77 | D01, D02 |
| **total** | **8,400** | **8,400** | |

C01 v1 (`data/splits/tbx11k_splits_v1.csv`, SHA-256 `05b67b4d…8d7c`) keeps the v0 assignment exactly:
the only change is that 77 images became `excluded_duplicate`; **no image moved between splits**
(D01 `changes_from_v0`: 77 changes, 0 moved). The classifier and detector were trained on the train +
development cut of that file (SHA-256 `66506f59…7fbf`), which is the same split, not a different one (D01
note).

### 2.2 What each split may be used for

Only **train** and **development** are read during model building. **Calibration** is read once, for the
conformal triage thresholds (D23, P4), using the temperature fitted on development (D22); the P1 machine
ran that scoring and only aggregate files left it. **Internal test**, **challenge test** and **external test** are sealed: reading their pixels
needs a single-use P4 gate token (`src/tbcore/guard.py`). For the external cohorts the 512×512 store is
built inside that sealed window by `p1_data.external_store`, which refuses without the token and leaves
it for the scorer to spend (`docs/p1_external_readiness.md`).

### 2.3 Near-duplicate control (D02)

P2's image-embedding search (C17 v1, cosine ≥ τ = 0.95, D06) found **160** candidate pairs: **72** across
splits and **88** within a split (D02, `decisions/p1_dedup_resolution.json`). D06 preregistered τ = 0.98
with a rule to lower it to 0.95 if the band [0.95, 0.98) added 150 or fewer cross-split pairs; it added 4
(68 → 72), so τ was locked at 0.95 (`decisions/p2_dedup_tau.json` `sweep_result`). The 0.98 in D02's
preregistered criterion predates that lock; the 72 cross-split pairs are the 0.95 count.

The preregistered rule was to review every pair visually and remove the duplicate from the later split
(train → development → calibration → internal test). **Deviation, stated:** on 2026-12-11 all four members
agreed to build C01 v1 without waiting for the visual review. Every pair touching development, calibration
or internal test was therefore treated as a duplicate by rule, and the image in the later split was
excluded: **77 exclusions, 0 visually reviewed** (D02). The 77 is an upper bound on true duplicates; the
cost is a smaller evaluation set. The **83** pairs that lie wholly inside train stay pending for a later
C01 v1.1, which may change train rows only (D02, `artifacts/p1/c01_v1_report.json` `verdict_counts`).

The candidate search read images from all splits but no labels or outcomes (D02
`data_used: images_only_all_splits`).

### 2.4 Reproducibility

The C01 v1 build ran the validation-first publisher (`src/p1_data/c01_v1.py`): same columns and image order
as v0, unique IDs, every check passing (`artifacts/p1/c01_v1_report.json`, `all_pass: true`). The release
`tbx11k-r1` was verified on 2026-12-11 (`artifacts/p1/tbx11k-r1_verify.json`, `all_pass: true`). The build
report records `git_worktree_dirty: true` because a one-line script fix was applied locally before the
run; the same fix is commit `497294e` (D01 note).


<!-- source: report/p1_02_preprocessing_and_roi.md -->

## §3 Preprocessing, §5 lung segmentation and ROI (with 12.7)

*Owner: Person 1 (Tharun). Reviewer: Person 2 (P1-16). Code paths and records are named next to each claim.*

### 3.1 One standardisation for every image

Every image, whether stored in advance (TBX11K), built in the sealed window (Shenzhen, Montgomery) or uploaded
to the dashboard, goes through the same function, `p1_data.ingest.standardise` (R1):

1. **Decode.** PNG/JPEG via Pillow (EXIF orientation applied; 16-bit and float images rescaled to 8 bit).
   DICOM via pydicom: modality LUT, then the VOI LUT or window when the file has one, then scaling to
   8 bit; `MONOCHROME1` is inverted so bone is always bright (`src/p1_data/ingest.py`).
2. **Anonymise DICOM first.** Identity-bearing elements (patient name, ID, birth date, institution,
   physicians, accession number and others, plus every person-name element anywhere in the file) are
   deleted *before* any pixel handling, so nothing can leak into an error or a log. The count removed is
   recorded (`phi_tags_removed`).
3. **Greyscale, 512×512.** One channel, bilinear resize to 512×512, `uint8`.
4. **Never raise.** A zero-byte, truncated, wrong-extension or undecodable file returns `UNREADABLE` with a
   short error code that contains no path, tag value or decoder message. The dashboard shows it as an
   unreadable case and the batch continues.

The stored PNGs contain only the IHDR, IDAT and IEND chunks, so no metadata can travel with them
(`src/p1_data/store.py`, `ALLOWED_PNG_CHUNKS`).

**CLAHE.** Both decisions that could use it chose it off: D08 (`decisions/p2_clahe.json`,
`clahe: false`) for the classifier and D24 (`decisions/p3_detector_preprocessing.json`, `clahe: false`)
for the detector. The CLAHE store variant exists in code (`p1_data.store`, clip 2.0, 8×8 tiles) but is not
used in v1.

### 3.2 The image store (C04)

The TBX11K store holds one 512×512 PNG for every C01 row except the 77 excluded duplicates. The C04 v0
store covered all 8,400 train + val images with every validation check passing
(`artifacts/p1/c04_v0_validation.json`); the v1 store used for training is pinned by its digest
`f58e9bc7…` in D24 (`decisions/p3_detector_preprocessing.json`, `input_digests.c04`). Re-standardising
every source reproduced the stored bytes exactly (`artifacts/p1/c04_v0_validation.json`, check
"deterministic rerun"), and each manifest row carries the SHA-256 of its source file and of its PNG
(`docs/p1_c04_schema_draft.md`).

The external rows (Shenzhen, Montgomery) are written to a separate manifest only during the sealed run,
under the P4 `external_test` token (§2.2, `docs/p1_external_readiness.md`).

### 5.1 Lung segmentation and ROI in v1

The work plan had P1 build lung masks (C05), sanity-check them (D03) and crop to the lung box at a
development-chosen margin (C06 crop rows). **None of that is used in v1**, for two recorded reasons:

- the lung-crop arms were dropped on 2026-12-11 while the PSPNet weights licence was still open, so C01 v1
  and its release were built without masks (`-NoCrop`; D01 `build.command`);
- D24 then locked **full images with no crop margin** for the detector (`margin: null`), and the served
  classifier uses full images too (§P2 5.1).

D03 records this as `status: not_used_in_v1` with `data_used: none`, and states that if masks are used
later the sanity ranges must be computed on development by the preregistered rule and locked before any
consumer runs (`decisions/p1_seg_sanity_ranges.json`). The earlier placeholder ranges were never computed
from data and were removed.

Lung segmentation does still run inside the classifier: P2's lungs-only masking applies the TorchXRayVision
PSPNet before the regional embedding (§P2 5.1 step 3, `src/p2_cls/pipeline_v2.py`). That is P2's model
input, not the P1 crop, and it is not cropped: pixels outside the lungs are set to the image mean.

### 12.7 Sanity-check failure rate

Not reported for v1: no P1 crop or sanity check is applied, so there is no failure to count (D03). For
P2's lungs-only masking, the D23 calibration scoring run on the P1 machine recorded **869 of 869**
calibration images masked by the segmenter, none falling back to an empty mask (aggregate from the run's
private record; mask source counts only). Whether this figure belongs in table 12.7 is P4's call.


<!-- source: report/p2_04_gate.md -->

## §4 Image-quality and out-of-distribution gate

> **Final numbers:** §5 (`p2_05_final_system.md`) has the served model and every locked P2 decision on the frozen split C01 v1. The provisional-split figures in this section are kept as the research history; where they disagree with §5, §5 is current.

*Owner: Person 2. Every number cites its artifact. All results below are on the
**provisional** split (Person 1's C01 pending) and on the **development** split only; the
held-out `internal_test` split has not been read — see §12 and
`docs/p2_sealed_scoring.md`.*

### 4.1 Why a gate at all

A screening model given a photograph, a lateral film or a blank scan will still return a
probability, and that probability will look exactly like a real one. The gate exists so that
the system can say "I cannot assess this" instead. Its contract (C09) is deliberately narrow:
it either passes an image to the classifier, or rejects it with a reason and **no
probability at all**. A rejection means *send this to a human*, never *this patient does not
have TB*.

That property is enforced in code rather than documented: `p2_cls.pipeline` returns
`analysis: None` for every rejected case, the HTTP layer asserts it a second time before
responding, and both are tested (`tests/p2_serve/test_app.py`,
`tests/p2_cls/test_pipeline.py`).

### 4.2 Quality rules (D07)

Four rejection reasons, and only these four, may ever be emitted: `blank`,
`under_exposed`, `over_exposed`, `heavily_cropped`. The vocabulary is closed and the gate
filters against it rather than trusting its own rules, so a rule added later cannot leak a
fifth value into downstream parquet files (`tests/p2_gate/test_gate.py`).

The thresholds were **derived, not guessed**. A synthetic degradation sweep applies each
failure mode at increasing severity to real development images, and each threshold is placed
at the midpoint of the gap between the clean and degraded score distributions
(`p2_gate.quality.gap_midpoint`):

| reason | rule | threshold |
|---|---|---|
| `blank` | pixel std | < 0.020 |
| `under_exposed` | mean intensity | < 0.120 |
| `over_exposed` | mean intensity, or saturated fraction | > 0.880, or > 0.500 |
| `heavily_cropped` | shorter side, or aspect ratio | < 256 px, or > 1.600 |

Rejection rate on the development split is well inside the ≤ 1% acceptance criterion.

### 4.3 OOD score (D13)

The score is the mean cosine distance from an image's RAD-DINO embedding to its *k* nearest
neighbours in a bank of 4,000 unaugmented training embeddings. It is threshold-free and
monotone, so it can be recalibrated without retraining anything.

**Choice of *k*: it does not matter, and the report should say so.** Separability against
the held-out alien pools (246 non-medical images, 500 CheXpert laterals) is **AUROC 1.0000
for every *k* from 1 to 20 — a spread of 0.0000**. The false-flag rate at full alien
detection is 0.33% of sick frontals and 0.00% of TB cases at every *k*. All *k* does is move
where the threshold sits (0.719 at *k* = 1 to 0.774 at *k* = 20).

| *k* | alien AUROC | threshold at 100% catch | sick_non_tb false flags | TB false flags |
|---|---|---|---|---|
| 1 | 1.0000 | 0.7190 | 0.33% | 0.00% |
| 3 | 1.0000 | 0.7373 | 0.33% | 0.00% |
| **5** | 1.0000 | 0.7449 | 0.33% | 0.00% |
| 10 | 1.0000 | 0.7577 | 0.33% | 0.00% |
| 20 | 1.0000 | 0.7741 | 0.33% | 0.00% |

*k* = 5 is retained as pre-registered, but the honest statement is that **the ablation found
no effect**: these alien pools are too easy to discriminate between values of *k*. Reporting
*k* = 5 as "selected" would imply a measurement that did not happen. Source:
`artifacts/p2/dryrun/section14_ablations.json`.

### 4.4 Threshold selection, and a correction (D13 amendment)

The methodology originally set the threshold conformally at α = 0.05 on development. That
was measured and **replaced**, because it was discarding patients for no benefit.

The conformal procedure places the threshold at the 95th percentile of in-distribution
scores, so it *produces* a 5% false-flag rate by construction, whether or not any alien
input lies near that boundary — and none does. Measured at the conformal threshold (0.5746),
the gate rejected **9.67% of sick_non_tb and 3.39% of TB development cases**, while alien
detection was already saturated at 100% far above it:

| threshold | non-medical caught | laterals caught | sick_non_tb rejected | TB rejected |
|---|---|---|---|---|
| 0.5746 (conformal) | 100% | 100% | 9.67% | 3.39% |
| 0.65 | 100% | 100% | 3.00% | 1.69% |
| **0.70 (adopted)** | **100%** | **100%** | **1.00%** | **0.00%** |
| 0.75 | 100% | 99.8% | 0.33% | 0.00% |

The rule is now: **the largest threshold that still rejects 100% of every known alien pool,
less a safety margin**, with the achieved per-class false-flag rate reported. The margin
matters because both alien pools here are easy (a photograph, a lateral film) and a
deployment will meet stranger inputs.

This correction was found by chance — a real TB image, served through the inference API, came
back rejected. The per-class false-flag table in §4.5 is what makes such a failure visible,
and it is reported for that reason.

**Why this was easy to miss.** A rejected case carries no probability, so it is absent from
sensitivity, specificity and AUC alike: those metrics are computed over the survivors. A
gate that preferentially discards abnormal images therefore *improves* every headline number
while removing the patients the screen exists to find. Source:
`docs/p2_ood_threshold_is_miscalibrated.md`, `artifacts/p2/dryrun/ood_class_bias.json`.

### 4.5 False-flag rate by class

At the adopted threshold the gate must not single out any class. Measured
(`artifacts/p2/dryrun/ood_class_bias.json`, re-run at 0.70):

- TB cases: **0.00%** (0 of 59 on development — the 95% upper bound is about 6%, not zero)
- sick_non_tb: 1.00%
- healthy: 0.00%

At the previous threshold the gate was *not* biased against TB specifically (3.39% versus
5.00% for non-TB, indistinguishable) but was strongly biased along healthy-versus-abnormal,
rejecting diseased lungs roughly twelve times as often as healthy ones. The mechanism is
simply that healthy chest X-rays form a tight cluster and disease moves an image away from
its neighbours: the OOD score is partly an abnormality score, which is why the threshold must
be set from the alien side and not from the in-distribution tail.

### 4.6 Abstention: when the gate refuses to judge

The conformal threshold does not exist when the calibration set is smaller than
1/α − 1 images (9 at α = 0.10, 19 at α = 0.05). `p2_gate.ood.fit_threshold` returns
**None** in that case and the gate then **flags nothing** — it does not fall back to a guess
and it does not reject everything. Every response carries `ood_abstained` so the state is
visible rather than silent (`tests/p2_gate/test_gate.py`).

This matters because of §4.7: at a new site the honest state really is "not calibrated
here yet", and a gate that responded by rejecting every case would be useless in exactly the
situation it was built for.

### 4.7 What the gate cannot do: cross-site transfer

**The threshold does not transfer between sites, and this is the single most important
limitation of the gate.** Calibrated on TBX11K and applied unchanged to a different
hospital's normal chest X-rays, it rejects **98.7%** of them. TBX11K images sit at a *k* = 5
distance of 0.358 from each other; the new site's images sit at 0.779
(`docs/p2_ood_gate_finding.md`).

The *score* transfers even though the threshold does not — it separates the two sites at
AUROC 0.9837 — so the gate is recoverable: about **25 images from the new site** are enough
to re-fit the threshold conformally.

Three candidate fixes were tested and **all three failed**: mean-removal (the site offset is
rank-1 and TB-orthogonal), whitening, and cropping to the lung field (site separability
0.9986 → 0.9987, unchanged). The site signature is therefore not a peripheral artifact of
borders, collimation or burned-in markers — it survives cropping to pure lung tissue, so it
lies in how the scanner renders the tissue itself (`docs/p2_does_lung_cropping_help.md`).

It is also **not a property of RAD-DINO**. A conventional supervised CXR CNN
(TorchXRayVision DenseNet-121) separates the same two sites at AUROC 0.9998, and in relative
terms *worse* — 5.60× versus 2.17× — so changing the representation does not help
(`docs/p2_backbone_baseline.md`). Per-site calibration is a property of the task, not a
defect of this implementation.

### 12.6 Narrative: what the gate contributes, honestly

The gate does two of the three jobs asked of it. It reliably rejects inputs that are not
frontal chest X-rays — 100% of photographs and 100% of lateral films, with a measured cost
of 1% of sick frontals and no TB cases — and it refuses to guess when it cannot calibrate.

It does **not** provide a deployable out-of-distribution guarantee at a new site, and the
report should not claim that it does. Anyone installing this system at a new hospital must
collect roughly 25 local normal chest X-rays and re-fit the threshold before the gate means
anything; until then it should abstain, which it will.

The most useful finding here is the negative one, and it generalises beyond this project: a
nearest-neighbour OOD gate on a single public dataset measures *that dataset*, not
"chest X-ray-ness". Three natural corrections and a second backbone all left the effect
untouched. Any paper reporting a kNN OOD gate calibrated on one source and not tested on a
second should be read with that in mind.


<!-- source: report/p2_05_final_system.md -->

## §5 The final P2 system on the frozen split (C01 v1)

*Owner: Person 2. This section supersedes the provisional-split numbers in §4, §6, §17 and
the abstract wherever they disagree. Every figure here is on the frozen split C01 v1
(SHA-256 `66506f59…7fbf`) and comes from a locked decision record or the artifact it
cites. Only train and development were read. The internal test result comes from the
sealed run (§P4), which has not been done yet.*

### 5.1 What is served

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

### 5.2 Locked P2 decisions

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

### 5.3 Development results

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

### 5.4 Out-of-distribution gate on C01 v1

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

### 5.5 Why the served model is not the best-scoring one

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

### 5.6 Limitations to report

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


<!-- source: report/p2_06_classification.md -->

## §6 Classification

> **Final numbers:** §5 (`p2_05_final_system.md`) has the served model and every locked P2 decision on the frozen split C01 v1. The provisional-split figures in this section are kept as the research history; where they disagree with §5, §5 is current.

*Owner: Person 2. Every number cites its artifact. All results are on the **provisional**
split (Person 1's C01 pending) and the **development** split; `internal_test` has not been
read — see §12 and `docs/p2_sealed_scoring.md`.*

### 6.1 Architecture

A **frozen** RAD-DINO backbone with a **linear head** on the pooled embedding.

- Backbone: `microsoft/rad-dino`, revision `110cbc18d5133582e320b43d53bf5c44e410c936`,
  MIT licence, ViT-B/14 at 518 px → 1,370 tokens, 768-dimensional pooled output (D15).
- Head: `Linear(768 → 2)`, trained on L2-normalised embeddings.
- Nothing in the backbone is trained. Embeddings are extracted once per preprocessing
  variant and cached, so a head trains in seconds and five seeds cost minutes.

Freezing was not a compromise forced by the 6 GB laptop — it was verified as sufficient at
the start (P2-01: embedding peak 0.67 GB at batch 16; the Grad-CAM forward-plus-backward path
peaks at 0.84 GB, against a 5.5 GB budget; `docs/p2_vram_feasibility.md`). It also makes
every downstream experiment cheap and exactly reproducible, which is why ten preprocessing
variants and five seeds each were affordable at all.

### 6.2 Class imbalance (D10)

Exactly two methods are permitted, and the training config *raises* on anything else rather
than silently accepting it (`p2_cls.heads.TrainConfig.__post_init__`): a weighted sampler,
or logit-adjusted loss (Menon et al.). The reported models use **logit-adjusted loss**.
Training length is set by early stopping on development, never by a fixed epoch count.

Five seeds (17, 29, 43, 61, 79) are averaged. The seed-to-seed spread of development AUC is
**0.0001**, so none of the differences discussed below are seed noise
(`artifacts/p2/dryrun/d08_d09_sweep.json`).

### 6.3 Head type (D11): binary, with three-class as auxiliary

Both heads were trained identically and judged **only on the TB decision**, since that is
the only output the triage consumes:

| head | AUC on the TB label | sens @ 95% spec | sens @ 70% spec | seed sd |
|---|---|---|---|---|
| **binary (2-class)** | **0.9950** | 0.9661 [0.8846, 0.9907] | 1.0000 | 0.0001 |
| three-class (healthy / sick_non_tb / tb) | 0.9921 | 0.9661 [0.8846, 0.9907] | 1.0000 | 0.0002 |

Paired bootstrap, three-class minus binary: **−0.0028, 95% CI [−0.0079, −0.0000]**.

The interval's upper bound rounds to zero, so this is at the very edge of detectability, and
the primary metric is **identical** (0.9661 for both — the same 57 of 59 TB cases). The
honest reading is that the three-class head costs nothing measurable and gains nothing
measurable on the TB decision.

**D11: binary head for the TB decision; the three-class head is retained as an auxiliary
output** for the dashboard's healthy / sick-but-not-TB / TB display, which is what it was
wanted for. Source: `artifacts/p2/dryrun/section14_ablations.json`.

### 6.4 Preprocessing (D08, D09)

Ten variants — full image plus four crop margins (0.00, 0.05, 0.10, 0.15), each with CLAHE
off and on — all with the identical head, seeds and criterion. Full table in
`docs/p2_d08_d09_recommendation.md`; summary:

| | best variant | dev AUC | sens @ 95% spec |
|---|---|---|---|
| CLAHE off | **full_clahe0** | **0.9949** | **0.9661** |
| CLAHE on | full_clahe1 | 0.9920 | 0.9492 |

**D08 — CLAHE off.** Every `clahe0` variant beats its `clahe1` twin on AUC in all five
pairings; four of five CLAHE variants are significantly worse than the full image on the
paired bootstrap; CLAHE is never better on any metric measured. The effect is small —
0.9661 versus 0.9492 is 57 of 59 TB cases against 56, with heavily overlapping Wilson
intervals — so the supportable claim is "CLAHE does not help and probably hurts slightly",
not a quantified cost per case. What makes the direction trustworthy is its repetition
across five independent pairings.

**D09 — full image, no crop.** All five `clahe0` variants score *exactly* 0.9661 at 95%
specificity, and **no variant is significantly better than the uncropped image**. The AUC
tie-break would decide on a difference of 0.0006, well inside its own bootstrap interval, so
reporting "selected by AUC" would dress a tie as a measurement. The decision is made on the
ground the data does support — simplicity. The full image is at least as accurate and removes
a PSPNet segmentation pass, a sanity-check failure mode and a fallback rule from the
classification path.

Lung segmentation **remains** in the project, for Person 3's detector and for
interpretability. Whether cropping helps the *detector* is a separate, untested question
(§7).

### 6.5 Backbone choice, measured (§14 backbone row)

"We used RAD-DINO" is not a finding. The comparison a reviewer would ask for is a DenseNet
trained on 800k chest X-rays, one `pip install` away. Both backbones were given
byte-identical pixels (the same `load_manifest`/`read_image` path), the identical head, the
same seeds and the same criterion:

| model | dim | dev AUC | sens @ 70% | sens @ 95% | ΔAUC vs RAD-DINO | 95% CI |
|---|---|---|---|---|---|---|
| **RAD-DINO + linear head** | 768 | **0.9949** | 1.0000 | **0.9661** | — | — |
| XRV DenseNet-121 + linear head | 1024 | 0.9539 | 0.9661 | 0.8475 | −0.0409 | [−0.0727, −0.0140] |
| XRV 18-d pathology vector + head | 18 | 0.9024 | 0.9153 | 0.5932 | −0.0897 | [−0.1338, −0.0515] |
| XRV zero-shot, best proxy pathology | — | 0.8026 | — | — | −0.1924 | [−0.2541, −0.1328] |

**RAD-DINO wins and every interval excludes zero.** Two details belong in the report:

- The DenseNet has **no tuberculosis label**. The best zero-shot proxy is **Pneumonia at AUC
  0.8026**, then Nodule (0.7622). So an off-the-shelf model with no TB training reaches 0.80
  — the floor any claimed contribution must clear to be interesting.
- The **18-dimensional pathology vector reaches AUC 0.9024**. Eighteen interpretable numbers
  recover most of the separability, which is a useful honesty check on the 768-d embedding:
  this task is mostly solvable without a large representation. The gap appears where it
  matters, at high specificity (0.5932 versus 0.9661).

Source: `docs/p2_backbone_baseline.md`, `artifacts/p2/baseline/xrv_comparison.json`.

### 6.6 Reproducibility of the reported scores (R2, D14)

Each registered model records its weight SHA256, variant, backbone revision and head type,
and the runtime API reproduces its exported scores. Measured, that requirement turned out to
be two claims with different answers:

| claim | worst absolute difference | meets 1e-4 |
|---|---|---|
| head re-run on the same stored embedding vs the exported score | **1.9 × 10⁻⁷** | yes |
| image → probability, export path vs runtime path | **5.7 × 10⁻⁴** | **no** |

The second cannot meet 1e-4 **by construction**: C07 was produced by a float16 GPU forward
pass and stored as float16, while the runtime path is float32 on CPU, and float16 carries
about three decimal digits. 5 of 8,400 cases (0.06%) sit close enough to a threshold for the
difference to change their category.

The contract is therefore stated as two numbers — 1e-4 for head reproducibility, 1e-3 for
end-to-end — and the final chosen variant will be exported in float32 so that both paths
agree exactly. Source: `docs/p2_r2_reproducibility.md`,
`artifacts/p2/dryrun/r2_verification.json`.

### 12.1 Narrative: how good is the classifier, really

On held-out data from the same source, very good: AUC 0.9920 on a sealed rehearsal run of
901 test images, against 0.9949 on development, with sensitivity 0.9703 at 95% specificity
(`docs/p2_sealed_scoring.md`). The gap between development and test is small, so the head is
not overfitted.

Three caveats matter more than that number, and the report should give them equal weight.

**It is a single-source result.** Every image comes from TBX11K. §4.7 shows how
comprehensively a model can learn a dataset's scanner signature: both backbones tested
separate TBX11K from CheXpert at AUROC ≈ 1.0. Nothing here establishes that the classifier
would hold up at a new hospital, and the honest expectation is that it would degrade.

**The task as measured is easier than the task as deployed.** Sensitivity at 70%
specificity is 1.0000 for all ten preprocessing variants, for both head types, and for
RAD-DINO — the metric saturates. Saturation is a property of the benchmark, not evidence of
clinical readiness; an 18-dimensional interpretable feature vector already reaches AUC
0.9024 on it.

**The three-way triage currently has only two ways.** The REFER band is empty — 0 of 901
cases in the sealed rehearsal — because the calibrated probabilities are strongly bimodal
(TB median 0.9997, non-TB 0.0070), so precision at the lower threshold already exceeds the
0.80 target and the upper threshold collapses onto it. A three-way triage that never uses
its middle category is a two-way triage, and that is a design question for Person 4's D23
rather than something to be worked around here (§8, §9).

What can be said without qualification: a frozen, MIT-licensed, publicly available backbone
plus a linear head trained in minutes on a laptop reaches 0.99 AUC on this benchmark and
beats a 800k-image supervised CXR CNN by a measurable margin. That is a genuine result about
how far transfer from a radiology foundation model goes. It is not a claim about screening
patients.


<!-- source: report/p3_detector.md -->

## Lesion detection (D-FINE)

*Owner: P3. Reviewer: P4. Every number cites its source in square brackets; "TBD: waiting on ..." marks results
that do not exist yet.*

### Why D-FINE

The detector localises TB lesions and supplies the evidence for the link rule, which can move
a NOT TB case to REFER (methodology section 9.3). We use D-FINE, a recent DETR-family detector that predicts box
edges as refined probability distributions instead of single numbers. It is released under the Apache-2.0
licence, verified from the licence file at the pinned commit `956d170` [decisions/p3_licences.json]. That
replaces the copyleft detector named in the proposal [README.md, section 8]. The comparison detector RT-DETRv2 (an extension) is also
Apache-2.0 [decisions/p3_licences.json].

### Task set-up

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

### Input size selection (D16)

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

### Checkpoint and confidence threshold (D17, D18)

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

#### Limitation on public images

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

### Results on the sealed internal test (from P4's tables)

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

#### Subtype-stratified results (secondary)

Each subtype row uses that subtype's TB images plus all non-TB images, so false positives on healthy and
sick-non-TB images still count [src/p3_det/metrics/detection.py].

| Subtype | AP50 (95% CI) | Image-level sensitivity (95% CI) | FROC @ 1 / 2 / 4 FP | n TB images | Source |
|---|---|---|---|---|---|
| Active TB | TBD | TBD | TBD | TBD | TBD: waiting on artifacts/p4/tables/t12_4_detection_subtype.csv |
| Latent TB | TBD | TBD | TBD | TBD | TBD: waiting on artifacts/p4/tables/t12_4_detection_subtype.csv |
| Active + latent | TBD | TBD | TBD | TBD | TBD: waiting on artifacts/p4/tables/t12_4_detection_subtype.csv |

### Latent TB caveat

**The latent and combined results are not reliable.** The whole TBX11K dataset contains only 212 latent-TB
images and 54 images with both active and latent findings [docs/methodology.md, section 1.1 table]. Our sealed
internal test is half of the official validation split [docs/methodology.md, section 1.2], and that whole split
holds only 36 latent and 7 combined images [docs/methodology.md, section 1.1 table]. With so few images the
confidence intervals are very wide. Our metrics
code labels every latent row "not reliable (very small n)" and any subtype row with fewer than 30 TB images as
"small n" [src/p3_det/metrics/detection.py]. These rows are reported for completeness only; no conclusion about
latent TB should be drawn from them.


<!-- source: report/p3_explainability.md -->

## Explainability (Grad-CAM on RAD-DINO) and the guide review

*Owner: P3. Reviewer: P4. Heatmaps are **attention evidence, not a finding**. Agreement with radiologist boxes is
overlap with incomplete annotations. It is **not** proof that an explanation is clinically correct (methodology
section 10).*

### Reviewed C01 v1 regional head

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

### Adapting Grad-CAM to a Vision Transformer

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

#### Original D19 protocol for the CLS classifier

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

### Model-randomisation sanity check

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

### Localisation agreement (development)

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

### Planned crop comparison (methodology section 14)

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

### Grad-CAM review with the guide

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


<!-- source: report/p4_calibration.md -->

## Probability Calibration & Temperature Scaling (Section 8, Table 12.2)

**Author:** Person 4 (`@tb-p4`)  
**Artifacts:** `artifacts/p4/calibration/`, `artifacts/p4/tables/t12_2_calibration.csv`

---

### 1. Motivation and Protocol
Temperature scaling adjusts the classifier probabilities used for triage. The conformal risk bound depends on exchangeability with the calibration cohort.

Per pre-registered governance rule **H6** and Decision **D22**, Platt Temperature Scaling is fitted **exclusively on the development split** after freezing classifier heads (D08–D11) and the kNN OOD gate (D13). The calibration split is never used for temperature fitting.

### 2. Formulation
For raw logit $z \in \mathbb{R}$, calibrated probability is computed via:
$$p_{\text{cal}} = \sigma\left(\frac{z}{T}\right) = \frac{1}{1 + \exp(-z / T)}$$

Optimal temperature $T^*$ is obtained by minimizing negative log-likelihood (NLL) on the development cohort:
$$T^* = \arg\min_{T > 0} -\frac{1}{N_{\text{dev}}} \sum_{i=1}^{N_{\text{dev}}} \left[ y_i \log \sigma\left(\frac{z_i}{T}\right) + (1 - y_i) \log \left(1 - \sigma\left(\frac{z_i}{T}\right)\right) \right]$$

### 3. Development fit

D22 locks **T = 0.8231** for the weighted-sampler head `radino_regional_g12_max_bin` (head SHA-256 prefix `2a9fe30b`). The fit used 642 C01 v1 development images (60 TB and 582 non-TB). Development NLL was 0.2289 before scaling and 0.2236 after scaling. Development ECE over 10 equal-width bins was 0.1014 before scaling and 0.0847 after scaling. [D22 decision](../decisions/p4_temperature.json) · [Development fit](../artifacts/p4/calibration/dev_temperature_fit.json)

### 4. Sealed internal-test calibration (Table 12.2)

Eligible TB and non-TB counts are **TBD** pending the frozen exclusions and sealed run.

| Metric | Point estimate | 95% bootstrap CI |
|---|---|---|
| Uncalibrated ECE | TBD | TBD |
| Calibrated ECE (T = 0.8231) | TBD | TBD |


<!-- source: report/p4_triage.md -->

## Conformal 3-Way Triage & Detector Link Rule (Section 9, Table 12.3)

**Author:** Person 4 (`@tb-p4`)  
**Artifacts:** `artifacts/p4/triage/`, `artifacts/p4/tables/t12_3_triage.csv`

---

### 1. Conformal Risk Control Lower Threshold (Section 9.1)
The lower threshold uses split conformal risk control on the labelled TB cases in the calibration split.

With target significance level $\alpha = 0.10$, the conformal lower threshold $t_{\text{lower}}$ is determined by:
$$k = \lfloor (n + 1) \alpha \rfloor$$
The lower threshold uses the $k$-th smallest calibrated TB score.

The threshold is defined only when $k \ge 1$. At $\alpha=0.10$, this requires at least **nine labelled TB calibration cases**. Smaller local subsets must be reported as insufficient for conformal risk control rather than assigned a threshold. This bound assumes the calibration and future TB cases are exchangeable.

### 2. Precision-Constrained Upper Threshold (Section 9.2)
To reserve the `TB` confident category for actionable suspect cases, $t_{\text{upper}}$ is selected as the lowest threshold $\ge t_{\text{lower}}$ achieving precision $\ge 80\%$ on calibration with at least 10 predicted TB cases supporting that threshold. If unattainable, $t_{\text{upper}} = 1.01$, routing all screen-positive cases to `REFER`.

D23 locks the lower threshold at **0.1929** and the upper threshold at **0.7996**. On C01 v1 calibration (869 cases, including 97 TB cases), classifier-only sensitivity at the lower threshold was **91.75%** (89/97). Precision at the upper threshold was **80%** (64/80). The detector link rule was disabled for this calibration fit. [D23 decision](../decisions/p4_triage_thresholds.json)

### 3. Detector Link Rule (Section 9.3)
For a case with $p < t_{\text{lower}}$ (pre-link `NOT_TB`), at least one D-FINE box with confidence **≥ 0.011** changes the final category to `REFER`. D18 locks the box confidence cutoff. [D18 decision](../decisions/p3_det_conf_threshold.json)

### 4. Sealed internal-test triage (Table 12.3)

| Metric | Without link rule (95% Wilson CI) | With link rule (95% Wilson CI) |
|---|---|---|
| Screen-positive sensitivity | TBD | TBD |
| Screen-positive specificity | TBD | TBD |
| Referral rate | TBD | TBD |
| TB-category precision | TBD | TBD |


<!-- source: report/p1_03_dashboard_and_usability.md -->

## §11 Worklist and dashboard, §15 user interface, usability and scope honesty

*Owner: Person 1 (Tharun). Reviewer: Person 2 (P1-16). Screenshots and the overflow measurements are in
`docs/p1_usability/`; the usability record is `docs/p1_usability.md`.*

### 11.1 What the dashboard is

A Streamlit app (`src/p1_app/dashboard.py`) for a technician or clinician who uploads chest X-rays and needs
them sorted for confirmatory testing. It is a thin layer over the pipeline:

- every file goes through **R4 `run_case`** (`p4_pipeline.api`), written to a private temporary file that is
  deleted as soon as R4 returns;
- the page shows the returned **CaseResult (C14)** through a pure view model (`src/p1_app/view.py`) and never
  recomputes a probability, a threshold or a category;
- the thresholds shown are the locked ones as returned (D23). The one exception is a clearly labelled
  what-if preview (§11.4), which never changes a stored result.

### 11.2 Pages

| Page | Job |
|---|---|
| Upload | single or batch upload of PNG, JPEG or DICOM; each file analysed once per session |
| Results | the worklist, most urgent first, with counts per category and a strip of where the batch falls on the probability scale |
| Case | the verdict, calibrated probability with the locked thresholds, key findings, detector boxes, pipeline stages, provenance and timing; **PDF report** (R3) and JSON download |
| Operating point | the locked D23 thresholds, calibration-split sensitivity/specificity (C13), what-if preview and override logging (P1-14) |
| About & safety | intended use, WHO targets as targets (not results), review status, disclaimer and scope |

### 11.3 Worklist

Rows are ordered TB, then Refer, then Not TB, then cases without a verdict; within a group by calibrated
TB probability, highest first; ties keep upload order (`view.worklist`). Each row shows the file, the
category (always as text with an icon, never colour alone), the calibrated probability, the lesion count
and the processing time.

Cases without a verdict say why: **rejected by the quality/OOD gate** (send for manual review),
**unreadable** (the short error code), **a pipeline component unavailable** (not blamed on the image), or
**score only** while the triage thresholds are not locked, in which case the uncalibrated score is shown,
labelled as such, and no category is given. A corrupt file in a batch does not stop the batch.

Detector boxes are drawn on the upload, each with its score, and listed with their coordinates
(`view.draw_boxes`). D24 fixes their frame: the whole image resized to 512 × 512, which is what
`p1_data.ingest.standardise` does, so a box maps back to the upload by scaling x by width/512 and y by
height/512. For a DICOM upload, which has no preview, the boxes are only listed. A detector-triggered
upgrade (link rule, NOT_TB → REFER) is stated on the case page.

### 11.4 Operating point viewer (P1-14)

The default is D23 exactly, read from the locked record; until D23 is locked the page says there is no
operating point yet (`view.locked_operating_point`). A slider previews a different **lower** threshold:

- calibration-split sensitivity and specificity at the locked and at the what-if value come from the C13
  curve that D23 names, labelled as classifier-only (the link rule is not applied to C13);
- the what-if category of each case in the session uses R4's own rule (`p4_stats.triage.triage_case`) and
  is shown beside the stored category, which does not change;
- **Log this override** writes one prediction-log line (C15) per triaged case through R3 `log_case` with
  `operating_point = "user_override"`; the logged records are copies, and the stored results keep
  `locked_default`.

Tests: `tests/test_p1_threshold_viewer.py` (default equals D23, stored categories unchanged after an
override, C15 lines written).

### 15.1 Usability at 1366×768 (P1-15)

All five pages and the three case tabs were rendered at 1366×768 in Chrome and measured: **no horizontal
scroll on any of 19 views**, and the decision-support disclaimer and the scope-honesty text present on every
one (`docs/p1_usability/overflow_1366x768.json`). These screenshots use synthetic images and the seven
synthetic C14 fixtures (`mock/fixtures/case_results/`), so they test layout, not results.

One problem was found and fixed: opening a case from the worklist kept the worklist's scroll position, so
the case opened about 800 px down, below its verdict. Opening a case or changing page now scrolls to the
top.

TB-Triage is delivered as a prototype, so the unaided technician walkthrough was dropped from scope; the
usability check is the 1366×768 layout check above (`docs/p1_usability.md` §1).

### 15.2 Scope honesty

The disclaimer and the scope statement have one source, `tbcore.disclaimer` (P4). The dashboard imports
them, never retypes them, and shows both in the footer of every page; a test opens every page and checks
for both (`tests/test_p1_usability.py`). The PDF (R3) carries the same two texts. While P4 has not reviewed
the R4 providers, the Upload, Operating point and About pages also show *"Not for clinical or study use"*,
and the sidebar shows *Research prototype · not reviewed* on every page (`view.PROVIDERS_REVIEWED`).

The WHO target product profile (sensitivity ≥ 90%, specificity ≥ 70%) is shown on the About page as a
**target**, never as a result of this tool. Sensitivity and specificity on the Operating point page are
labelled as calibration-split, classifier-only figures.


<!-- source: report/p3_operations.md -->

## Operations: report PDF, prediction log and latency (E6)

*Owner: P3. Reviewer: P4.*

### Verification status

The [development factory](../src/p3_ops/verified_pipeline.py) adds the V2
explanation provider to the configured R4 pipeline. It rejects an analysed case
if detector or explanation output is missing. A real public sample showing
the link flag requires locked D23, which P4 locked on 18 December. GPU and CPU E6 both
passed on 18 December (median 0.66 s and 7.16 s; see [Latency](#latency-experiment-e6)).
Detector-only timing cannot establish end-to-end latency.

**Public-image PDF check, 18 December 2026.** Three credited Wikimedia Commons X-rays from the launch kit
(cxr1, cxr4, cxr6; the three with detector boxes) ran through the verified factory on CPU
with D23 locked and the D19 result recorded (this development factory does not require the D19 lock). Each PDF showed the original image beside an aligned Grad-CAM overlay, the lesion
boxes and count, both thresholds, the link-rule state, the disclaimer and the scope statement, and
identified the case only by its salted ID. cxr1 was REFER before the link rule (p_tb_cal 0.756), so the
rule was applied and did not fire. cxr4 (p_tb_cal 0.028) and cxr6 were NOT TB before the rule and moved to
REFER because of detector boxes. Box counts were 45, 170 and 97. The GPU launch-kit reference is 45,
172 and 97: at the 0.011 threshold, CPU and GPU numerics can move a few low-scoring boxes across it.
On these non-TBX11K images the low threshold makes the link rule refer images the classifier scores as
very unlikely TB (see the [limitations](p3_limitations.md)). The PDFs stay off Git.
See the [run instructions](../docs/p3_v2_handoff.md).

### Per-case PDF report

`make_pdf` produces a one-page A4 report for each case [src/p3_ops/pdf_report.py]. It contains:
- the image next to the Grad-CAM overlay, captioned "Attention evidence, not a finding";
- the calibrated TB probability, the final category with a colour tag, both thresholds, the link-rule flag and
  whether it fired;
- the lesion boxes with their scores, and the operating point.

Rejected and unreadable images get a report that shows only the reason and "Send for manual review". The
decision-support disclaimer and scope statement are imported from their single source in `tbcore`, never retyped,
and no PDF is produced without them. The case is identified only by its salted case ID. Free text from the input
is redacted, and an overlay is embedded only if it belongs to the same case.

Tests cover the 7 CaseResult scenario types [tests/p3_ops/test_pdf_report.py]:
- the disclaimer and scope text are extractable from every PDF;
- planted identifiers (DICOM tags and names, user paths, file names, personal names, dates of birth) never appear
  in the text or metadata;
- every file is below 2 MB [tests/p3_ops/test_pdf_report.py].

The integration tests also exercise a synthetic P4 CaseResult through the current
contract validators, PDF generation and C15 logging. The real development output
and dashboard review are pending. [Integration checks](../tests/p3_ops/test_pipeline_integration.py)

### Prediction log (no PHI)

`log_case` appends exactly one JSON line per case to `logs/predictions.jsonl` (contract C15) [src/p3_ops/logger.py].
- **Content.** Each line is built only from whitelisted, type-checked fields: case ID, run ID, status, final
  category, link-rule flag, gate result, calibrated probability, thresholds, operating point, latency and four
  required version fields. A line without its version fields is refused.
- **No free text.** Free text and file paths never reach the log, and version strings are limited to a safe
  character set.
- **Concurrency.** A file lock makes appends safe across threads and processes; tested with 50 parallel writers
  [tests/p3_ops/test_logger.py].
- **No identifiers.** A grep test over a log built from all scenario types, with identifiers planted in every
  free-text field, finds none [tests/p3_ops/test_logger.py].

### Latency (experiment E6)

**Targets.** Under 2 s per image on a GPU and under 10 s per image CPU-only [src/p3_ops/latency.py, TARGET_MS].

**Protocol** [src/p3_ops/latency.py; docs/p3_latency_e6.md]:
- P4's configured full pipeline (`run_batch`) on 100 readable images from the verified C01 development
  split, after 3 warm-up images from the same seeded sample;
- each image timed on its own;
- median and p95 for every stage and for wall-clock;
- the verdict uses the median, taking the larger of pipeline total and wall-clock;
- the aggregate CSV and Markdown identify the C01 version and full pipeline commit. Per-image
  outputs stay on the authorised laptop. CPU testing records peak process memory against the
  8 GB limit. [E6 runbook](../docs/p3_latency_e6.md)

| Mode | Machine | Median total | p95 total | Median wall-clock | n | Target | Verdict | Source |
|---|---|---|---|---|---|---|---|---|
| GPU | RTX 4050 Laptop, Ryzen 7 8845HS, 16 GB | 0.63 s | 0.67 s | 0.66 s | 100 | < 2 s | PASS | [artifacts/p3/latency/e6/e6_gpu.md](../artifacts/p3/latency/e6/e6_gpu.md) |
| CPU-only (8 GB) | Ryzen 7 8845HS, 16 GB, CUDA disabled | 7.13 s | 7.77 s | 7.16 s | 100 | < 10 s | PASS | [artifacts/p3/latency/e6/e6_cpu.md](../artifacts/p3/latency/e6/e6_cpu.md) |

Both runs used pipeline commit `67ec435`, C01 v1 and 100 development images after 3 warm-ups, on
18 December 2026. The verdict uses the larger of the pipeline total and wall-clock medians. One
measured image stopped before analysis in each run. Total and wall-clock count all 100 images, as the
protocol specifies. Peak process memory of the CPU run was 3.12 GB against the 8 GB budget.

Per-stage medians in ms (GPU / CPU): standardise 11 / 12, gate 28 / 879 (n = 100); segment 0 / 0,
classify 154 / 2331, detect 48 / 145, explain 377 / 3797 (n = 99). Explain and classify dominate the
CPU time. The stopped image was rejected at the gate, so it has no segment, classify, detect or explain
time. The first summaries counted those stages as 0 ms with n = 100. P2 rebuilt both summaries from the
private per-image files with `python -m p3_ops.latency --mode <gpu|cpu> --out-dir <run folder> --resummarise`,
without re-timing. Totals, wall-clock and both verdicts are unchanged. The CPU run needed
`CUDA_VISIBLE_DEVICES=-1`, which `_force_mode` now sets.

Detector alone on the laptop GPU (target ≤ 500 ms per image) [src/p3_ops/laptop_checks.py, LATENCY_LIMIT_MS]: TBD: waiting on the `make p3-latency-detect` output.


<!-- source: report/p4_eval.md -->

## Evaluation Protocol, Statistical Methodology & Challenge Benchmark (Section 12)

> **Development results and external evaluation plan through 2026-12-16.** Sealed internal-test and challenge benchmark results are TBD. Earlier illustrative figures remain in the report history. [Governance review](../docs/p4_governance_review_2026-11-19.md)


**Author:** Person 4 (`@tb-p4`)  
**Artifacts:** `artifacts/p4/tables/`, `decisions/p4_analysis_plan.json`

---

### 1. Statistical Confidence Intervals & Sample Sizes
In compliance with Section 12 governance rules, every reported metric is accompanied by:
1. Exact sample size breakdown: positive cases ($n_{\text{tb}}$) and negative cases ($n_{\text{non\_tb}}$).
2. Two-sided 95% Confidence Intervals:
   - **Wilson Score Interval** for binomial proportions (Sensitivity, Specificity, PPV, NPV, Referral Rate).
   - **Stratified Bootstrap Percentile Interval** ($B = 2,000$ replicates, PCG64, master seed 42 and a derived seed per analysis) for ROC-AUC, ECE and AP@0.50. Paired comparisons resample the same images for both models.

### 2. C01 v1 development results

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

### 3. Detector threshold and external evaluation

At the locked D18 threshold of 0.011, 28 of 582 development non-TB images had at least one box (4.81%, 95% Wilson CI 3.35%–6.87%), and 60 of 60 TB images had a lesion hit (95% Wilson CI 93.98%–100%). The evaluation used the epoch 24 detector selected under D17. [D18 decision](../decisions/p3_det_conf_threshold.json)

In a separate six-image check on public non-TBX11K radiographs, the team observed 45, 172 and 97 boxes on three images. The lesion-count rule would have moved two of the low-scoring images to REFER. For the D04 external evaluation, report the share of non-TB images with any box, the box-count distribution, and the number of cases moved to REFER by the lesion-count rule. Use the locked settings. The six-image check is qualitative evidence of a limitation.


<!-- source: report/p4_external.md -->

## External Validation Protocol (Section 13, Table 13)

**Author:** Person 4 (`@tb-p4`)  
**Artifacts:** `artifacts/p4/tables/t13_external.csv`, `artifacts/p4/tables/t13_recal.csv`

---

### 1. External cohorts

Locked D04 records the following C02 cohort sizes. Final evaluated denominators are **TBD**. Prior P2 exposure makes any results on these cohorts exploratory. [D04 decision](../decisions/p1_external_source.json)

| Cohort | C02 total | TB | Non-TB |
|---|---:|---:|---:|
| NLM Shenzhen Hospital | 662 | 336 | 326 |
| NLM Montgomery County | 138 | 58 | 80 |

### 2. Exploratory results (Table 13)

| Cohort | ROC-AUC and 95% CI | Sensitivity and 95% CI | Specificity and 95% CI |
|---|---|---|---|
| Shenzhen | TBD | TBD | TBD |
| Montgomery | TBD | TBD | TBD |

Report the non-TB any-box rate, box-count distribution, and detector-triggered referrals at the locked settings. The conformal risk bound depends on exchangeability with the calibration cohort. External coverage and any need for local recalibration remain to be evaluated.


<!-- source: report/p4_comparisons.md -->

## Comparative Experiments Summary (Section 14, Table 14)

**Status:** Pending measured, provenance-backed results and approved decisions.

The prior version of this section contained illustrative figures presented under a
"Sealed Test Result" heading. Those figures were not supported by run artifacts and
have been withdrawn. `p4_eval.comparisons.generate_table_14_comparisons` now refuses
to write Table 14 until a generator is connected to verified inputs.

The planned comparisons cover backbone, output head, lung crop, CLAHE,
calibration, triage threshold, detector link rule, OOD gate, and detector input
size. Each result must cite the input manifest and decision versions, run ID,
metric definition, sample counts, interval method and parameters, and output
artifact hash. Sealed results require a valid one-time gate token and must be
reported only after the approved protocol is complete.


<!-- source: report/p2_17_research_comparison.md -->

## §17 Research comparison, and §14 comparative-experiment summary

> **Final numbers:** §5 (`p2_05_final_system.md`) has the served model and every locked P2 decision on the frozen split C01 v1. The provisional-split figures in this section are kept as the research history; where they disagree with §5, §5 is current.

*Owner: Person 2. All of this project's numbers are on the **provisional** split (Person 1's
C01 pending) and are not directly comparable to published numbers on the official TBX11K
test split — see §17.2, which is the most important part of this section.*

### §14 Comparative experiments: the rows Person 2 owns

Every row uses the identical head, the same five seeds (17, 29, 43, 61, 79), the same early
stopping and a paired bootstrap of 2,000 resamples on the development split (659 images,
59 TB). Full tables in the cited artifacts.

| row | compared | result | decided | source |
|---|---|---|---|---|
| **Backbone** | RAD-DINO vs TorchXRayVision DenseNet-121 vs 18-d pathology vector vs zero-shot | 0.9949 / 0.9539 / 0.9024 / 0.8026 AUC; ΔAUC −0.0409 [−0.0727, −0.0140] vs DenseNet | **RAD-DINO**, by measurement | `p2_backbone_baseline.md` |
| **Head** | binary vs three-class | primary metric identical (0.9661 both); ΔAUC −0.0028 [−0.0079, −0.0000] | **binary**; three-class kept as auxiliary | `section14_ablations.json` |
| **CLAHE (D08)** | off vs on, across all five crop settings | `clahe0` wins every pairing; 4 of 5 CLAHE variants significantly worse | **off** | `p2_d08_d09_recommendation.md` |
| **Crop margin (D09)** | full image vs margins 0.00 / 0.05 / 0.10 / 0.15 | five-way **exact tie** on the primary metric; none significantly better than full | **full image**, on simplicity | `p2_d08_d09_recommendation.md` |
| **kNN *k* (D13)** | *k* = 1, 3, 5, 10, 20 | alien AUROC **1.0000 at every *k***, spread 0.0000 | *k* = 5 kept; **ablation found no effect** | `section14_ablations.json` |

Three of these five rows came back as "no measurable difference". That is the most useful
thing about the table: it tells the reader which parts of the pipeline are load-bearing (the
backbone, and CLAHE weakly) and which are decoration (crop margin, *k*, head type). A
comparison table in which every row shows a win is usually a table that was not really run.

### §17.1 Published results on TBX11K

The benchmark's own paper and its TPAMI extension define the state of the art. SymFormer, a
purpose-built architecture with a symmetric-attention mechanism designed for the bilateral
structure of chest X-rays, trained jointly for classification and detection:

| method | backbone | accuracy | AUC (TB) | sensitivity | specificity |
|---|---|---|---|---|---|
| SymFormer w/ RetinaNet | P2T-Small w/ FPN | 94.6% | **99.1%** | 92.1% | 96.7% |
| SymFormer w/ RetinaNet | ResNet-50 w/ FPN | 94.5% | 98.9% | 91.0% | 96.8% |
| SymFormer w/ Deformable DETR | ResNet-50 w/ FPN | 94.3% | 98.5% | 87.3% | 97.3% |

For a lower reference point, a 2026 audit of medical vision-language models reports
zero-shot AUROC on TBX11K validation of 0.800 (MedSigLIP), 0.795 (CheXficient), 0.742
(BioMedCLIP) and 0.564 (OpenCLIP) — i.e. general-purpose multimodal models, without
TB-specific training, sit near 0.80 at best.

**This project**, frozen RAD-DINO plus a linear head, sealed rehearsal on 901 held-out
images of the provisional split: **AUC 0.9920**, sensitivity 0.9208 at specificity 0.9888 at
the fitted operating point, sensitivity 0.9703 at 95% specificity
(`docs/p2_sealed_scoring.md`).

### §17.2 Why that is not a like-for-like comparison, and must not be reported as one

The numbers above sit within a whisker of each other — 0.9920 against 0.9910 — and it would
be easy to write "matches the state of the art on a laptop". **That claim is not supported**,
for four reasons, every one of which should appear next to any such table.

**1. Different test data.** SymFormer's numbers are on the official TBX11K test split. This
project's are on a re-split of trainval, made because the official test labels were not
available to us. The two are different image sets, so the comparison is between *methods on
different data*, not between methods.

**2. The official splits contain cross-split duplicates.** We found **158 near-duplicate
pairs at cosine ≥ 0.95 spanning the official split boundaries, 52 of them train→val**
(`docs/p2_duplicate_finding.md`). Any published number that trained on the official train
split and evaluated on the official val split is therefore inflated to an unknown degree.
This is a finding about the benchmark, not an accusation about any paper — the duplicates
are in the distributed data — but it means the published figures are an unreliable yardstick,
and so is any comparison drawn against them.

**3. SymFormer is solving a harder problem.** It localises lesions as well as classifying,
and its classification head is one output of a multi-task model. A classification-only
comparison flatters the single-task method. Our project's detection work (§7) is a separate
component and is not what produced the 0.9920.

**4. The benchmark's classification task is close to saturated.** Sensitivity at 70%
specificity is 1.0000 here for **all ten** preprocessing variants, both head types and the
best DenseNet configuration; an 18-dimensional interpretable feature vector reaches AUC
0.9024. When a metric cannot distinguish ten variants of one method, it cannot meaningfully
rank two different methods either. The differences between the published entries in §17.1
(98.5% to 99.1% AUC) are of the same order as the differences we measure *between
preprocessing choices of a single model* (0.9888 to 0.9949) — which is to say, not clearly
differences at all.

### §17.3 What this project can honestly claim

Stated carefully, there are three results worth reporting:

**A frozen, MIT-licensed, publicly available radiology foundation model plus a linear probe
is competitive with purpose-built architectures on this benchmark.** No fine-tuning, five
seeds, minutes of training on a 6 GB laptop GPU. Whether that is a statement about RAD-DINO
or about TBX11K is genuinely open — and §17.2 suggests it is partly about TBX11K.

**The backbone choice is the only pipeline decision that measurably matters.** RAD-DINO beats
a DenseNet-121 trained on 800k chest X-rays by ΔAUC 0.0409 with an interval excluding zero,
while crop margin, kNN *k* and head type make no measurable difference. For anyone building
a similar system, that is the actionable finding: spend the effort on the representation, not
on the preprocessing.

**The benchmark has two problems that limit what any result on it means.** It contains
cross-split duplicates, and both backbones we tested separate it from another hospital's data
at AUROC ≈ 1.0 (§4.7) — so a model trained on it learns a scanner signature along with the
pathology. The second point is not specific to this project or to RAD-DINO: mean-removal,
whitening, lung cropping and an entirely different backbone all left it untouched.

### §17.4 For a future paper

The negative results are more publishable than the positive one, because the positive one is
a benchmark number and the negative ones are about method validity:

1. **A kNN OOD gate calibrated on one public dataset does not transfer.** Quantified:
   98.7% false-rejection at a new site, AUROC 0.9837 for the score itself, ~25 local images
   to recover it conformally, and four attempted corrections that all fail. Papers reporting
   such a gate on a single source should be expected to show a second site.
2. **A conformal threshold used as a target rather than a bound discards valid data for no
   benefit.** Here it threw away 9.67% of sick and 3.39% of TB cases while alien detection
   was saturated at 100% well above it (§4.4). The error is easy to make and invisible in
   every accuracy metric, because rejected cases carry no probability and are therefore
   absent from sensitivity.
3. **TBX11K's cross-split duplicates** should be documented for the community, with the
   candidate list (`artifacts/p2/dedup/provisional_near_dup_official_v0.csv`, τ locked
   before measurement per D06).

Sources:
[Revisiting Computer-Aided Tuberculosis Diagnosis (IEEE TPAMI)](https://arxiv.org/abs/2307.02848) ·
[yun-liu/Tuberculosis](https://github.com/yun-liu/Tuberculosis) ·
[Auditing Medical Vision-Language Models for CXR TB Screening](https://arxiv.org/html/2609.21763)


<!-- source: report/p3_limitations.md -->

## Limitations and honest negatives (P3 components)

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


<!-- source: report/p4_limitations.md -->

## Limitations, Scope Honesty & Governance Audit (Section 21)

**Author:** Person 4 (`@tb-p4`)  
**Scope:** Honest clinical limitations, known technical caveats, and no-test-tuning gate audit.

---

### 1. Scope and clinical boundaries

- **Decision support.** The system prioritizes cases for community screening triage. Prospective clinical validation is pending.
- **Retrospective data.** The measured P4 results come from TBX11K development. Shenzhen and Montgomery are planned exploratory evaluations because of prior P2 exposure.
- **Microbiological confirmation.** A radiograph flagged during triage requires confirmatory testing through the clinical pathway.

### 2. Technical limitations

- **Latent TB lesions.** The small latent-TB sample limits what can be concluded about lesion detection in that subgroup.
- **External calibration transfer.** The conformal false-negative bound assumes exchangeability with calibration. External coverage and the need for local recalibration are TBD.
- **Detector overproduction.** At the locked D18 cutoff of 0.011, three of six public non-TBX11K images produced 45, 172 and 97 boxes. The planned D04 analysis will quantify box counts and detector-triggered referrals. [D18 decision](../decisions/p3_det_conf_threshold.json)
- **Detector contingency.** If development AP50 falls below 0.05, the registered D16 contingency disables the link rule and records the negative finding. [D16 decision](../decisions/p3_det_input_size.json)

### 3. Governance audit

- The sealed gate requires locked decisions D01 through D24. Sealed internal-test results and the challenge outcome are TBD.
- The exposure reconciliation carries forward prior model exposure and P4's whole-split declaration that image- or case-level access cannot be ruled out for either sealed split. Frozen exclusions and final eligible denominators are TBD. [P4 declaration](../docs/p4_coordination_2026-12-03.md#p4-personal-exposure-declaration-2026-12-11)


<!-- source: report/p2_99_conclusion.md -->

## Conclusion

> **Final numbers:** §5 (`p2_05_final_system.md`) has the served model and every locked P2 decision on the frozen split C01 v1. The provisional-split figures in this section are kept as the research history; where they disagree with §5, §5 is current.

*Owner: Person 2. Numbers provisional pending the frozen split.*

---

### What was built

A complete, reproducible explainable tuberculosis screening pipeline: a quality and
out-of-distribution gate that abstains rather than guessing, a frozen-backbone classifier,
lesion localisation, calibrated three-way triage, a reviewing dashboard, and an HTTP service
a frontend can call. It runs end to end on a 6 GB laptop. Held-out evaluation is enforced by
a sealing procedure in code — write-once seals, signed single-use tokens held by someone
other than the person running the scoring, and an append-only ledger — rather than by a
promise in a document.

On the benchmark it reaches **AUC 0.9949**, within a whisker of the published state of the
art.

### What we learned, which is not the same thing

**The benchmark figure is substantially an artifact of the benchmark.** The same classifier
predicts tuberculosis at **0.9094 from the outer 12% of the image** — shoulders, collimation,
background, no lung tissue. Dilating the erased region to remove the apices costs 0.0039, the
model is indifferent to mirroring an anatomically asymmetric organ, and restricting it to the
lungs makes it *worse*. TBX11K collected cases and controls as separate groups, so acquisition
correlates with the label, and the model used that.

**The shortcut is dataset-specific, which is how we know the external results are real.**
Across four independent sites the border-only model scores 0.52–0.62 against 0.9094 at home,
while a lungs-only model tracks the full image within 0.015 everywhere. This dissociation is
a stronger argument for an external number than the external number alone, because it answers
the obvious objection — that the shortcut travelled too — with a measurement.

**But "external validation" conceals a ladder, and the field's standard rung is near the
top.** The same model scores 0.9382 on Shenzhen, 0.8183 on Montgomery, 0.7932 on DA/DB — and
**0.6151 on a screening cohort with a microbiological reference standard**,
against **0.7827 for a certified commercial product on identical images**. At 90% specificity
we detect 12% of cases where it detects 45%. We fail on radiographically obvious disease, not
only subtle disease.

Those four figures are one configuration (full image, global pooling, all negatives). Under
the configuration later adopted — lungs-only, healthy-only negatives, regional 12×12 max —
the rungs are **further apart, not closer**: Shenzhen 0.9690, Montgomery 0.9690, DA 0.9755,
DB 0.9497, against **0.7242** on the screening cohort. The ladder is the finding, and it
holds in both configurations.

**The cause is the negative class.** We assign a median score of 0.886 to screening-cohort
negatives against 0.953 to cases. TB-versus-healthy on the benchmark is AUC 1.0000 — a
completely saturated, uninformative metric — while TB-versus-sick is 0.9861. A screening queue
is the second case and worse: its negatives have healed tuberculosis, COPD and chronic change,
and its cases are found earlier. We trained a model to recognise abnormality and deployed it
where abnormality is the base rate.

**The safety net does not catch this.** Our out-of-distribution gate works well against the
inputs it was designed for — 100% of photographs and lateral films rejected at a 0.2%
false-flag cost — but it passes 99.2% of the cohort on which the classifier fails. The
screening cohort sits at the same measured distance as the site where we score 0.9382.
Distance-based gating detects appearance shift, not task shift. We had claimed, on three
sites, that it predicted transfer; the fourth site falsified our own claim and we report that.

### Other findings worth carrying forward

- **Active and latent tuberculosis are indistinguishable** to the model (AUC 0.55, chance),
  and 21% of its positive calls are healed old disease. No threshold separates them, so
  roughly one case in five sent for urgent assessment is not infectious.
- **Noise destroys the operating point without touching the AUC**: specificity falls from 95%
  to 26% while AUC only drops to 0.966 and sensitivity *rises*. Robustness claims must be
  made at a fixed threshold, because AUC is invariant to exactly the shift that breaks
  deployment.
- **A conformal threshold used as a target rather than a bound** was discarding 9.67% of sick
  patients and 3.39% of tuberculosis cases for no detection benefit at all.
- **The backbone is the only pipeline choice that measurably matters.** RAD-DINO beats a
  DenseNet-121 trained on 800k radiographs by ΔAUC 0.0409; crop margin, k, and head type make
  no measurable difference. Three of five comparative rows came back as "no difference", which
  is the useful part of the table.
- **The distributed TBX11K archive** contains 158 cross-split near-duplicate pairs, 576
  non-benchmark images reachable through one of its two list files, and 400 held-out test
  images that are relabelled copies of publicly available radiographs.

### What we would tell someone starting this project

**Measure the ladder, not a point.** A benchmark AUC and a curated external AUC are two
samples from the easy end. One consecutive cohort is worth more than three case-control sets,
and if none is available that should be stated as prominently as the number that is.

**Ablate the anatomy.** Mask the region of interest, re-run the same head, and report the
figure. On cached embeddings it costs minutes, and evaluating the ablation externally
separates a dataset-specific shortcut from a genuine signal. We would not have found any of
this without it.

**Compare against something real.** Scoring a commercial product on the same patients
converted "0.6151 seems low" into "0.6151 against 0.7827 on identical images" — the
difference between an ambiguous result and a diagnosis.

**Freeze the backbone.** Not as a compromise for limited hardware, but because cheap
experiments are what make this kind of dissection possible at all. Every ablation in this
report runs in minutes because the embeddings are cached.

### What this system is, honestly

Not a deployable screening tool. On the population such a tool would actually meet it detects
12% of tuberculosis at a specificity a clinic could tolerate, and a commercial product does
three times better on the same images. We would not install it anywhere.

It is a working, reproducible pipeline, and an unusually well-characterised one: we can say
what its headline number is made of, how much of that survives a change of hospital, where it
fails, and why. The commercial comparator's 0.7827 shows the task is attainable — so the gap
is ours to close, and we have localised where to start. That is a more useful place to end a
mini project than a number nobody had tested.

---

*Sources: `docs/p2_shortcut_probe.md`, `p2_shortcut_does_not_transfer.md`,
`p2_vietnam_result.md`, `p2_external_validation.md`, `p2_control_group.md`,
`p2_latent_vs_active_tb.md`, `p2_robustness.md`, `p2_backbone_baseline.md`,
`p2_ood_threshold_is_miscalibrated.md`, `p2_tbx11k_composition_corrected.md`,
`p2_d08_d09_recommendation.md`, `p2_sealed_scoring.md`. Artifacts under `artifacts/p2/`.*

