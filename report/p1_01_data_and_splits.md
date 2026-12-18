# §1–§2 Data, splits and leakage control

*Owner: Person 1 (Tharun). Reviewer: Person 2 (P1-16). Every number below is taken from the decision
record or artifact named next to it. Image IDs are never listed; the files that hold them stay on the P1
machine, and only their SHA-256 values are committed.*

## 1.1 Datasets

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

## 2.1 Split design (D01)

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

## 2.2 What each split may be used for

Only **train** and **development** are read during model building. **Calibration** is read once, for the
conformal triage thresholds (D23, P4), using the temperature fitted on development (D22); the P1 machine
ran that scoring and only aggregate files left it. **Internal test**, **challenge test** and **external test** are sealed: reading their pixels
needs a single-use P4 gate token (`src/tbcore/guard.py`). For the external cohorts the 512×512 store is
built inside that sealed window by `p1_data.external_store`, which refuses without the token and leaves
it for the scorer to spend (`docs/p1_external_readiness.md`).

## 2.3 Near-duplicate control (D02)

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

## 2.4 Reproducibility

The C01 v1 build ran the validation-first publisher (`src/p1_data/c01_v1.py`): same columns and image order
as v0, unique IDs, every check passing (`artifacts/p1/c01_v1_report.json`, `all_pass: true`). The release
`tbx11k-r1` was verified on 2026-12-11 (`artifacts/p1/tbx11k-r1_verify.json`, `all_pass: true`). The build
report records `git_worktree_dirty: true` because a one-line script fix was applied locally before the
run; the same fix is commit `497294e` (D01 note).
