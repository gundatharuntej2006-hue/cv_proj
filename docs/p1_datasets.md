# P1 datasets (P1-02a)

**Owner:** P1 (Tharun). **Status (2026-12-03):** descriptive record of the datasets P1
handles. Licence conclusions are **open** (TA-17); see
`docs/p1_licence_evidence_2026-12-03.md`. Nothing here is a locked decision.

## 1. Datasets and roles

| Dataset | Role in the project | Raw location (never committed) | Manifest (contract) |
|---|---|---|---|
| TBX11K | development, calibration and internal test; official test = challenge | `data/raw/tbx11k/` | C01 `data/splits/tbx11k_splits_v{N}.csv` |
| Shenzhen (NLM) | external test (sealed; **already exposed to P2 development**, see §4) | `data/raw/shenzhen/` | C02 `data/splits/external_v1.csv` |
| Montgomery (NLM) | external test (sealed; **already exposed to P2 development**, see §4) | `data/raw/montgomery/` | C02 `data/splits/external_v1.csv` |
| OOD collection | gate / viewhead (P2-owned) | `data/raw/ood/` | C03 (P2) |

`data/raw/fallback/` is listed in the repository layout; its content is not defined yet.

## 2. TBX11K

**Source:** https://mmcheng.net/tb/ (project page) and https://github.com/yun-liu/Tuberculosis.
Cite Liu et al., CVPR 2020, and the TPAMI 2023 extension, as the project page asks.

**What P1 holds (from the C01 v0 validation report, `artifacts/p1/c01_v0_validation.json`):**

| Item | Value |
|---|---|
| Full dataset size (official) | 11,200 images |
| Available to P1 | 8,400 (official train + val) |
| Official test images | 2,800 per the dataset; **not held by P1** (C01 v0 has no `challenge_test` rows) |
| Source categories, train | healthy 3,000 · sick_non_tb 3,000 · active_tb 473 · latent_tb 103 · active_latent_tb 23 · unresolved 1 |
| Source categories, val | healthy 800 · sick_non_tb 800 · active_tb 157 · latent_tb 36 · active_latent_tb 7 |
| Unboxed TB image | 1 (`tb1199`), withheld under the `uncertain_withheld` policy |
| Source format | PNG (all 8,400, per the C04 v0 validation report) |

**Labels:** ground truth is released for train and val only. TB category comes from the box
annotations (active / latent / both); `healthy` and `sick_non_tb` come from the folder.

**Open points:**
- The team reports 3,302 files under the test folder versus 2,800 official test images
  (TA-07a). P1 has not checked this; any look at the official test set needs team approval.
- Licence statements conflict: the project page says CC BY 4.0 for the data, while the
  annotation files label every image CC BY-NC-SA 2.0 (reported by P2). CC BY-NC-SA is treated
  as binding until TA-17 is decided. See the evidence file.
- The archive's `all_*` annotation lists also cover 576 images under `imgs/extra/`, 400 of them
  Montgomery and Shenzhen (reported by P2). C01 v0 uses only the 8,400 core train+val
  images. Because Montgomery and Shenzhen are the external test set (C02), no `imgs/extra/`
  image may enter training or development.

## 3. C01 split manifest

| Version | Status | Where |
|---|---|---|
| v0 | generated and validated locally (5,940 train · 660 development · 900 calibration · 900 internal_test; seed proposed, not locked) | CSV kept local; validation report `artifacts/p1/c01_v0_validation.json` |
| v1 | built 2026-12-11 by conservative exclusion: 5,940 train · 642 development · 869 calibration · 872 internal_test · 77 excluded_duplicate; SHA-256 `05b67b4d…9c8d7c` (D01, D02) | CSV kept local; build report `artifacts/p1/c01_v1_report.json` |

Sealed splits (`internal_test`, `challenge_test`, `external_test`) are read only through the P4
gate token (`tbcore.guard`). `excluded_duplicate` rows (C01 v1) are never used.

## 4. Shenzhen and Montgomery (C02)

**Source:** Jaeger et al. 2014, *Quant Imaging Med Surg* (PMC4256233). The NLM
download pages returned HTTP 403 on 2026-12-03.

| | Shenzhen | Montgomery |
|---|---|---|
| File name template | `CHNCXR_####_X.png` | `MCUCXR_####_X.png` |
| Label digit X | 0 normal, 1 abnormal (TB) | 0 normal, 1 abnormal (TB) |
| Count in the 2014 paper | 662 (326 normal, 336 TB) | 138 (80 normal, 58 TB) |
| Size in the paper | about 3K × 3K, varies | 4,020×4,892 or 4,892×4,020, 12-bit PNG |
| Extras | clinical-reading `.txt` per image | `.txt` readings; lung masks in `leftMask/`, `rightMask/` |

**Builder:** `python -m p1_data.external --raw-root data/raw` writes C02 and
`artifacts/p1/c02_v1_validation.json`. It reads file names and image headers only, skips
mask folders, fails on any unexpected PNG name or duplicate ID, and reports the 2014 paper
counts next to the actual counts. **Built 2026-12-14** from a fresh download of the public NLM
bucket (`scripts/fetch_nlm_external.py`): 800 rows, Shenzhen 662 (326/336), Montgomery 138 (80/58),
equal to the 2014 paper; SHA-256 `3f2c51db…5be4aa1`; report `artifacts/p1/c02_v1_validation.json`;
recorded in D04. The raw root links `shenzhen/` and `montgomery/` to the NLM folder names. Pixel access for evaluation goes through
`p1_data.external.ExternalReader`, which requires the `external_test` gate token.

**Terms:** no named licence was found. The paper asks requesters not to share the datasets
outside their research group and organisation, and to attribute NLM/NIH and cite.

**Prior exposure (reported by P2, 2026-12-03; not checked by P1):**
- P2 used separately downloaded NLM copies (662 Shenzhen + 138 Montgomery = 800 images) for
  external validation during development.
- Two P2 research runs fitted on them: R15 refit thresholds and heads on halves of
  Shenzhen/Montgomery (site-adaptation benchmark), and R19 used TBX11K + Shenzhen +
  Montgomery as training sources. Neither was adopted, and neither is in a served bundle.
- **The served configuration was influenced by these sets:** P2's served v2 setup
  (lungs-only masking and healthy-only negatives) was chosen partly on Shenzhen and Montgomery
  results (`docs/p2_hard_negatives.md`, `scripts/p2_36_cross_dataset_pooling.py` on `atul`).
  The 12×12 grid and max aggregator were chosen on the Vietnam tuning set, and D08/D09 on
  C01 development only.
- No P2 decision record (D06–D15) cites Shenzhen, Montgomery or DA/DB. The D13 OOD-gate
  evidence includes Shenzhen and Montgomery rows (flag rates 5.0% / 26.8%).
- Exploratory numbers on these sets appear in P2 documents, the served bundle's
  `known_external` metadata and the paper and report drafts. The DA/DB images
  (`imgs/extra/` da+db) were also used in P2 analyses (R4, p2_26).
- **Consequence:** Shenzhen, Montgomery and DA/DB are **exposed for every P2 model,
  including the served configuration**, so C02 can't be presented as an unseen external test
  for the P2 classifier. How C02 is used and reported in the sealed evaluation is a
  P4/team decision (open).
- The TBX11K archive's `imgs/extra/` folder also holds 400 Montgomery/Shenzhen images. P2
  reports that only one P2 file contains them: the images-only embedding file used for the
  C17 duplicate search, which runs with `--restrict-to-c01`.

**Folder names:** the builder expects `<raw-root>/shenzhen/` and `<raw-root>/montgomery/`.
P2's copies are under `Shenzhen-Hospital-CXR-Set/` and `Montgomery-County-CXR-Set/`. Rename,
link or copy these folders before building, and never point the builder at `imgs/extra/`.

## 5. What is and is not in the repository

| Committed | Never committed |
|---|---|
| P1 code and tests; validation reports (aggregates only); synthetic mocks under `mock/data/` | raw images, the C04 image store, DICOMs, model weights, anything containing patient data |
| | P1-07 review material (pair lists, ledgers, review packets) until the review protocol (R-7, neutral IDs) is approved |

The C01 CSV is committed only once a version is approved for sharing (the repository layout
expects it under `data/splits/`).
