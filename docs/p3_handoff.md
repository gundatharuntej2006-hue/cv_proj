# P3 review handoff · 4 December 2026

**Owner:** Ritika (P3). **Integration reviewer:** Kunal (P4).

The handoff uses the local `ritika` working tree based on
`1ee6322d4d07dc369c024489614b44ad801c861a`. The review changes are prepared on
`p3/review-handoff` in an isolated repository. The
[Git review bundle](../artifacts/p3/handoff/p3-review-20261204.bundle) contains
three commits covering detector work, regional explanations and R4 operations,
and the handoff documentation and synthetic evidence. To inspect the commits
from a checkout with the base commit, import them into a separate branch.

```powershell
git bundle verify artifacts/p3/handoff/p3-review-20261204.bundle
git fetch ./artifacts/p3/handoff/p3-review-20261204.bundle refs/heads/p3/review-handoff:refs/heads/p3/review-handoff
git log --oneline 1ee6322..p3/review-handoff
```

The published D24 protocol and decision draft are at
[`0c987d8`](https://github.com/gundatharuntej2006-hue/cv_proj/commit/0c987d8b394cb8319584c6ec84f256758893d462).
Record the reviewed commit and CI status when the local changes are submitted.

## What to review

| Area | Review material |
|---|---|
| D24 and the detector | [Protocol and gate proposal](p3_detector_preprocessing_protocol.md), [decision draft](../decisions/p3_detector_preprocessing.json), release-index reader, C06 geometry checks, paired comparison, checkpointing, C10 and the [detector report](../report/p3_detector.md) |
| D16–D20 evidence | [Decision-history review](p3_decision_history_conflict.md), detector selection and threshold tooling, [regional D19 protocol](p3_regional_protocol_draft.md), [D-FINE licence evidence](p3_dfine_feasibility.md), and the [explainability report](../report/p3_explainability.md) |
| R4, C11/C15 and E6 | [Shared orchestrator changes](../src/p4_pipeline/orchestrator.py), [development report runner](../src/p3_ops/development_reports.py), [private guide packet](p3_gradcam_review.md), [E6 runbook](p3_latency_e6.md), and the [operations report](../report/p3_operations.md) |

The [report evidence checklist](../report/p3_numbers_checklist.md) maps
completed measurements and open results to their sources.

Review the shared orchestrator changes with P4. Include source, test fixtures,
review documentation and verified synthetic evidence in the P3 review diff.
Keep real inputs, checkpoints and case-level outputs on approved storage.

## Reproducible evidence

| Evidence | Verified result and reproduction |
|---|---|
| Synthetic Kaggle T4 | Both D-FINE-S sizes passed at common batch 16. Timed reserved memory peaked at 8.60 GB (512) and 11.75 GB (640). The feasibility notebook and the exact raw JSON/CSV hashes are in the [feasibility record](p3_dfine_feasibility.md). The rerun used the recorded code snapshot and fallback seed helper. |
| Kaggle-to-Drive recovery | Part B run `killtest_B_2026-12-03` on Kaggle CPU recovered epoch 6, resumed at 7, finished at 19, and passed with 1 epoch lost. Follow [section 10](p3_kaggle_runbook.md) to reproduce the test. |
| P1 mock release | From [`aae541b`](https://github.com/gundatharuntej2006-hue/cv_proj/commit/aae541b627e8e14446766815984f7250fed62159), all 19 indexed file hashes, 14 PNG hashes, the decoded C04 pixel digest and declared provenance links matched. Train and development loaded the full view and all four crop margins. The development fallback remained full frame, and the calibration full-image boxes loaded. |

### Local regression checks

Use the project dependencies in [base](../requirements/base.txt),
[P1](../requirements/p1.txt) and [P3](../requirements/p3.txt). Fetch the pinned
D-FINE submodule at `956d1709314c2c6a4df6f34de232054578a7449f` before
running the training smoke tests. Use a temporary directory outside OneDrive.

```powershell
git submodule update --init third_party/D-FINE
$env:PYTHONPATH = 'src'
python -m pytest tests/p3_decisions tests/p3_det tests/p3_ops tests/p3_xai -q --tb=short -ra
python -m pytest tests/p4_pipeline/test_orchestrator.py tests/tbcore/test_validators.py -q --tb=short
```

On Windows 11 with Python 3.14.0, pytest 9.1.1 and CPU PyTorch 2.14.1,
the P3 run collected 408 checks. It passed 403, skipped 4, and found a
fixture that used crop-space boxes in a full-image file. The fixture now
uses original full-image coordinates. Both full-image evaluation checks
passed on rerun, covering the one earlier failure. The skips were two
CUDA checks and two checks whose optional conditions did not apply.
The shared R4 and contract-validator run passed all 8 checks locally.

To reproduce the P1 producer-side mock checks, use a separate
`tharun` checkout pinned to `aae541b` and run
`python -m pytest tests/test_p1_mocks.py` from that checkout. For P3
loader verification, point `TB_DATA_ROOT` at that checkout and set
`TB_MOCK=1`. The loader follows `mock/data/releases/CURRENT` and checks
indexed file hashes when reading. The local regression command above
also checks the mock release pointer with a generated fixture.

The read-only study preflight (`python -m p3_ops.preflight --stage study`)
verified the pinned D-FINE checkout and the 512 schedule. It flagged the
unavailable real P1 release index, D21's missing or placeholder commit and
the CPU-only local PyTorch environment.

## Six-item execution check

The focused synthetic run passed 93 checks and skipped one check for
unfilled feasibility settings because the settings are already populated.
The published P1 mock release was independently rechecked against its file
hashes, pixel digest, provenance and loader expectations.

| Step | Completed locally | Still needed for real acceptance |
|---|---|---|
| 3.1, 3.8, 3.9 · Review and handoff | Grouped changes into review commits and checked the D20 evidence, rule-history guards and R4 contract tests. | Team D24 approval, Kunal's B4 and R4 reviews, guide D20 acknowledgement, real results and CI. |
| 3.2 · Loader validation | Verified the mock release and the full-image/fallback handling. | Approved P1 release index plus verified C01 v1, C04 and original C06. Crop inputs are conditional on approved arms. |
| 3.4 · D24 study | Verified paired comparison, promotion rule, canonical D21 draw handling and profiling on fixtures. | Approved study arms, an approved D21 record with commit, the verified release and authorised GPU compute. |
| 3.5 · Detector decisions | Verified size comparison, checkpoint selection, threshold preparation and history guards on fixtures. | D24 selection, B4 resolution and D16/D17 preregistration, Atul's two completed training runs, and guide D18 acknowledgement. |
| 3.6 · Grad-CAM | Verified regional parity plumbing and hashed guide-packet generation on fixtures. | Refrozen P2 bundle, reviewed development C12/C10, real Grad-CAM/VRAM evidence and signed guide review. |
| 3.7 · Real outputs and E6 | Verified R4 integration, PDF/C15 generation and aggregate timing/provenance on fixtures. Tharun authorised GPU and CPU data access. | Reviewed real R4 and P1 inputs, real outputs/dashboard checks, Atul's laptop slot and both timing runs. |

## Acceptance evidence still due

| Before closing | Evidence and owner |
|---|---|
| D24 study | Tharun supplies the approved, hash-verified C01 v1 release, C04 and original C06, with C05 and cropped C06 if an arm needs them. Kunal and the guide close D21. The team records D24 arm and registry/gate approval. Ritika produces paired development comparisons, runtime/interface measurements and the review record. |
| Real detector runs | The team agrees the R-7 amendment, including checkpoint handling for Atul's private Kaggle runs. Tharun supplies the verified train/development extract and approved file list. Atul schedules both sizes at batch 16 with the agreed pause/resume plan. Ritika and Kunal settle B4 and D16/D17 preregistration, then collect size, checkpoint and threshold evidence with the guide's D18 acknowledgement. |
| Real D19 and guide review | Atul supplies the refrozen classifier bundle with its reviewed commit and hashes. P4 supplies reviewed development C12. Ritika produces score parity, randomisation, memory and localisation results and the hashed 40-case packet. The guide records findings and sign-off. |
| D20, integration and E6 | Kunal reviews D20 evidence and R4 integration. Obtain the guide's D20 acknowledgement. Ritika validates real C10/C11/C15 and PDFs. Atul runs GPU and CPU E6 after verified C01 v1, reviewed R4 and a laptop slot are ready. CPU E6 is authorised at `D:\tb-triage-e6\E6-CPU` with an 8 GB test limit. |
| Reports and sealed evaluation | Fill the open results from verified artifacts and signed reviews. Kunal validates the approved locks, gate and CI before issuing the sealed token. |
