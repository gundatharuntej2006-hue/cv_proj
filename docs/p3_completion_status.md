# Role 3 completion status — 2026-11-20

> Historical planning notes. The [current decision procedure](../decisions/README.md) supersedes earlier guide sign-off instructions.

See the [4 December P3 review handoff](p3_handoff.md) for reproduction commands,
verified evidence and the acceptance items still due.

## 3 December worklist

| Item | Status and remaining dependency |
| --- | --- |
| 3.1 D24 publication and approval | The D24 draft and protocol were published on `ritika` at [`0c987d8`](https://github.com/gundatharuntej2006-hue/cv_proj/commit/0c987d8b394cb8319584c6ec84f256758893d462). The team review request is recorded on [PR #4](https://github.com/gundatharuntej2006-hue/cv_proj/pull/4#issuecomment-7371234614). Explicit TA-31(a) approval is pending. |
| 3.2 Detector loader | The loader reads D24 independently of P2. Under `TB_MOCK=1` it follows Tharun's draft `CURRENT` pointer and resolves mock index v3. Verified 19 indexed file hashes, 14 PNGs, the full and four crop views on train/development, full calibration boxes and the development fallback on `aae541b`. The approved real release format and handoff remain pending. |
| 3.3 Feasibility | Verified batch-16 T4 rerun passed the 14 GB limit at both sizes. Atul will launch both sizes on his Kaggle account. The R-7 amendment v2 specifies private train/development uploads and read-only reattachment of private notebook outputs for the 60 + 15 epoch schedule. It takes effect after all four replies are recorded. The hash-verified C01 v1 extract and D21/D24 approvals remain pending. |
| 3.4 D24 study | The comparison supports the full matrix and an explicitly reviewed subset in the same order. Reviewable release runs require locked D21 settings and canonical draws. C01 v1, C04 and the original and applicable cropped C06 boxes are pending. |
| 3.5 D16–D18 | The D16/D17 tool criteria now refer to D24. P4 still needs to agree the history disposition before the reviewed pre-registration commits. Both size runs, threshold results and guide sign-off are pending. |
| 3.6 D19 | The regional CLI supports parity, randomisation and approved development C11 export. The guide-review renderer supports the regional bundle. The C01 v1 refreeze, development C12, real checks and guide review are pending. |
| 3.7 Development outputs and E6 | C10 and C11 exporters, C15 and PDF generation, and E6 are wired for real inputs. Run `python -m p3_ops.development_reports --orchestrator-factory <module>:<factory> --out <new-output-dir>` with the configured R4 pipeline and verified release. The real artifacts and CPU/GPU measurements are pending. |
| 3.8 D20 and B4 | The D-FINE licence digest uses the pinned Git blob. D20 owner review and lock, P4's acceptance of the historical disposition, and review of the R4 D24 input provider are pending. |
| 3.9 Reports | The detector report references D24 and the explainability report identifies the proposed regional target. Results fields await real runs and signed reviews. |
| 3.10 Extensions | [Preparation for RT-DETRv2 and lesion segmentation](p3_p1_07_and_extensions.md#310-optional-extensions-after-the-core-work) is ready for after core work. |

### Atul's follow-up

- Atul reports the P2 C01 rerun command, provisional C08 export, D06 v5
  patches, D13 draft, C01 v0 exposure record and corrected attribution note
  are pushed at `763fc8a`. After the hash-verified C01 v1 release, he will
  rerun P2 and send the reviewed v2 bundle commit, model ID, local path
  and hashes for `bundle.json`, `head.npz` and `fusion.json`.
- P3 owes Atul the reviewed R4 pipeline commit and the approved D24 arm
  count. The local R4 changes passed synthetic checks and are in the P3
  review handoff. Kunal's review and confirmation of the real factory are
  pending. Send Atul the arm count once the team approves the study scope
  and P1 confirms which inputs it can supply. For two arms, use the first
  real run to confirm whether one quota week is feasible. Plan two weeks
  for three or four arms.
- P2's merge and D06 lock still depend on PR #4 and P1-07 closeout. The
  team still needs to record the disposition of the exposed C01 v0
  calibration and internal-test images before using those cohorts in
  evaluation.
- On 4 December, Atul confirmed his Kaggle account and launch ownership for
  the 60 + 15 epoch plan (about 14.9 GPU hours). His reported 30-hour weekly
  quota resets Saturdays at 05:30 IST. Dates depend on C01 v1 and D21/D24
  approval. Real uploads require the agreed R-7 amendment and P1's approved
  file list and hashes.
- Tharun authorised CPU E6 on Atul's Windows 11 laptop on 4 December,
  with the 8 GB test limit and local output at `D:\tb-triage-e6\E6-CPU`.
  Atul will use his existing TBX11K copy and the verified C01 v1
  development split for 3 warm-ups and 100 measured cases. Share only
  aggregate timing, peak process memory, C01 version and pipeline commit.
  The measurement waits for the release, reviewed R4 and a laptop slot.
  The separate Kaggle amendment proposal is awaiting team agreement.
- Atul reran both T4 sizes at batch 16 with the original code snapshot.
  The raw JSON and CSV hashes were verified. Both sizes passed and the
  [training schedule](p3_dfine_feasibility.md)
  was filled from the timings.
- In [`cb26091`](https://github.com/gundatharuntej2006-hue/cv_proj/commit/cb26091f41210ef93495eb33e877125b99485f22),
  the provisional `radino_regional_g12_max_bin` metadata identifies
  Shenzhen, Montgomery and Vietnam TUNE/REPORT as previously seen. The
  committed `bundle.json` bytes have SHA-256
  `4387dc50cc6c1a5c672a95db40891765ebfda9a73f985f6a8e0603ade4af2ebb`.
  The commit does not modify `head.npz` or `fusion.json`. The final D19
  handoff still needs the C01 v1 refreeze and checksums of the exact
  delivered files. Hash the bytes from that handoff, since Git checkout
  line-ending conversion can change the JSON digest.
- Atul forwarded the D24 input, C06, mock and E6 questions to Tharun.
  Tharun recorded Ritika's Batch-01 exposure confirmation and the rev 4 votes.

### Kunal's review update

- P4 supports the proposed D24 arms when approved and available, with the
  full-image CLAHE-off baseline and any subset declared before training.
  Team approval, reviewed D21, and the scoped PR #4 follow-up are pending.
- The older D16–D19 entries stay in Git as unsupported drafts or unverified
  results. The prospective rules need a reviewed registration boundary.
  D18 remains unset and unlocked. D20 lists code, weights and dataset terms
  separately, with review and guide acknowledgement still due.
- Kunal approved CCR-001 v3 in principle. The supplied file matches
  SHA-256 `627762b6525ea71ec7516c343fddccc461fb8065fef61f95a276c92b10334666`.
  Tharun prepared the filing commit for PR #5. Review the filed CCR,
  C06 spec and validators together for the P1/P3/P4 sign-offs.
- R4 interface review uses `main@b8b4678` and `ritika@0c987d8`. The
  pinned P3 version sends a full frame to detector and Grad-CAM and
  passes real heatmaps and boxes to the overlay. The separate D24 input
  provider is in the later local P3 changes, so include it in the review.
  PR #6 is open. Pin the reviewed integrated commit and factory before
  real R4 verification.
- P3 supplies a proposed C12 from verified development with source, hashes
  and validation. Build it using `p4_stats.fit_triage.build_triage_table`
  after verified C08/C10, explicit case flags and approved D22/D23 arrive.
  P4 reviews the table before P3 builds the 40-case packet.
- P4 will read Atul's C08 schema. The P2 model remains provisional and
  outside D14. The exposed C01 v0 calibration/internal-test cohort needs
  a recorded team disposition before P2 evaluation or calibration C08 export.
  Sealed eligibility and token issuance require separate P4 approval.

### Tharun's release and review update

- Tharun confirmed that all four team members accepted all seven P1-07
  rev 4 items. C01 v1 still follows the Batch-01 licence gate and review
  work, then TA-01–04, TA-06 and TA-10–12. The recipient, location and
  transfer terms follow R-7. P1 will send the release index and SHA-256
  hashes with the approved handoff.
- CCR-001 v3 is in Tharun's prepared PR #5 filing change. P3 review and
  approval follow the joint review. Release index v3 is ready for sign-off, with Kunal to
  confirm the signatories. Tharun and Kunal will review the dashboard
  boxes, heatmap overlay and PDF after a real integrated case exists.
- Ritika's reviewer role covers Batch-01. Proposed TA-17a v4 replaces
  the USB transfer with separate, in-person viewing sessions on Atul's
  offline laptop. Atul keeps the mapping off the viewing device. Each
  viewer records packet hashes at session start and records verdicts
  independently by neutral ID. Kunal accepted v4 for Batch-01 only and
  confirmed that packet preparation waits for all four teammates'
  recorded ACCEPTs and the guide's acknowledgement of v4. The guide's
  earlier reported decision is background. Atul posts the mapping
  SHA-256 before the first session and keeps the mapping sealed through
  recorded adjudication. Kaggle R-7 v2 remains unapproved.

## Independent work and handoff order

The 3 December dependency matrix lists 3.10 as P3's only standalone row
and makes it conditional on time after the core work. The independent
portions of 3.2–3.9 are implemented locally. The code can check the release,
reproduce the D21 paired comparison on synthetic fixtures, prepare the
regional guide packet, and generate C10/C11/C15, PDFs and latency evidence
once the authorised development inputs and model providers are available.
The synthetic checks leave the real result fields open.

1. **P1-07 and the C01 release.** The rev 4 votes are complete. Follow the
   [Batch-01 viewing gate](p3_p1_07_and_extensions.md#batch-01-viewing-gate)
   before preparing or viewing review packets. Kunal confirms the
   TA-17a disposition. Tharun owns the governing D06 record, the final
   C01 manifest and the approved handoff location and recipient.
2. **P1 interface review in parallel.** P3 proposes file paths relative to
   the release root with SHA-256 hashes of the delivered bytes in the TA-34/35
   index. P3 needs the original C06 annotations for the training and
   development sets. C05 geometry and matching cropped C06 files are needed
   for approved crop arms. Review the actual C05 layout and the C06 CCR
   with Tharun and Kunal before recording approvals. C06 draft v2 describes
   crop files at the D24 study margin, endpoint clipping before computing
   box dimensions and area, and retaining and counting eligible fallbacks.
   Tharun will record TA-22 on the P1 side. Tharun supplied the
   [TA-36 reference hashes](p3_detector_preprocessing_protocol.md#ta-36-reference-hashes).
   Agree canonicalisation with Kunal.
3. **T4 feasibility and checkpoint recovery.** The synthetic T4 results and
   measured schedule are recorded. The Kaggle CPU Part B test passed after
   recovering the epoch 6 checkpoint from Drive and finishing at epoch 19.
   [Acceptance row](p3_kaggle_runbook.md#10-deliberate-kill-test-log-p3-02-acceptance-a-killed-session-resumes-losing--1-epoch)
4. **D24 evidence.** Agree the feasible arms and the D24 registry/gate
   change with the team. After the verified P1 data and guide-reviewed D21
   arrive, compare the arms on development. Use
   `python -m p3_det.profile_preprocessing --arm full-off --out <new-JSON>`
   to measure the candidate interface against C04/C05 and report exact
   pixel/crop agreement and latency. Add `--arm` for each agreed arm and
   `--bundle` for crop arms. This measures preprocessing and does not
   supply the final detector timing or E6 result.
5. **Detector and Grad-CAM.** Resolve B4 with Kunal and commit the reviewed
   criteria before collecting D16–D19 evidence. Lock D24 with the reviewed
   study. Train both sizes and obtain the actual D18 guide acknowledgement.
   Use Atul's refrozen bundle and P4's reviewed C12 to prepare the 40-case
   packet. Kunal or Tharun can book the guide slot for D18, D19/D20 and the
   review. Record the guide's findings and approvals after the session.
6. **Integration and closeout.** Tharun authorised the GPU E6 run on Atul's
   RTX 4050 under the terms below. Atul provides the GPU slot, Tharun
   confirms dashboard readiness, and
   Kunal reviews the orchestrator and integrated evidence. P3 verifies
   real outputs, the dashboard overlay/PDF, and CPU/GPU E6, fills the report
   from actual evidence, and submits the reviewed source and reproducible
   evidence for CI. P4 handles the approved sealed run after the gate passes.

## P1 authorisation and verification update — 2026-12-03

- **E6 GPU:** Tharun authorised 3 warm-up cases plus 100 measured cases on
  Atul's RTX 4050 from the C01 development split in Atul's existing TBX11K
  copy. This applies until R-7 is agreed. Images and per-image outputs stay
  on the laptop, with no OneDrive, cloud or USB copies. Share only aggregate
  timings with the C01 version and pipeline commit. The reviewed release,
  configured R4 pipeline and GPU slot are still needed for the measurement.
  The separate CPU authorisation was recorded on 4 December above.
  [E6 runbook](p3_latency_e6.md)
- **D06 v5:** Tharun reports verifying `4359f54` and `fd7484a` on Atul's
  branch against the authorised patches. All five hashes matched. The
  governing D06 record and C01 v1 release remain separate milestones.

## P1 and P2 handoff update — 2026-12-02

Atul confirmed that he can run the synthetic T4 notebook and return the raw
JSON/CSV and remaining GPU hours. The RTX 4050 is available by appointment
for detector timing, regional Grad-CAM VRAM and full-pipeline E6. Real inputs
and per-image artifacts stay on Atul's machine under R-7. The C01 v1 refreeze
handoff will include the reviewed commit, model ID, local bundle path and file
checksums. Drive recovery awaits Ritika's or a team account with a dedicated
Drive folder.

- **P1 (Tharun, reported):** the agreed C01 transfer method is out-of-band.
  Transfer remains pending confirmation of the recipient, private channel,
  licence terms, and any external GPU upload. C01 and C04–C06 have no
  confirmed handoff paths or checksums. P1-07 is on hold, including duplicate
  verdicts, neutral-ID mapping, and batch-01 blinding decisions.
- **P2 (Atul, reported):** the v2 regional classifier at
  [commit 8013b42](https://github.com/gundatharuntej2006-hue/cv_proj/commit/8013b42a7052809bee38132ba81ddf6d72a11ae0)
  is the provisional P3 target. The bundle awaits C01 v1, a refreeze, and
  review. The Git head bytes match Atul's checksum. The two JSON checksums
  match after applying Windows CRLF line endings. The regional D19 draft
  specifies the pre-fusion ensemble logit as its target.
- **D06:** tracked `decisions/p2_dedup_threshold.json` shows `locked: true`
  on both `main` and `8013b42`. Atul reports the proposed v4 patch is
  uncommitted and awaits authorization. The team still needs to identify the
  governing record.
- **GPU:** Atul completed two [local synthetic memory
  probes](p3_dfine_feasibility.md#local-rtx-4050-memory-probe) on an RTX 4050.
  Batch 8 was the largest tested batch within the 5.5 GB budget at both
  sizes, with 3.945 GB at 512 and 5.358 GB at 640. Batch 12 exceeded the budget
  at both sizes. The T4 acceptance run and authorization for any external
  transfer of real data remain pending.
- **Local verification:** 130 integration checks passed with the project validators,
  and 71 feasibility and checkpoint checks passed. The refreshed code-only Kaggle
  bundle contains a verified hash manifest. The T4 notebook records the snapshot
  hash with its raw output. The recovery notebook preserves the same run name
  across sessions and verifies the Drive checkpoint before attempting recovery.

## Earlier status — 2026-11-20

Tharun confirmed receipt of Atul's C17 v1 candidates for C01 v0. He reports
that the ledgers and evidence for 72 cross-split candidates and 88 within-split
pairs were independently validated and committed. Visual review of all 160
pairs is pending, along with duplicate verdicts and the C01 v1 split.

Tharun reports that C01 v0 and the C04 v0 baseline of 8,400 processed
512 × 512 images and its manifest are prepared. The private handoff path is
pending. P1 is still checking C05, C06 and the original full-image lesion
annotations. See the [18 November dependency update](p3_p1_dependency_update_20261118.md)
for the provisional-development scope under H4. P4's
[draft governance PR](https://github.com/gundatharuntej2006-hue/cv_proj/pull/4) keeps sealed
evaluation on hold while owners review the legacy decision records.

## Detector preprocessing study

[Draft P3 Detector Preprocessing Protocol](p3_detector_preprocessing_protocol.md)
records Tharun's offer of the C01 v0 and non-CLAHE C04 v0 baseline and the
selection rule and simplicity order confirmed by P4. P4's proposed 2,000
replicates and base seed 42 await D21 approval. The D24 analysis derives its
PCG64 seed from that base seed and the analysis ID. The private handoff path and the
original annotation inventory are pending.

[P2's original D08/D09 sweep note](https://github.com/gundatharuntej2006-hue/cv_proj/blob/atul/docs/p2_d08_d09_recommendation.md)
covers the previous split. Atul reports that the C01 v0 development rerun
proposes CLAHE off and a 0.00 lung-crop margin for classification, pending
review. The frozen P2 serving bundles still use full images. P3's final
training remains on hold until the team approves the independent detector protocol.

P3 can run a provisional detector comparison with explicit full-image or lung
crop input and CLAHE on or off. With the project dependencies installed and
`PYTHONPATH=src`, these commands exercise the workflow with synthetic data.
The real comparison still requires the verified P1 handoff and D21 approval.

```sh
python -m p3_det.train --config dfine_512.yaml --smoke --smoke-dir scratch/full-off --ablation-view full --ablation-clahe off
python -m p3_det.train --config dfine_512.yaml --smoke --smoke-dir scratch/lung-off --ablation-view lung --ablation-margin 0.10 --ablation-clahe off
```

For a reviewed study, set `TB_DATA_ROOT` and the
[P1 release index](p3_detector_preprocessing_protocol.md#proposed-p1-release-index-interface),
use a measured schedule, and replace the smoke flags with
`--ablation-dir <experiment-directory>`.
Keep the configuration, seed, and verified split fixed across candidates. Full-frame training
requires the original train annotations. Lung-crop candidates require C05 and
the C06 files for the requested margin. Every candidate uses the original
development annotations for scoring, including lesions outside the crop.
Output includes candidate settings, cohort counts, input hashes, and detections.
The tool refuses checkpoint resume if the input contracts or artifact format
change. `python -m p3_det.compare_preprocessing` reports paired development
AP50 and confidence intervals from completed, comparable runs. D16–D18 tools
reject these experimental runs.

The latest implementation changes, verification and outstanding acceptance inputs are in
[the 2026-11-17 progress record](p3_implementation_progress_20261117.md).
The October final verdict and blocker lists are historical.
Implementation fixes do not constitute trained-model results or clinical validation.
Verification evidence is in [the fix verification record](p3_fix_verification_20261103.md).

The 19 November automation pass passed 69 focused tests and validated synthetic
C10, C11, and C15 outputs. Both 512 and 640 completed the CPU feasibility smoke
and separate two-epoch synthetic training runs. A local CPU process killed after
epoch 1 resumed at epoch 2 and matched the uninterrupted run's final weights.
The later Kaggle T4 feasibility and Part B recovery runs are recorded above.
No CPU smoke results were used to fill the final schedules.

## Priority order and remaining acceptance evidence

| Priority | Work | Implemented here | Still required |
|---|---|---|---|
| 1 | Training prerequisites | Read-only `python -m p3_ops.preflight`; pinned checkout; measured Kaggle T4 feasibility and configured common schedule | P1 C01/C04/C06 and original full-image boxes, C05 and cropped C06 if an approved arm needs them, and real 512/640 training runs |
| 2 | Detector selection | Existing D16/D17/D18 pre-registered rules retained; real loader still verifies locks and checkpoint SHA | Measured AP50 comparison, checkpoint, threshold results, guide acknowledgement, owner locks |
| 3 | Runtime integration | Fixed full512 input, separate box/score arrays, locked threshold, missing-detector handling, saved heatmaps and case-specific overlays in P4 orchestration | Real checkpoint and real model/data smoke run; team review of shared P4 changes |
| 4 | P2 v2 bridge | Opt-in lesion evidence and overlays, additive referral flag, existing P1 preprocessing functions reused, no classifier-score changes | Run with Atul's merged checkout and frozen bundle. Verify served classifier preprocessing and approved detector preprocessing independently on real images. |
| 5 | Explainability | Frozen encoders now support input gradients; differentiable regional v2/v3 adapter reproduces mean-of-seed-max score algebra and float16 feature rounding in tests | Revised D19 approval for regional model, actual score reproduction, randomisation sanity, VRAM, localisation tables, guide review |
| 6 | Shared contracts | Adapter supports actual P4 names; C10/C15 validated by P4, C11 by strict producer validator with explicit provenance | Real dataset/model exports |
| 7 | PDF/logging | C14 Pydantic objects supported; current shared disclaimer used; unavailable detector described honestly; synthetic legacy exporter produces an actual PDF | Real end-to-end case reports/logs and dashboard visual review |
| 8 | Sealed exports and E6 | Guarded one-shot C10/C11 runner, permanent token claims, failed-run record; nested Pydantic timings supported; unconfigured/mock default E6 refused | Every decision in the approved registry validly locked, real P2 provider, P4 token after gate and CI approval, authorised one-shot runs, full GPU/CPU measurements |
| 9 | Final handover | Kaggle Part B recovery result recorded | Real report numbers, signed guide minutes, integrated team handoff |

**No D16–D20 lock or guide acknowledgement was fabricated. No sealed evaluation was run.**

**Additional research blocker:** D16–D19 have conflicting older locked records in the team history.
See [the decision-history review](p3_decision_history_conflict.md). Result tools now refuse that conflict;
it must be resolved explicitly before new results can be recorded as pre-registered evidence.

## Current environment

- P3 environment reports PyTorch 2.14.1+cpu and CUDA unavailable. `nvidia-smi` is not on PATH.
- Data splits, processed manifest, lung ROI and original box files are absent from this checkout.
- D08/D09 are provisional classifier decisions. Final detector training reads
  D24 from the reviewed decisions and requires the verified P1 release.
- Both candidate configurations use batch 16 and 75 epochs. Atul agreed to
  the checkpoint split on his account. Confirm remaining quota at scheduling.
- D-FINE local checkout was verified at `956d1709314c2c6a4df6f34de232054578a7449f` with no tracked modifications.
- The D-FINE checkout is registered and published on `ritika` as a pinned submodule.
- Atul's current branch was fetched for interface inspection; it was not merged into Ritika's branch.
- The missing frozen methodology/proposal sources were restored byte-for-byte from local baseline `main`
  so existing report citations resolve. Their content was not revised.

## Run the remaining work

Use a Python environment with base and P3 requirements installed and `PYTHONPATH=src`.

1. Run `python -m p3_ops.preflight`. This is read-only and returns 2 while prerequisites are missing.
   For the preprocessing study before D24 selection, use `--stage study`.
   Add `--study-crop` if the reviewed study includes crop arms. This checks
   the required release-file hashes, locked D21 settings and measured 512 schedule.
2. Supply P1's definitive C01, C04, C05, C06 and uncropped full-image annotation files in their contract paths.
   Agree in writing on the detector candidate settings, comparison rule, and where the decision will be recorded.
3. Use the recorded T4 feasibility and Part B recovery results. Repeat feasibility if the training
   hardware or workload changes.
4. Confirm approved real-data access before starting the actual training jobs.
5. After D24 is approved and the decision history is resolved, train both sizes under identical schedules.
   Follow the selection commands in the runbook with their pre-registration checks.
6. Select D16/D17/D18, obtain guide acknowledgement, and have owners lock the decisions. Verify the downloaded checkpoint SHA. Export development/calibration C10.
7. Integrate with Atul's checkout using `python -m p3_ops.serve_v2 --p2-root <checkout>`. The launcher requires a real locked detector and reuses the P1 ROI/CLAHE functions and P2 segmenter. Optional `--input-provider module:function` must return `(prepared_full512_uint8, locked_crop_box)`.
   Prepare local detector review sheets with `python -m p3_det.review_samples
   --out <new-private-directory>`. Review and record findings for all 50 cases
   in `selection.json` order. Keep the sheets and case IDs with the real data.
8. Run the [development score-parity check](p3_regional_protocol_draft.md) on the authorized P1 inputs and agree the revised D19 with P2, P4 and the guide. Keep the synthetic checks as software evidence.
9. After owner approval, reviewed code and decision commits, and all gate prerequisites, use `python -m p3_ops.sealed_run --split internal_test --model-id <registered-model> --raw-root <TBX11K-root>`; the internal_test C06 boxes are built and checked from `annotations/json/TBX11K_val.json` only after the token is claimed. For the reviewed regional v2 model, add `--regional-bundle <path>`. The runner checks the D19 model, target layer, and bundle hashes before consuming the existing P4 token. A failure permanently reserves that attempt. Challenge export requires the prior P3 internal run to be complete.
10. Configure all real R4 stages, then run E6 on 103 development inputs (3 warm-up, 100 timed)
    using the [E6 runbook](p3_latency_e6.md). Use the authorised RTX 4050 setup for GPU timing.
    Use the separately authorised CPU setup in a fresh process.

The supplied work plan assigns the backup demo recording to P1, not P3. Existing demo-script
drafts are preserved; they are not counted as a missing P3-17 task.

## Scientific reporting

- P2's 95.9% region-cell overlap on 49 development images is not D-FINE accuracy or Grad-CAM accuracy.
- P2 v2 returns logits and operating-point flags. Its detector bridge adds an independent review flag, not a calibrated TB/NOT_TB output.
- The image score is the mean of each seed's maximum region logit. In general, it is not the maximum of the seed-mean region map. A displayed mean-map argmax must not be described as explaining the complete ensemble exactly when seed argmax locations disagree.
- The published 95.9% result uses a specific preprocessing/patch-overlap definition. Plain geometric overlap between predicted detector boxes and a display cell is a different exploratory measure.
- Keep detector boxes separate from classifier training; the P2 box-supervision experiment was rejected.
- The internal test had a previous P2 rehearsal exposure and Vietnam REPORT is exposed. A new runner cannot turn either into an untouched cohort.
- RT-DETRv2 comparison and lesion segmentation remain optional extensions after the core work.

## Review scope

The user's request to fix all Role 3 gaps includes the necessary P3 integration changes in
`src/p4_pipeline/orchestrator.py`, the legacy demo regression, and isolated P4 gate/C16 validation tests.
The gate tests now use temporary synthetic decisions and assert refusal of unlocked decisions; no real
decision locks were changed. These shared changes need Kunal's
review before merging into `main`.
