# P4 coordination update — 2026-12-03

> Historical planning notes. The [current decision procedure](../decisions/README.md) supersedes earlier guide sign-off instructions.

## Completed in this worktree

- CI now uses Python 3.11 and runs on `main`, legacy `p1`–`p4`, named team branches, and `codex/**` branches.
- The R1 adapter accepts the published `OK` status (including enum-valued statuses) and rejects other or missing statuses. It no longer fabricates a gray placeholder image when no R1 provider is configured.
- C02 decision: Shenzhen, Montgomery and DA/DB are exposed for P2 and cannot support a blind external-test claim. Vietnam is also exposed. Omit these cohorts from blind external-test tables; report the exposure as a limitation. Any use as previously seen exploratory results must be labelled. A new untouched cohort requires a separately approved protocol before use.

## Decisions and reviews still required

- D21 remains unlocked pending guide review. The P3 branch currently needs to consume the derived seed and shared draw-file/hash protocol specified by D21 before any real comparison.
- D24 remains a P3 draft pending team approval of the decision registry and gate extension, P1 input verification, and the runtime/interface review.
- D16–D19 remain unresolved historical records. P3 owns the replacement evidence and records. Existing `reviewed_by: p4`, guide acknowledgement, and `c0ffee1` fields are not valid approvals or provenance. P4 review will be recorded only after inspecting the new evidence; the guide provides the required scientific acknowledgements.
- D20 is P3-owned. The licence record must distinguish code licences from pretrained-weight and dataset terms. Its existing placeholder lock and hash are not valid. P3 should provide pinned licence files and hashes; P4 can review provenance, and the guide should acknowledge if required by the project process.
- Guide 40-case review should be scheduled after integrated outputs and the reviewed D19 protocol are ready. P3 prepares the case set and evidence index; guide records the review; P4 reviews the audit trail.
- P1-07, D06 authorization/lock, neutral-ID handling, and official-test duplicate checking remain subject to their existing approvals and holds.

## Gate and sealed-run boundary

P4 will review integrated outputs and CI evidence. A sealed token may be issued only after the gate accepts all required decision records, evidence, provenance, and approvals. This note does not authorize a token or sealed evaluation.

## C01 exposure decision for team review (2026-12-04)

**Status:** P4 accepted P1–P5 in Tharun's follow-up proposal. Team approval remains pending. Atul's audit records a 14 October rehearsal that scored the 901-image provisional `internal_test` partition. His analyses also used the provisional 899-image `calibration` partition. Tharun's C01 v0 validation records 900 images in each partition. The exact per-image exposure provenance still needs the publication-time check described below. [P2 exposure audit, sections 2–3 and 8](https://github.com/gundatharuntej2006-hue/cv_proj/blob/763fc8a3467be9171b6d45ed5d8e3f6090dc1670/artifacts/active_tb_label_raydino_20261024_1254/PHASE0_STATE_AND_PROVENANCE.md) · [P1 split record, section 3](https://github.com/gundatharuntej2006-hue/cv_proj/blob/40e447ba36b675ce76827709ad85160dd9841524/docs/p1_datasets.md#3-c01-split-manifest)

- **Calibration.** Label the provisional and v0 results as historical or exploratory. The current decision records call for D22 temperature fitting on `development` and D23 threshold fitting on `calibration`. Use matching C01 v1 and C08 outputs once approved, record prior use, and distinguish calibration metrics from independent test claims.
- **Internal test.** Hold the blind claim and sealed run pending the exposure review. Keep the October rehearsal out of confirmatory tables and disclose it as prior scoring. Carry exposure forward for the same images and confirmed duplicate groups across split versions. If the team cannot substantiate an untouched cohort, report the limitation and omit blind internal-test results until an untouched cohort has an approved protocol.
- **Evidence and approval.** Tharun and Atul should compare the split manifests and confirmed duplicate groups using existing authorized access, without opening images or scoring cases. Record manifest versions, full SHA-256 hashes, any uncertainty about the rehearsal manifest, and aggregate counts of known or uncertain overlap for each candidate v1 partition. P4 reviews the evidence with the team and records the approved disposition before any sealed evaluation.

### Follow-up on Tharun’s C01 v1 proposal (2026-12-04)

- Tharun’s proposal reports that P2’s models trained on the official train partition and scored all 1,800 official validation images across provisional calibration and internal test. P2’s internal-test results are therefore previously seen regardless of reassignment within those partitions. The proposal calls for P2 to repeat the image-ID exposure check against the published C01 v1 manifest SHA-256. The challenge test remains subject to TA-07a reconciliation and separate written approval before any official-test duplicate or content check.
- Proposal P3 currently says D22 fits on C08 from `calibration`. Correct this wording to reflect D22 on `development` and D23 on `calibration`, unless the team formally revises the fitting protocol. Calibration C08 export remains a team decision. See [D22](../decisions/p4_temperature.json) and [D23](../decisions/p4_triage_thresholds.json).
- P4’s personal exposure declaration was pending at this point. The gate audit records an explicit mock dry run and three later `internal_test` token issuances. The later entries do not establish token consumption or case-level access. See the [gate audit](p4_gate_audit.md) and [current P4 declaration](#p4-personal-exposure-declaration-2026-12-11).

## Local P4 verification (2026-12-11)

- The 37 P4 files from the handover archive were pushed to `kunal` as `6f1151b307597fe59849e79202c96258e5552980` on top of `270a4bd`. A synthetic verification run used the pushed commit with the matching P1 store and P2 scorer test fixture in a temporary checkout. The focused P4, `tbcore` and P2 sealed-scorer suites returned 243 passed and two skipped. The pushed P4-only branch still requires those companion changes for the integration tests to pass.
- **D24 baseline repeat.** Use the repeat only to describe run-to-run variation. Report each baseline run's seed, AP50 and the absolute AP50 gap. Keep the prespecified baseline in the paired D21 comparison. The gap has no role in arm eligibility, promotion, confidence intervals, or selection of which baseline run to report.
- **Remaining evidence.** The approved C01 v1 and real C04 v0 store are unavailable in this checkout. D21 sign-off and TA-36 agreement remain open. The exposure audit establishes token issuance only. Both sealed splits were marked `unsure` at this checkpoint. Batch-01 verdicts and any adjudication remain separate human review steps.

## P4 personal exposure declaration (2026-12-11)

Kunal confirmed that he is **unsure** whether he had image- or case-level access or scored cases in either split.

| Split | P4 declaration |
|---|---|
| `internal_test` | Unsure |
| `challenge_test` | Unsure |

This records Kunal's declaration as given. The exposure reconciliation must account for this uncertainty before a sealed-read sign-off.
