# P4 coordination update — 2026-12-03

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

## Local P4 verification (2026-12-11)

- The 37 P4 files from the handover archive were pushed to `kunal` as `6f1151b307597fe59849e79202c96258e5552980` on top of `270a4bd`. A synthetic verification run used the pushed commit with the matching P1 store and P2 scorer test fixture in a temporary checkout. The focused P4, `tbcore` and P2 sealed-scorer suites returned 243 passed and two skipped. The pushed P4-only branch still requires those companion changes for the integration tests to pass.
- **D24 baseline repeat.** Use the repeat only to describe run-to-run variation. Report each baseline run's seed, AP50 and the absolute AP50 gap. Keep the prespecified baseline in the paired D21 comparison. The gap has no role in arm eligibility, promotion, confidence intervals, or selection of which baseline run to report.
- **Remaining evidence.** The approved C01 v1 and real C04 v0 store are unavailable in this checkout. D21 sign-off and TA-36 agreement remain open. The exposure audit establishes token issuance only. Retain `unsure` for `internal_test` and `challenge_test` pending personal confirmation. Batch-01 verdicts and any adjudication remain separate human review steps.
