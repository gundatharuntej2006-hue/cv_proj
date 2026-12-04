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

## C01 exposure decision for team review (2026-12-04)

**Status:** P4 proposal pending team agreement. Atul's audit records a 14 October rehearsal that scored the 901-image provisional `internal_test` partition. His analyses also used the provisional 899-image `calibration` partition. Tharun's C01 v0 validation records 900 images in each partition. The overlap with the rehearsed partition is unverified because P1's C01 v0 CSV is held locally. [P2 exposure audit, sections 2–3 and 8](https://github.com/gundatharuntej2006-hue/cv_proj/blob/763fc8a3467be9171b6d45ed5d8e3f6090dc1670/artifacts/active_tb_label_raydino_20261024_1254/PHASE0_STATE_AND_PROVENANCE.md) · [P1 split record, section 3](https://github.com/gundatharuntej2006-hue/cv_proj/blob/40e447ba36b675ce76827709ad85160dd9841524/docs/p1_datasets.md#3-c01-split-manifest)

- **Calibration.** Label the provisional and v0 results as historical or exploratory. Use the reviewed C01 v1 `calibration` split and its matching C08 outputs for D22/D23 under the approved fitting protocol. Record prior use and keep calibration metrics separate from independent test claims.
- **Internal test.** Hold the blind claim and sealed run pending the exposure review. Keep the October rehearsal out of confirmatory tables and disclose it as prior scoring. Carry exposure forward for the same images and confirmed duplicate groups across split versions. If the team cannot substantiate an untouched cohort, report the limitation and omit blind internal-test results until an untouched cohort has an approved protocol.
- **Evidence and approval.** Tharun and Atul should compare the split manifests and confirmed duplicate groups using existing authorized access, without opening images or scoring cases. Record manifest versions, full SHA-256 hashes, any uncertainty about the rehearsal manifest, and aggregate counts of known or uncertain overlap for each candidate v1 partition. P4 reviews the evidence with the team and records the approved disposition before any sealed evaluation.
