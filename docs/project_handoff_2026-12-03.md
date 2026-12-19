# Project handoff — updated 2026-12-04

> Historical planning notes. The [current decision procedure](../decisions/README.md) supersedes earlier guide sign-off instructions.

## Baseline and branch state

- Repository: `gundatharuntej2006-hue/cv_proj`.
- [PR #4](https://github.com/gundatharuntej2006-hue/cv_proj/pull/4) merged into `main` on 4 December 2026 as `b8b4678910943269ca6153536221d4b7134dd2e8`. The PR head was `2723fa7`, and both jobs passed on that head in [GitHub Actions](https://github.com/gundatharuntej2006-hue/cv_proj/actions/runs/47134662298).
- P4 cleanup follow-up branch: `codex/p4-placeholder-cleanup`, based on the PR #4 merge.
- P2 branch `origin/atul`: `763fc8a` (v2 bundle attribution note).
- P1 branch `origin/tharun`: `40e447b` (H2/H3 and M8 coordination note).
- P3 branch `origin/ritika`: `0c987d8` (D24 protocol draft).

## P4 work merged in PR #4

- PR #4 delivered the governance audit, decision draft corrections, stricter gate checks, withdrawal of unsupported comparison figures, the D21 protocol draft, CI Python 3.11 and branch triggers, and handling of R1 status and missing providers.
- D21 protocol specifies B=2,000, master seed 42, SHA-256-derived per-analysis seed for `p3_detector_preprocessing_v1` (derived uint32 seed `380664076`), PCG64, a shared stratified draw CSV with recorded SHA-256, percentile 95% intervals, and fail-and-rerun for any non-finite result. D21 remains unlocked and requires guide review plus implementation alignment.
- Atul’s D06 README proposal received P4 approval, but D06 remains unlocked pending P1-07 and required approvals. P4 does not provide Tharun’s D06 authorization.
- P4 accepted H1 and TA-07 with conditions: document the actual C17 v1 sequencing deviation without rerun; state C17’s 8,400-image scope; obtain separate approval for official-test-image duplicate checking before P4-13.
- P4’s current CI changes use Python 3.11 and push triggers for legacy `p1`–`p4`, named branches `tharun`, `atul`, `ritika`, `kunal`, and `codex/**`.
- The C02 recommendation is to omit previously exposed Shenzhen, Montgomery, DA/DB and Vietnam results from blind external-test claims. Report prior exposure as a limitation; any future untouched external cohort needs its own approved protocol.

## P4 cleanup follow-up

- The legacy in-memory pipeline returns a rejection without producing segmentation or triage. The P1 draft dashboard still imports that entry point. Its real integration should use R4 `run_case` with reviewed providers.
- The legacy bootstrap helper computes a paired 95% percentile interval. The legacy ECE helper delegates to the shared equal-width calculation. The P3 study still requires the separate D21 protocol and guide review.

## Decisions and dependencies still open

- **Team PRs:** PR #4 has cleared the merge dependency for Atul to open `atul → main`. Review [PR #5](https://github.com/gundatharuntej2006-hue/cv_proj/pull/5) and CCR-001 once Tharun pushes the contract changes.
- **D21:** guide review, implementation alignment in P3 (derived seed/shared draw indices/hash/non-finite behavior), actual commit provenance, then review and lock. No detector comparison before this.
- **D24:** remains a P3 draft on `origin/ritika`. Requires team approval for its registry/schema/gate extension, approved inputs and protocol, runtime/interface assessment, and P3 evidence. D16 should reference the approved D24 protocol after selection.
- **D16–D19:** historical records contain placeholder provenance/locks. P3 owns replacement evidence and decision records; do not rely on old results or `reviewed_by: p4` fields as approval. Guide review is needed for the scientific decisions, including D18 threshold and the 40-case D19 review.
- **D20:** P3 owns third-party licence evidence. Keep code licences distinct from pretrained-weight and dataset terms; verify pinned licence files/hashes and remove placeholder lock/provenance. P4 reviews governance/provenance; guide acknowledgement per project process.
- **P1-07:** on hold pending reviewer/approver/key-holder policy, neutral-ID procedure, test-image count discrepancy, access/licensing decisions, and D06 authorization. Do not create neutral-ID mapping or move private image/report material until approvals are recorded.
- **Guide session:** schedule after P3’s integrated outputs and reviewed D19 materials are ready. P3 prepares the 40-case evidence index; guide performs and records review; P4 checks governance/audit completeness.
- **Sealed evaluation/token:** no token should be issued until all required decisions, evidence, approvals and CI/gate checks are valid. The single-use runner and token process must remain fail-closed.
- **D18/D20 sign-off:** P3 is the decision owner; guide provides required scientific/licence acknowledgement. P4 may review evidence and governance but must not manufacture the guide’s sign-off.

## Immediate next steps

1. Review the P4 cleanup in a follow-up PR.
2. Coordinate P1 and P2 integration through their PRs and check CI on the current commits.
3. P3 aligns the comparison implementation with the D21 seed/draw protocol and resolves D16–D20 records using real, provenance-backed evidence.
4. P1 resolves P1-07 approvals and documents C17 scope and the sequencing deviation.
5. Book the guide session when real integrated outputs and the D19 review packet are ready.

## Verification boundary

The linked GitHub Actions run verified PR #4. The P4 cleanup needs its own CI run.
