# P3 decision history conflict — research review required

Detected 2026-11-03 while checking the actual rebased team history.

At the original review, the D16–D19 files were unlocked rule-only records. However, the same paths already held different
criteria and locked values in team commit `675e0529a8`. That commit precedes P3's rule-only commits:

| Decision | Current rule-only commit | Earlier conflicting contents |
|---|---|---|
| D16 | `dbccc8d460` | Input size 512, development AP50 0.421, locked; different criterion |
| D17 | `e7ba134e13` | 36 epochs, AP50 0.421, shortened checkpoint hash; different criterion |
| D18 | `b9585216a9` | Earlier locked result under a different criterion |
| D19 | `01ddf6878c` | Earlier locked result under a different criterion |

The earlier records use placeholder-looking provenance (`git_sha: c0ffee1`); some recorded lock dates are
later than their containing commit. This suggests scaffold records, but is not sufficient evidence to
silently discard them or claim that the current criteria were registered before every result.

For D18, the historical `reviewed_by: p4` and `guide_ack: true` fields
accompany that same placeholder SHA. The P3 rule-only record was
unlocked at the time of the initial audit. See the D18 amendment below.

## Implemented handling

- The history verifier displays the unsupported D16/D17 history as legacy and applies rule-before-result
  checks to the Stage 2 registration after the D24 lock. D18 and D19 have separate registration histories.
- Result-recording tools now refuse a conflicting history before writing new values.
- Current decisions and guide acknowledgements remain unchanged and unlocked.
- The audit's duplicate B4 row was fixed; a failing history is recorded once.
- The ordinary gate unit tests use temporary synthetic decisions, with an additional test proving that an
  unlocked D16 is refused. They do not assert that this research checkout is ready to evaluate.

## P4 disposition and prospective registration

Kunal's P4 review directs P3 to retain the earlier D16–D19 records in Git
as unsupported drafts or unverified results. They are ineligible as
evidence or sign-off for the prospective protocol. Keep D18's value and
evidence empty and its reviewer, guide acknowledgement, lock date and
SHA unset until a real threshold is measured and reviewed.

D16 and D17 were [re-registered](p3_d16_d17_proposed_revision.md) on 12 December 2026.
The Git boundary is D24 lock commit `a6fb35862aa82031b6b343f0e6f6d6ad67ab3773`.
Collect Stage 2 evidence only after the new rule-only commit.

## D18 history review

Kunal (P4) confirmed that D18 history starts **after** commit
`e7ba134e13f2e233d70f758a5e6288045f38499f`. The first eligible D18 change is
the rule-only commit `b9585216a9d311e42915922be345d0655c845a39`. The audit
keeps the earlier scaffold visible as legacy. This boundary applies only to D18.

Kunal and P3 independently reproduced **0.011** from the 512 px D17 run at
epoch 24. Of 582 non-TB development images, 28 had a box (4.81%). All 60 TB
images had a lesion hit. P3 checked the run metadata, development detections,
ground truth, checkpoint manifest and checkpoint bytes against the published
[Stage 2 hashes](../artifacts/p3/det/stage2_handoff.json).
### D18 procedure amendment, 17 December 2026

After the development result was known, P3 removed the requirement for guide
acknowledgement from the D18 lock and runtime checks. The original registration
text stays in the record for audit. No guide acknowledgement was received.
P4's review covers the history and independent reproduction of the result.
It does not establish approval of this amendment. The threshold grid, selection
rule, checkpoint, evidence checks and named reviewer requirement are unchanged.
This amendment applies only to D18.

## D19 regional registration, 18 December 2026

Kunal (P4) approved the regional amendment for development validation and the
full-frame V2 orchestrator. The exclusive boundary is `67ec435` for D19 alone.
The first D19 commit after it, `f4d019b`, contains the rule with no result,
evidence or lock. B4 retains earlier versions as legacy history. Atul's prior
public-image trial was a feasibility check. Formal evidence needs review before lock.
