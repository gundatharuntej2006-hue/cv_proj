# Sealed scoring: how "the test split is read once" is enforced

**Owner:** Person 2 · **Date:** 2026-10-14 · **Covers:** P2-14 · **Status:** machinery built
and rehearsed; the real one-shot read is still pending (needs P1's C01 and P4's fitted
thresholds). **2026-12-04:** every C01 v0 internal_test image has already been through a P2
model, so that read would not be a clean sealed test for P2; see `p2_c01_v0_exposure.md`.

## Why this exists

The methodology promises that `internal_test` is read exactly once, after every modelling
decision is locked. That promise is the only thing standing between this project and a
reported number that has been quietly optimised against the test set — and a promise in a
document is not a mechanism. Nobody has to be dishonest for it to fail: "let me just check
whether the fix helped" is a completely natural thing to type.

So the guarantee is implemented in code (`src/p2_cls/sealed.py`, CLI
`scripts/p2_14_score_sealed.py`) with the key held by someone who is not running the
scoring.

## How it works

**1. Seal** (Person 2, before the test split is touched). `seal()` freezes what is being
tested and hashes it: model id, variant, the SHA256 of the head weights, the thresholds, and
the SHA256 of the C01 split file. That hash is the `config_sha`. Seals are **write-once** —
re-sealing under the same id is refused, because re-sealing after glimpsing a result would
defeat the entire arrangement. The seal also refuses if the weights on disk no longer match
the registry entry.

**2. Gate token** (Person 4, who holds the signing key). A token is HMAC-SHA256 signed and
names exactly one `config_sha`, with an expiry. Person 2 cannot mint one — that is the
design, not an inconvenience: *the person with the incentive to peek is not the person
holding the key*. The token is also refused if the seal has already been scored, so a
second token cannot be issued by accident.

**3. Unseal.** `score_sealed()` checks, in this order: a token exists → its signature
verifies → it names this seal → its `config_sha` still matches → it has not expired → the
seal is not already in the ledger → the weights on disk still match the seal → the
authoritative P4 gate token (`tbcore.guard`, issued by `p4_eval.gate unlock internal_test`)
matches the C01 hash, the frozen exclusions hash, and the eligible denominator. The validated
token is claimed atomically (an `O_EXCL` claim file, so of two
concurrent attempts only one proceeds) and marked consumed. Only then is the C01 manifest
read, once; its SHA-256 must equal the one recorded in the seal, and `score_fn` is given
exactly those bytes, so the scored manifest is the verified one and swapping the file
afterwards has no effect. A mismatch at this point spends the token and is logged as a
failed attempt. Any failure raises `SealError` and returns nothing; there is deliberately
no mode that hands back partial scores, because a number that escaped the gate is
indistinguishable afterwards from one that passed it.

The `score` command requires `--exclusions <frozen exclusions JSON>`. Use `--split <approved
C01 v1 CSV>` to point it at the manifest used for the seal. The scorer removes both viewer
and duplicate exclusions before inference, requires exactly one embedding per eligible case,
and checks that the final prediction count matches the P4 denominator before writing metrics.

The same scoring pass saves `runs/p4-sealed-scores/scores_<config_sha>.csv`, one row per eligible
image, with `image_id`, `tb_label`, `active_tb_label`, `p_tb_raw` and `p_tb_cal`. The summary
records `per_image_scores_sha256`. The CSV is gitignored, and the scorer refuses to overwrite an
existing export. Run from a private local checkout and keep the CSV there.

To generate aggregate Tables 12.1 and 12.2, run
`py -3 scripts/p2_14_score_sealed.py tables --seal-id primary_v1` with the completed seal ID.
The command reads the saved summary and CSV, checks the CSV hash and cohort counts, and uses
the sealed model ID and temperature. It writes `t12_1_classification.csv` and
`t12_2_calibration.csv` under `runs/p4-sealed-scores/tables_<config_sha>/`. Report generation
uses the proposed D21 analysis IDs in [P4 open proposals](p4_open_proposals.md) and needs no
tokens, key, C01 manifest, or inference. Confirm the analysis IDs before publishing the tables.

**4. Ledger.** Every successful unsealing appends a row to
`artifacts/p2/sealed/sealed_ledger.jsonl` with the seal id, config hash, timestamp, token
issuer and a hash of the metrics. A seal in the ledger can never be scored again.

**5. Attempt trail.** A separate `sealed_attempts.jsonl` records every time the test data was
actually read, including reads that crashed. This closes a loophole that a real bug exposed
during the rehearsal: a `score_fn` that raises has already read the test set, and the numbers
could be recovered from a traceback. Because the P4 token is consumed before the read, a
crash spends that authorisation: a second attempt needs a new token from P4. The ledger says
what counted; the attempt trail says what happened.

What the mechanism does *not* do: stop someone determined to bypass it by writing their own
script against the embeddings. Nothing in a shared repository can. What it does is make the
honest path the easy one and leave a dated, hashed trace when the path is left — which is the
realistic standard.

## What the rehearsal showed

The whole cycle was rehearsed on the **provisional** split and bundle (seal `rehearsal1`,
`--allow-provisional`), which is why it was safe to spend: that split is not P1's C01, so the
real seal will have a different `split_sha256` and is untouched. Verified on the real CLI:

| attempt | outcome |
|---|---|
| score with no token | REFUSED — "requires authorisation from the holder of the signing key" |
| token signed with a guessed key | REFUSED — signature invalid |
| token edited to extend its expiry | REFUSED — signature invalid |
| token for a different seal | REFUSED — different configuration |
| weights swapped after sealing | REFUSED — no longer match the seal |
| valid token | scored; ledger row written |
| **same token, second time** | **REFUSED — already scored** |
| ask the key holder to re-issue | REFUSED at issue time |

20 tests in `tests/p2_cls/test_sealed.py` cover these as properties. Each one asserts not
only that the attempt fails but that `score_fn` was never called, because a refusal that has
already read the test data is not a refusal.

Numbers from the rehearsal (provisional split, 901 test images, 101 TB, frozen RAD-DINO +
linear head on `full_clahe0`):

| metric | value |
|---|---|
| AUC | 0.9920 |
| sensitivity @ 70% specificity | 1.0000 [0.9634, 1.0] |
| sensitivity @ 95% specificity | 0.9703 [0.9163, 0.9898] |
| at the fitted operating point | sensitivity 0.9208 [0.8514, 0.9593], specificity 0.9888 |
| triage counts | TB 102, REFER 0, NOT_TB 799 |

Three things worth noting, all of which confirm findings already documented:

- **AUC holds up on held-out data** (0.9920 test vs 0.9947 development). This is still an
  in-distribution result and says nothing about another hospital — see
  `p2_ood_gate_finding.md`.
- **Sensitivity at 70% specificity saturates at 1.0000 on the test split too**, exactly as
  `p2_selection_criterion_issue.md` predicted. It remains the right number to *report* (it is
  the WHO screening operating point) and the wrong number to *select* on.
- **The REFER band is empty** (0 of 901 cases): `t_upper` collapsed onto `t_lower` because
  precision at the lower threshold already exceeds the 0.80 target. A three-way triage that
  never uses its middle category is not a three-way triage. This is a real design issue for
  Person 4's D23, not a bug here — it is reproduced in the rehearsal for the second time and
  needs a decision, not a workaround.

## What is still blocked

The real one-shot read needs, in order:

1. **P1's C01** — the provisional split must be replaced, which changes `split_sha256` and so
   produces a different seal.
2. **D08/D09/D11 locked** on that split (currently provisional pending C01).
3. **P4's fitted temperature and triage thresholds (D22/D23)** — the bundle's values are
   computed locally so the demo runs, and the `seal` command refuses a bundle still marked
   `provisional` unless `--allow-provisional` is passed.
4. **The signing key with P4**, never in the repository. `.gitignore` excludes `*.key`,
   `.tb_seal_key*` and `artifacts/p2/sealed/gate_*.json`.

Until all four hold, `seal` without `--allow-provisional` refuses — which is the correct
behaviour: the one-shot read should not be spendable before the thing being tested is final.

## For Person 4

Review the seal against the published C01 digest and locked records before issuing tokens.

```
py -3 scripts/p2_14_score_sealed.py review-seal --seal-id primary_v1 --c01-sha256 <reviewed C01 SHA-256>
py -3 scripts/p2_14_score_sealed.py issue --seal-id primary_v1 --ttl 24 --key-file <your key>
py -3 scripts/p2_14_score_sealed.py status
```

The reviewer checks the C01 digest, D14 weight hash, D22 temperature, and D23 thresholds without
opening C01 or using a token. P2 can also create the model seal without opening C01 by supplying
`--c01-sha256` to `seal`. The gate prerequisite check and the final scoring pass still verify
the actual manifest. Follow the [P4 sealed-run order](p4_handover_kunal.md#5-sealed-run-readiness-and-execution)
before issuing tokens.

## Served regional model (v2): `p2_cls.sealed_v2`

`scripts/p2_14_score_sealed.py` above scores the v1 global head from stored embeddings and covers
`internal_test` only. The served model is the regional head (2a9fe30b…), and its regional features
for a sealed image can only be computed after the token is spent. `p2_cls.sealed_v2.score_image`
is the per-image function for a combined sealed pass: it always runs the served classifier (R4
`run_case` skips the classifier on a gate rejection, which would leave C08 rows missing) and the
real gate (quality, then OOD at k=5 and k=1), and returns one C08 and one C09 row. It reads no split
file and holds no token; the pass that owns the P4 token calls it once per image. `write_tables`
writes `scores_{dataset}_{split}_v1.parquet` and `gate_{dataset}_{split}_v1.parquet` and never
overwrites.

Rehearsal on development only (`scripts/p2_48_sealed_rehearsal.py`, 40 seeded images): every
logit_tb matches the locked development C08 that D22 was fitted on (max |diff| 0.010, Spearman 1.0).
