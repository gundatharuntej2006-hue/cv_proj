# P4 open proposals: table analysis IDs and the legacy gate-audit lines

**Status:** proposals for Kunal (P4) and the team. Nothing here is decided or locked.

## 1. D21 analysis IDs for the P4 tables

D21 (locked) fixes B = 2000, master seed 42, PCG64 and a derived seed per analysis:
`uint32_be(SHA256(UTF8("D21:v1|42|<analysis_id>"))[0:4])`. It names one analysis ID,
`p3_detector_preprocessing_v1` (the P3 comparison), and says every other prospective analysis needs
its own recorded ID. The P4 tables have none yet, so today they bootstrap with seed 42 itself.

`p4_stats.ci.d21_derived_seed(analysis_id)` now computes the D21 seed, and the bootstrapping table
functions take `seed=`. Their default is still 42, so nothing changes until an ID is agreed.

Proposed IDs (same pattern as the P3 ID: owner, analysis, split, version):

| Table | Function | What is bootstrapped | Proposed analysis ID | Derived seed |
|---|---|---|---|---|
| 12.1 | `generate_table_12_1_classification` | ROC-AUC on `internal_test` | `p4_t12_1_internal_test_v1` | 492437406 |
| 12.2 | `generate_table_12_2_calibration` | ECE before and after temperature scaling on `internal_test`; both use the same seed, so the two intervals come from the same resamples | `p4_t12_2_internal_test_v1` | 3516093397 |
| 13 | `evaluate_external_cohort` | ROC-AUC per external cohort | none proposed | |

- Table 13: Shenzhen, Montgomery, DA/DB and Vietnam are exposed (C02 decision), so there is no blind
  external table to seed. An ID is needed only if a new cohort gets an approved protocol.
- Tables 12.3, 12.6, 12.7 and 12.8 use Wilson intervals only and need no seed.
- Each ID is used once. A rerun of the same analysis keeps its ID; a different analysis (another split,
  another metric set) gets a new ID with a new version.

To adopt: agree the IDs, record them (for example as a reviewed note that D21's evidence can cite),
and pass `seed=d21_derived_seed("<id>")` in the sealed-run table calls. The seed values above are
reproduced by `py -3 -c "from p4_stats.ci import d21_derived_seed as d; print(d('<id>'))"` with
`PYTHONPATH=src`.

## 2. The legacy lines in `docs/p4_gate_audit.md`

The file holds two table rows (a mock dry run and a `gate_check`, both on placeholder commit `c0ffee1`)
and three `internal_test` token lines from 2026-10-06 (commits `1b852ed` and `675e052`).

What is known:
- The current gate does not read this file. It refuses a reissue from `gate_audit.jsonl` next to the
  tokens, and the guard accepts a token only with its line in that JSON-lines file.
- The three lines were written by the old gate, when every decision carried the placeholder
  `c0ffee1`. The governance review of 2026-11-19 found those locks unsupported.
- The lines show that tokens were issued. They do not show whether a token was used to read or score
  `internal_test`. The exposure review (C01 exposure decision, 2026-12-04) keeps `internal_test`
  and `challenge_test` at `unsure` until each person confirms their own access.
- P3's check H2 expects "exactly one `internal_test` then one `challenge_test` line" after the real
  run. With the old lines left as they are, that count is wrong.

Options (Kunal decides):

| Option | What changes | When it fits |
|---|---|---|
| A. Note and separator | Keep every old line unchanged. Below them add a short note ("written by the pre-2026-11-19 gate on placeholder decisions; not read by the current gate; whether these tokens were used to read data is covered by the exposure review") and a heading `## Entries written by the current gate`. The gate appends new lines after it, so H2 counts only the lines under that heading | Default: true whatever the exposure review finds |
| B. As A, and call them dry runs | The note also says "dry run: no `internal_test` image or score was read with these tokens" | Only if Kunal's own records (and the exposure review) confirm that no data was read |
| C. Leave as is | Nothing | H2 must then be read by hand |

In every option the old lines stay byte-for-byte as they are. A record is not rewritten after the fact.
