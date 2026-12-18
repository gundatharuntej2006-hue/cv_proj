# P1-11 — external cohorts ready for the sealed run

Checked 2026-12-18 by P1 (Tharun). Counts and hashes only; no image IDs, no pixels decoded.

| Check | Result |
|---|---|
| C02 `data/splits/external_v1.csv` | SHA-256 `3f2c51db…be4aa1`, 800 rows: equals D04 (`decisions/p1_external_source.json`) |
| Raw files named in C02 present on the P1 laptop | 800 / 800 (Shenzhen 662, Montgomery 138) |
| Raw bytes match the download checksum list (`nlm_external_checksums.csv`, list SHA-256 `8eab453f…` in D04) | 800 / 800 match, 0 mismatch, 0 missing from the list |
| CLAHE copy needed | No: D08 and D24 both lock CLAHE off, so only `img512` is built |

## How the 512×512 images get into C04

D04 says the external images are resampled at evaluation time under the P4 `external_test` token, and P1
decodes no external pixels before that. So the external C04 is **not** pre-built. It is built once, during
the sealed run, by:

```
python -m p1_data.external_store --c02 data/splits/external_v1.csv --raw-root <folder with shenzhen/ and montgomery/> \
    --expect-c02-sha256 3f2c51dbe168a18ad4c764597a84b5aee641c8d7cd4b229b98d2e746d5be4aa1
```

- It refuses to read anything unless P4 has issued the `external_test` token, and it does **not** spend the
  token, so the scorer that runs next (P2-14 / P3 sealed run / P4-14) spends it once.
- It uses the same `standardise` (decode, greyscale, 512×512) as TBX11K, writes
  `data/processed/v1/{shenzhen,montgomery}/img512/<image_id>.png`, and a separate
  `data/processed/v1/external_manifest.parquet` (the published TBX11K C04 and its digests are unchanged).
- It validates the store (`p1_data.store.validate_store`) and writes
  `data/processed/v1/external_manifest_validation.json`: counts and check results only.
- It refuses a second build.

Tests: `tests/test_p1_external_store.py` (synthetic files only).

## For the sealed-run order (P4-12)

After P4 issues the `external_test` token: run the command above first, then the external scoring. The
scorers that read C04 by `dataset` (for example `p3_det.export_c10.split_images`) take image IDs from C01,
which has no external rows; for `external_test` they need to take IDs from C02 and paths from
`external_manifest.parquet`. That change is in the scorers, not in P1 code.
