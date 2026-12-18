# C04 image store — proposed schema (v0)

> **Status: DRAFT / PENDING ALL-TEAM APPROVAL.**
> This is a P1 proposal, not an approved contract. It is intentionally **not** added to
> `contracts/` or `src/tbcore/schemas.py`. ADR 0002 says any schema change there needs approval from every team member.
> The machine-readable mirror is `C04_DRAFT_SCHEMA` in `src/p1_data/store.py`.

## Provenance

- Starting point: the field list in the local P1 `store.py`, which was never approved.
- Changes from that starting point (approved by the P1 lead for this draft):
  - Added `split` (copied from C01), `src_rel_path`, `src_sha256` and `store_version`.
  - Replaced the hard-coded `data/processed/v1/...` paths with the v0 layout.
  - **Removed** `path_img512_clahe`. CLAHE is out of scope until P2 locks **D08**. Adding the column back later is a schema change.
- Inputs: C01 v0 (`data/splits/tbx11k_splits_v0.csv`), which is approved with conditions. C04 v0 has the same coverage limit as C01: 8,400 TBX11K train+val images, with the 2,800 official test images missing.

## Layout (approved)

| Item | Path |
|---|---|
| Manifest (Parquet, one row per C01 row) | `data/processed/v0/manifest.parquet` |
| Images (PNG, grayscale 8-bit) | `data/processed/v0/<dataset>/img512/<image_id>.png` |
| Validation report (committed) | `artifacts/p1/c04_v0_validation.json` |

`data/processed/` is git-ignored, so pixels and the manifest are never committed.

## Fields

Every field is required: it is non-null in every row. "Empty" means the empty string `''`.

| Field | Type | Rule |
|---|---|---|
| `image_id` | string | Unique; matches `[A-Za-z0-9_-]{1,64}`; equals the C01 `image_id` |
| `dataset` | string | One of `tbx11k`, `shenzhen`, `montgomery`, `fallback` (v0 has only `tbx11k`) |
| `split` | string | One of `train`, `development`, `calibration`, `internal_test`, `challenge_test`, `external_test`; equals the C01 `split` (C02 `split` for Shenzhen/Montgomery rows, which live in the separate `external_manifest.parquet` written by `p1_data.external_store` under the P4 `external_test` token) |
| `src_rel_path` | string | POSIX path relative to the raw root; equals the C01 `rel_path`; must stay inside the root |
| `src_sha256` | string | 64 lowercase hex characters; SHA-256 of the raw source bytes |
| `src_format` | string | One of `png`, `jpg`, `dicom`, `unknown` |
| `orig_h`, `orig_w` | int32 | > 0 if `decode_status = ok`, otherwise 0 |
| `decode_status` | string | `ok` or `unreadable` |
| `error_msg` | string | Empty if `ok`; otherwise the P1-05 ingest error code (never contains a path, tag value or PHI) |
| `phi_tags_removed` | int32 | ≥ 0; number of DICOM identity elements deleted on ingest |
| `path_img512` | string | If `ok`: `data/processed/v0/<dataset>/img512/<image_id>.png`; empty if `unreadable` |
| `sha256_img512` | string | If `ok`: 64 lowercase hex characters, the SHA-256 of the PNG file bytes; empty if `unreadable` |
| `store_version` | string | `v0`, the only allowed value in this draft; must be identical in every row |

The manifest deliberately has **no diagnosis or label columns**. Labels stay in C01 and are joined on `image_id`.

### `store_version` (approved by the P1 lead for the draft; still pending all-team approval)

- **Purpose:** provenance. It identifies which version of the P1 store/preprocessing pipeline produced the pixels and manifest rows. The v0 pipeline is: P1-05 `standardise()` (decode, grayscale, bilinear 512×512, `uint8`), metadata-free PNG encoding, no CLAHE, and input from C01 v0.
- **Allowed values:** `v0` (C01 v0); `v1` (C01 v1, `make_store --version v1`); `<version>-clahe` for the separate CLAHE-on store (`--clahe`, built only on request until D08). A new value is issued only when the pixel output or row content changes, for example a resize-method change, adding CLAHE after D08, or moving to C01 v1. Each new value also gets a new output directory, `data/processed/<store_version>/`, so two versions never mix in one store.
- **Consistency:** a manifest holds a single store version. Validation rule 5 rejects any manifest whose rows don't all share the same `store_version`.
- **Not a schema version.** `store_version` versions the *data-producing pipeline*. A schema version would version the *column layout and rules in this document*. The two change independently: a resize-method change bumps `store_version` but not the schema, and adding a column changes the schema but not existing pixels. This draft has **no** `schema_version` field and no assigned schema version number; the only schema status is "DRAFT / PENDING ALL-TEAM APPROVAL". Whether and how to version the C04 schema is an open item below.

## Image rules

- Produced by P1-05 `standardise()`: decode, convert to grayscale, bilinear resize to 512×512, `uint8`. The resize does not preserve aspect ratio.
- Pixel values are stored unchanged in [0, 255]. The stored image has no per-image normalisation and no CLAHE.
- PNGs are encoded deterministically from the bare array. Only the `IHDR`, `IDAT` and `IEND` chunks may appear: no text, EXIF or time chunks.
- An unreadable source gets a manifest row with `decode_status = unreadable`. No image is written for it, and it is never replaced by a blank image.

## Validation rules (implemented in `validate_store`)

1. The columns and their order match this table exactly, the dtypes match, and there are no nulls.
2. `image_id` is unique, and there is exactly one manifest row per C01 row (no missing or extra rows).
3. `split` and `src_rel_path` equal the C01 values for every image.
4. All enumerations are valid, and `store_version = v0`.
5. `store_version` is identical across all rows.
6. Every image decoded. If any did not, the failure is reported, not hidden.
7. Rows with `ok`: the path matches the pattern, the hash is 64 hex characters, both dimensions are > 0, and `error_msg` is empty.
8. Rows with `unreadable`: path and hash are empty, both dimensions are 0, and an error code is present.
9. Every source file exists and its SHA-256 equals `src_sha256`.
10. Every output file exists, its SHA-256 equals `sha256_img512`, and it decodes as mode `L`, 512×512, `uint8`, with no PIL info.
11. PNGs contain only `IHDR`, `IDAT` and `IEND` (the PHI / metadata check).
12. Deterministic rerun (`--rerun-check`): standardising and encoding each source again gives the same hash.
13. The store directory contains no orphan PNGs that are absent from the manifest.

## Open items for all-team review

- **Ownership:** CODEOWNERS and the local P1 status notes list the C04 writer as P1's. Confirm who owns the C04 schema and where the approved version should live.
- **D08 (P2):** the CLAHE variant, and the `path_img512_clahe` column that would come back with it.
- **Aspect ratio:** confirm that a stretch resize, rather than letterboxing, is acceptable to P2 and P3. P3 needs to map box coordinates between image sizes.
- **Manifest hash:** the report records `manifest_content_sha256`, a hash of the CSV sorted by `image_id`. It doesn't hash the Parquet bytes, which can change with the pyarrow version.
- **Schema versioning:** decide whether the approved C04 schema gets its own version identifier, such as a `schema_version` manifest column or a version in the contract file. This draft has neither, and `store_version` must not be used for that purpose.
