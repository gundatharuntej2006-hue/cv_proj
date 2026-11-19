# P1 technical note: C04 v0 raw-pixel digest

**Status:** informational P1 record. It is **not** part of the C04 contract, the C04 draft schema, the C04 manifest or `artifacts/p1/c04_v0_validation.json`, and none of those were changed to record it.

## Value

| Item | Value |
|---|---|
| Store | C04 v0, `data/processed/v0/` (`store_version = v0`, `img512` only) |
| Images hashed | 8,400 (every `decode_status = ok` row) |
| **Pixel digest** | **`5619d04bf3512d7ec7440c9934e3155d6c05548024f7d33c3f8ae534d8598fe1`** |
| C04 manifest content SHA-256 | `ffabce3da9a9435e32c0e315faa1aa22583af24f110526e712560d56d20867e6` |
| C04 manifest file SHA-256 | `c271f7cf6374854375595f88c65b9361e72716005fdffeebccb21344580cf184` |
| Input C01 v0 SHA-256 | `ef552611d966a1760fd557fc335cbfda515f9096b4e2b1be91e0c187030f0af5` |
| Computed | 2026-11-18, read-only from the existing PNGs, with no regeneration |
| Environment | Python 3.11.9, numpy 2.4.6, Pillow 13.0.0 (zlib 1.3.1.zlib-ng), pandas 3.1.1, pyarrow 26.0.1 |

## Definition

- `pixel_sha256(img) = SHA-256(b"uint8[512,512]:" + img.tobytes())`, computed on the decoded `uint8[512,512]` array.
- **Pixel digest** = SHA-256 of the UTF-8 text made of one `image_id,pixel_sha256\n` line per image, sorted by `image_id`.
- Both are implemented in `src/p1_data/store.py` as `pixel_sha256`, `pixel_digest` and `store_pixel_hashes`.

## Why it exists

`sha256_img512` in the manifest hashes the **PNG file bytes**, which depend on the PNG encoder and its zlib build. This environment's Pillow uses `zlib-ng`, which is different from Python's own zlib. On another machine, identical pixels can therefore produce different PNG bytes, and so different `sha256_img512` values.

The pixel digest depends only on the pixel values. Use it to confirm that a C04 rebuilt elsewhere holds **the same images** even when the file hashes differ.

## How to re-check (read-only)

```python
import pandas as pd
from p1_data.store import pixel_digest, store_pixel_hashes

m = pd.read_parquet("data/processed/v0/manifest.parquet")
assert pixel_digest(store_pixel_hashes(m, ".")) == \
    "5619d04bf3512d7ec7440c9934e3155d6c05548024f7d33c3f8ae534d8598fe1"
```

Future `make_store` runs record `pixel_digest` in their validation report and check it against the PNGs they wrote.
