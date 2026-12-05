# P1 storage budget (P1-02b)

**Owner:** P1. **Status (2026-12-03):** measured where marked; everything else is an
estimate, labelled as such. Update this file when C01 v1, C05 and C06 are produced.

## 1. Measured on P1's machine (2026-12-03)

| Item | Path | Size | Files |
|---|---|---|---|
| C04 v0 image store (img512 PNG) | `data/processed/v0/tbx11k/img512/` | ≈ 1.1 GB (`du -sh`) | 8,400 |
| C04 v0 manifest | `data/processed/v0/manifest.parquet` | 1.3 MB | 1 |
| C01 v0 split CSV | `data/splits/tbx11k_splits_v0.csv` | 633 KB | 1 |

Average stored image ≈ 130 KB (1.1 GB / 8,400).

## 2. Not measured

| Item | Why |
|---|---|
| Raw TBX11K (train + val) | raw folder not measured in this session |
| Shenzhen / Montgomery raw | P1 copies not yet confirmed in place |
| PSPNet weights | not downloaded (TA-17 open) |

## 3. Estimates for outputs not yet produced

| Item | Basis | Estimate |
|---|---|---|
| C05 masks, 8,400 binary 512×512 PNG | binary masks compress well; ~2–10 KB each (assumption) | ≈ 20–85 MB |
| C05 table (`lung_roi.parquet`, 4 margins) | 33,600 rows × 16 columns | < 5 MB |
| C06 COCO files (4 margins + full-image, 3 open splits) | ~1,200 boxes in total | < 10 MB |
| C04 refresh against C01 v1 (TA-13) | pixels unchanged; manifest only | ≈ 1.3 MB |
| CLAHE store (P1-06b), only if a D24 arm needs it | same count and format as img512 | ≈ 1.1 GB |

**Working total for P1 data (excluding raw):** about 1.2 GB now, about 2.3 GB if a CLAHE
store is ever built.

## 4. Where data may live

- Repository: code, docs, validation reports and synthetic mocks only. No images, weights or
  patient data.
- Images and generated stores: local `data/` (git-ignored). Whether OneDrive-synced folders
  are allowed for images or the P1-07 neutral-ID mapping is part of the open R-7 decision.
- Large-file transfer to team members follows R-7 once it is approved.
