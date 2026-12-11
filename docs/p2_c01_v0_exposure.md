# C01 v0 internal_test and calibration: prior exposure to P2 models

**Owner:** Person 2 · **Date:** 2026-12-04 · **Status:** finding. Calibration C08 and any P2
internal-test evaluation on C01 v0 stay blocked until the team decides how to treat it.

## Method

Image-ID membership only: C01 v0 (`data/splits/tbx11k_splits_v0.csv`, SHA-256
`ef552611d966a1760fd557fc335cbfda515f9096b4e2b1be91e0c187030f0af5`) against P2's provisional
split (`artifacts/p2/dryrun/provisional_c01.csv`, SHA-256
`b228f85cb10093076e04bc082063800b2b306eb0d1f080ace6a95bd7d7026ca1`). No image was opened and
nothing was scored for this check.

## Result

| C01 v0 split | Images | From P2 provisional calibration | From P2 provisional internal_test |
|---|---:|---:|---:|
| internal_test | 900 | 456 | 444 |
| calibration | 900 | 443 | 457 |

What happened to each provisional split earlier:

- **Provisional calibration (899):** embedded and scored with labels as the primary endpoint
  in R12 and R19–R22.
- **Provisional internal_test (901):** scored once by the 2026-10-14 global model in the sealed
  rehearsal R1 (seal `rehearsal1`, AUROC 0.992; see `p2_sealed_scoring.md`).

The two provisional splits together are TBX11K's official validation set (1,800 images), so
every image in C01 v0 internal_test and calibration has been through a P2 model.

## Consequences

- P2's classifier result on C01 v0 internal_test is not a clean sealed test. If it is
  reported, it is labelled "previously seen" and is not presented as blind.
- Calibration C08 is not exported. `scripts/p2_44_export_c08_v2.py` refuses the calibration
  split unless `--allow-calibration` is given, and that flag waits for a team decision.
- This is exposure to P2 models only. It says nothing about P3's detector.
- Any C01 version that draws internal_test or calibration from TBX11K official validation
  inherits the same exposure. Re-check by image ID when C01 v1 is published.
- The v2 regional model (`radino_regional_g12_max_bin`) is provisional and outside D14 until
  it is registered; its C08 sidecar says so.

## Which file the R1 seal scored (resolved 2026-12-11, hashes only)

The R1 seal's `split_sha256` (`00417da6…`, `artifacts/p2/sealed/seal_rehearsal1.json`) is not the
provisional C01 SHA cited above (`b228f85c…`). Both are the same file at different commits, hashed
as checked out on Windows (CRLF):

| `artifacts/p2/dryrun/provisional_c01.csv` at | SHA-256, LF | SHA-256, CRLF |
|---|---|---|
| `f23f3f8` (2026-10-14, the seal's date) | `f690bf90…` | `00417da6…` = R1 seal |
| `719e1e1` (2026-10-18) and `52d9461` | `9b0ad02f…` | `b228f85c…` = the file cited above |

The later commit changed other columns only: no image changed split between the two versions
(8,400 rows each; every split count identical). So the 901 provisional internal_test images R1
scored are the same images named above. `scripts/p2_47_exposure_v1.py` verifies this from git
(`--seal-split git:f23f3f8:artifacts/p2/dryrun/provisional_c01.csv`) and counts C01 v1 exposure by
split and kind; `scripts/p2_45_rerun_on_c01.py` runs it as its first step.
