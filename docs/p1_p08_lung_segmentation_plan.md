# P1-08 lung segmentation: technical plan (P1-08a code implemented; not yet run)

**Owner:** P1 · **Date:** 2026-11-19, status updated 2026-12-05 · **Status:** P1-08a (stub-based code and offline tests, §7 items 1–3) is implemented and **committed for review** (branch `p1-08a-lung-masks`, PR to follow). No weights download, real-data run or output has been produced. The output fields and the C05 contract remain **draft and open**.
**Input:** C04 v0 (`data/processed/v0/`, 8,400 `img512` images; manifest content `ffabce3d…67e6`, pixel digest `5619d04b…98fe1`).

> **Nothing in this plan is decided, except the P1-08a items ticked in §8** (approved by the P1 lead on 2026-12-02 for P1-08a only). Apart from those, every parameter, path, threshold and sample size below is a **PROVISIONAL** proposal for approval. None of them is a locked decision (D-file), a contract, or an accepted P1 setting. The table in §0 lists them all.

## 0. Provisional parameters (unresolved unless ticked in §8)

| Parameter | Provisional proposal | Decided by |
|---|---|---|
| Segmentation model | TorchXRayVision ChestX-Det PSPNet, pretrained, no training | P1 lead. It follows the work plan, whose authority is still unconfirmed. |
| Library version | torchxrayvision 1.5.7 (the version installed now) | P1 lead |
| Mask threshold τ_seg | 0.5 on the Left/Right Lung sigmoid | P1 lead (a P1-08 setting, not D03) |
| Component rule | count components ≥ 1% of the frame | P1 lead (not D03) |
| Output paths and manifest fields | §3 draft (v0 layout, mask part only) | P1 lead; the team if the work plan's C05 layout applies |
| Determinism check | 200-image stratified sample; bit-identical, else Dice ≥ 0.999 | P1 lead |
| QC review sample | 60 images (30 random, 30 tails) | P1 lead |
| Compute | CPU-only torch build, or a CUDA build | P1 lead (installing CUDA changes the environment) |
| Weights | download from the TorchXRayVision release; licence to be confirmed | **on hold** (TA-17 2.13, option (b), P4, 2026-12-05): no download until the maintainers confirm the licence in writing; recorded in D05. Asked in [mlmed/torchxrayvision#205](https://github.com/mlmed/torchxrayvision/issues/205) on 2026-12-10; no reply yet |
| Reference masks | **undecided**. P2's existing masks are not accepted as the reference (see §1a), and P1's are not yet the reference either | P1 lead with P2 |
| Sanity thresholds | **not set in P1-08**. P2's values appear only as a labelled provisional count | D03 in P1-09, after C01 v1 |

## 1. Scope

The work plan (on `atul`; authority not yet confirmed) defines P1-08 as: *"Pretrained TorchXRayVision lung segmentation on all TBX11K images (no training) → masks (C05). Done when: masks for 100% of images; model name and weights version logged."*

| In scope for P1-08 | Not in scope (later task) |
|---|---|
| One binary lung mask per C04 v0 image | Sanity thresholds and verdicts locked in D03: **P1-09**, which needs C01 v1's development split, i.e. after P1-07 |
| Raw mask measurements: area fraction, connected components, tight lung box | Crop boxes at margins {0, 0.05, 0.10, 0.15} and COCO boxes (C05 crop rows, C06): **P1-10**, and D09 |
| Model, weights and threshold provenance; determinism evidence | CLAHE variants (**P1-06b**, D08); any training; R1 `lung_roi` API (**P1-12**) |
| Descriptive plausibility statistics per split | Any change to C01, C04, decisions or contracts |

Masks are label-free and computed per image, so they don't depend on splits or on duplicate resolution. When C01 v1 later drops duplicate rows, those masks are simply not used, and no rework is needed.

## 1a. Existing P2 work: documented, not accepted

P2 has already produced segmentation outputs. They are recorded here as **existing work by another workstream**. P1 has **not** reviewed, validated or accepted them, and P1-08 does **not** use them as input, as a reference or as ground truth.

| Existing work | Where | What it is | P1 status |
|---|---|---|---|
| `scripts/p1_build_c04_c05.py` | `atul` branch, commit `236a229` (P2, 2026-11-01) | Builds its own C04 (`img512` + CLAHE) and C05 (PSPNet masks, P2's hard-coded sanity thresholds, crops at 4 margins) into `data/processed/v1/`. Its header calls it "an unblock and a reference implementation, not a claim on P1's ownership". | **Not reviewed, not accepted.** Read only to understand P2's method. Not merged, copied or run by P1. |
| P2 masks / C05 rows | `data/processed/v1/masks/`, `lung_roi.parquet` on P2's machine (not in the repo or on P1's machine) | Outputs of that script on P2's provisional split | **Not available to P1, not accepted.** No validation evidence has been shared. |
| P2 sanity thresholds | in that script: area 10–70%, ≥ 2 components ≥ 1% of frame, box ≥ 30%, ≤ 2 edges | P2's working values | **Not D03.** Mentioned in §4 only as a labelled provisional comparison. |

Which masks become the project's reference (P1's, P2's, or P1's after a cross-check against P2's) is **undecided**. It needs the P1 lead's decision together with P2.

## 2. Method (provisional, see §0)

| Item | Provisional proposal | Reason |
|---|---|---|
| Model | `torchxrayvision.baseline_models.chestx_det.PSPNet()`, pretrained, `eval()`, no training | The work plan names a pretrained TorchXRayVision segmenter (authority unconfirmed). It's also the model in P2's existing script, so a cross-check is possible if one is approved. |
| Library | torchxrayvision **1.5.7** (installed) | The version used would be recorded |
| Input | C04 v0 `img512` PNG → `uint8[512,512]` → `xrv.datasets.normalize(img, 255)` (to [−1024, 1024]) → tensor `[1,1,512,512]` float32 | The library's documented input convention; C04 is already 512×512, so no resize |
| Mask | `sigmoid(logits)`; mask = `Left Lung > τ_seg` OR `Right Lung > τ_seg`, with **τ_seg = 0.5, PROVISIONAL** (a config value, recorded) | The library's natural probability midpoint; also the value in P2's script, though that alone doesn't make it accepted. Left and right are stored separately, so laterality checks need no re-run. |
| Measurements | `lung_area_frac`; `n_components` counting components ≥ 1% of the frame (**PROVISIONAL** speckle rule, recorded); tight lung box `x0,y0,x1,y1` in 512 coordinates; `edges_touched` (0–4) | Raw inputs for P1-09. **No pass/fail verdict.** |
| Determinism | `torch.use_deterministic_algorithms(True)`, fixed thread count, `no_grad`, float32 on CPU | Masks must be reproducible bit-for-bit |
| Publishing | Reuse `p1_data.artifacts`: stage, validate first, promote atomically; `--force` required to replace different content | Same guarantees as C01 and C04 (M5) |

## 3. Proposed outputs (paths and fields need approval: draft, not a contract)

| Output | Path (proposed) | Git |
|---|---|---|
| Masks | `data/processed/v0/tbx11k/masks/{image_id}.png` (uint8, values {0, 255}, 512×512, metadata-free PNG) | ignored |
| Mask manifest | `data/processed/v0/lung_masks.parquet` | ignored |
| Validation report | `artifacts/p1/c05_masks_v0_validation.json` | committed |
| QC sheet | `artifacts/p1/seg_qc_v0/` (contact sheets for P1's visual review) | ignored, or committed thumbnails only, on approval |

**Draft manifest fields:**
- `image_id`, `split` (from C01 v0, for reporting only)
- `mask_path`, `mask_sha256`, `mask_pixel_sha256`
- `lung_area_frac` (float32), `n_components` (int8), `left_present` / `right_present` (bool)
- `lung_x0, lung_y0, lung_x1, lung_y1` (int16), `edges_touched` (int8)
- `seg_model`, `seg_weights_sha256`, `seg_threshold`, `seg_version` (`v0`)

The work plan's C05 is `data/processed/v1/lung_roi.parquet`, with one row per (image, margin) plus sanity and crop fields. This P1-08 output is the **mask part only**, under the v0 layout that was approved for C04. Aligning names with C05 depends on whether the work plan is confirmed as authoritative.

## 4. Validation metrics (all PROVISIONAL; the hard checks must pass before outputs are promoted)

**Integrity (hard checks)**
1. **Coverage:** exactly one mask per C04 v0 `ok` row: 8,400 of 8,400, unique `image_id`, `split` equal to C01 v0.
2. **Format:** every mask decodes as `uint8[512,512]`, values ⊆ {0, 255}; PNG chunks limited to IHDR/IDAT/IEND; file hash and pixel hash match the manifest.
3. **Provenance:** the model name, library version, weights file SHA-256 and τ_seg are recorded; the C04 manifest content hash and pixel digest are re-verified **before** the run.
4. **Determinism:** a stratified sample of 200 images (50 per split; provisional size) is re-segmented and must give **bit-identical** masks. If CPU kernels turn out to be non-deterministic, report the minimum Dice; anything below 0.999 (a provisional threshold) is treated as a failure for review.
5. **Atomicity:** no orphan masks, no leftover staging folder, and C04 v0 is byte-identical afterwards.

**Plausibility (descriptive only: reported, never thresholded in P1-08)**
- Per split: `lung_area_frac` median, IQR, 1st/99th percentiles; distribution of `n_components`; percentage with exactly 2 components; percentage of empty masks; percentage missing a left or right lung; percentage with `edges_touched ≥ 3`.
- A **provisional, descriptive** count of images that P2's existing thresholds (area 10–70%, ≥ 2 components, box ≥ 30%, ≤ 2 edges) would flag. It's for comparison only: the thresholds are not accepted, not D03, and not used to pass or fail anything.

**Quality review**
- A contact sheet of 60 images (provisional size) is reviewed by P1: 30 at random, stratified by split and category, plus 30 from the tails (smallest and largest area, 0 or 1 components, truncated). Findings are recorded in the report.
- *Optional, only if the P1 lead approves and P2 shares its masks:* per-image Dice against P2's existing masks, as a consistency check between two runs of the same model. P2's masks would **not** be treated as ground truth, and disagreement would be investigated without assuming either side is correct.
- *Accuracy (later, not P1-08):* TBX11K has no lung ground truth. Real segmentation accuracy (Dice/IoU) can be measured on Montgomery's manual lung masks when P1-11 brings in the external data.

## 5. Dependencies

| Dependency | State | Blocks P1-08? |
|---|---|---|
| C04 v0 `img512` (8,400) | ✅ ready, verified | no |
| C01 v0 `split` (reporting only) | ✅ ready | no |
| torchxrayvision 1.5.7, torch 2.15.0 | ✅ installed, **CPU-only build** (CUDA not available in this venv) | no, but slower (see §6) |
| scipy (connected components) | ✅ declared as `scipy==1.17.1` in `requirements/p1.txt` (P1-08a; committed for review) | no |
| **PSPNet weights** | **not cached** (`~/.torchxrayvision` absent). The P1-08a code never downloads them: `load_pspnet` refuses to build the model unless the weights file is already on disk | **yes**, needs approval for the network download |
| Weights / training-data licence | Library is Apache-2.0. TA-17 2.13 (P4, 2026-12-05): option (b), ask the TorchXRayVision maintainers in writing which licence covers `pspnet_chestxray_best_model_4.pth` and whether it allows local research use and sharing the masks. NIH image terms are recorded in D05 as secondary evidence only; the checkpoint's training data is itself unclear (`docs/p1_licence_evidence_2026-12-05.md`). | **yes**, before the download and before any real-data run |
| D03, D08, D09, C01 v1 | not needed for P1-08 (needed by P1-09 and P1-10) | no |
| Work-plan authority (paths v0/v1, C05 layout) | unresolved (team question 5) | no, if the draft paths above are approved |
| P2 overlap | P2's existing script and masks (§1a) write into `data/processed/v1/`, P1's namespace. They're not reviewed and not accepted by P1. | no, P1-08 doesn't use them. Which masks become the reference is **undecided**. |

## 6. Compute and resources

- **CPU-only.** P2 reports about 2.1 s per image for the *whole* pipeline on CPU. PSPNet alone is likely ~1–2 s per image, so roughly **2.5–5 hours** for 8,400 images on this laptop. A 50-image benchmark comes first and replaces this estimate.
- **Resumable runs (`--resume`):** an interrupted run keeps its staged per-image results, and the next `--resume` run continues from them. Staging is reused only if the run's fingerprint matches: settings, weights hash, C04 and C01 hashes, limit, the ordered list of selected images, `--threads`, the torch/torchxrayvision/numpy/scipy/Pillow versions and a hash of the segmentation code. Each reused image is reused only if its mask and record revalidate; anything else is discarded or segmented again. An exclusive lock file allows one `--resume` run at a time (a second run exits with code 4), and masks are written atomically. Staging is kept after an interruption and after a refused promotion (exit 2), so a rerun with `--force` needs no segmentation. Promotion still happens only after full validation. The left/right presence flags of reused images are trusted, not recomputed (open mask-form decision). Tested with a stub model only.
- **GPU is optional.** Installing a CUDA torch build would cut the runtime, but it changes the environment and so needs approval. The recorded versions would show which build was used.
- **Disk:** binary 512×512 masks compress to a few KB each, so about 50 MB in total, plus staging during the run.

## 7. Implementation outline (items 1–3 implemented in P1-08a and committed for review; items 4–5 not started)

1. `src/p1_data/segmentation.py`: `load_pspnet(cache_dir)` (uses an existing local weights file only, never downloads, records the weights SHA-256), `prepare_input(img512)`, `lung_masks(model, img512)` → `(left, right)`, `combine(left, right)` → stored {0, 255} mask, `mask_measurements(left, right)`, `measurements_from_stored(mask)`; no image or manifest I/O.
2. `src/p1_data/make_masks.py`: CLI. Verifies the C04 input hashes, then segments, stages, validates, promotes and writes the report (`build_masks`, `validate_masks`, `describe`, `promote`, `main`).
3. Tests (`tests/test_p1_segmentation.py`, 42 tests), run offline with a stub segmenter so no download is needed:
   - shape, dtype and values of masks;
   - measurements on synthetic masks (two blobs, one blob, empty, touching edges);
   - determinism;
   - coverage and orphan detection;
   - failing validation publishes nothing;
   - C04 is left untouched.
4. A 50-image benchmark, then the full run, then the QC review, then the report.
5. One commit with code, tests, the report and a short results note. Masks stay git-ignored.

## 8. Approvals (status as of 2026-12-05)

- [x] P1-08a only: stub-based code and offline tests (§7 items 1–3). Approved by the P1 lead on 2026-12-02; implemented and committed for review (2026-12-05)
- [ ] The rest of P1-08 (§7 items 4–5: benchmark, full run, QC review, report)
- [x] Library version: `torchxrayvision==1.5.7` pinned in `requirements/p1.txt` (P1 lead, 2026-12-02, for P1-08a)
- [ ] Network download of the TorchXRayVision PSPNet weights, and recording of their licence. **On hold** (TA-17 2.13, option (b), P4, 2026-12-05) until the maintainers confirm terms covering local research use and sharing the masks. Then D05 records their reply, the release URL and the downloaded file's SHA-256 before P1-08 runs.
- [ ] Output paths and draft fields in §3 (v0 layout, mask part only), or a C05 layout once the work plan is confirmed. P1-08a implements them as a **draft** (`MASK_SCHEMA_STATUS`); they are not the C05 contract and remain open.
- [x] τ_seg = 0.5 (`sigmoid > 0.5`) and the component rule (8-connected, ≥ 2,622 px, i.e. 1% of the frame rounded up) as P1-08 settings, not D03 (P1 lead, 2026-12-02)
- [ ] Determinism sample and threshold, and the QC sample size (§4). The P1-08a code uses the provisional values (50 per split; Dice 0.999); they are not separately approved. The QC sheet is not implemented.
- [ ] CPU-only run (about 2.5–5 h), or approval to install a CUDA torch build
- [x] Declaring `scipy` in `requirements/p1.txt`: `scipy==1.17.1` (P1 lead, 2026-12-02); committed with P1-08a (2026-12-05)
- [ ] Which masks are the reference (P1's, P2's, or P1's after a cross-check), decided with P2. Until then, P2's existing work (§1a) is not accepted.
- [ ] Whether to ask P2 for its masks for the optional Dice consistency check

P1-07, P1-06b, D03, D08 and D09 remain untouched by this plan.
