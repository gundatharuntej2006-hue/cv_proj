# Contract Change Request CCR-001

**CCR ID:** CCR-001 (number assigned by P4, 2026-12-04)
**Title:** C06: add a full-image box file per split, and pin down the cropped-file details
**Author:** P1 (Tharun)
**Date:** 2026-12-03 (v3: 2026-12-04; filed 2026-12-04)
**Target Contract:** C06 (Lesion Boxes, COCO); touches C05 (crop-box convention, TA-22)
**Status:** APPROVED 2026-12-05 (contracts README rule 3: producer P1 and consumers P3 and P4 have all
signed). Filed and merged to `main` (PR #5, 2026-12-04). Section 4 is complete. P4 signed by the PR #5 review
of 2026-12-04; P3 signed on 2026-12-05 (written message to P1). The technical text is unchanged from v3. Covers TA-19, TA-20, TA-21, TA-23 and uses TA-22. No C06
file has been produced from real data.

**Changes in v2 (after P3 review, 2026-12-03):**
- Cropped files are tied to a D24 study arm and its agreed detector margin, not to D09 (D09 governs P2
  classifier preprocessing).
- The clipping order is stated: clip the endpoints, then recompute `w`, `h` and `area`.
- `orig_bbox_512` is the box in the full 512 frame (clipped to the frame), the same as in the full-image file.
- P3 confirmed §1.1, TA-22, `visible_frac` and keeping every positive-area box (P3's loader applies its own
  minimum box size when it builds training targets).

---

## 1. Description of Change

### 1.1 New file family (TA-20 option a)

`data/boxes/v1/coco_{split}_full.json`: every original lesion box, in the 512 × 512 frame, uncropped.
This is the file P3's code already looks for (`src/p3_det/data/boxes.py` on `ritika`).

| Element | Rule |
|---|---|
| `images[]` | One entry per C01 image of that split with `tb_label` 0 or 1 (rows withheld as uncertain and `excluded_duplicate` rows are left out). `file_name` = the C01 `image_id` (P3 keys boxes by `file_name`). `width` = `height` = 512. `crop_box` = `[0, 0, 512, 512]`. |
| `annotations[]` | One per original box. `category_id` = 1, `iscrowd` = 0. `bbox` = `[x, y, w, h]` in 512 coordinates (floats, not rounded). `area` = `w × h`. `orig_bbox_512` = same as `bbox` (kept so one reader handles both families). `tb_subtype` as in 1.3. |
| `categories` | `[{"id": 1, "name": "tb_lesion"}]` |
| Images without boxes | Present in `images[]` with no annotations. |

**Box transform to 512 coordinates:** `standardise` (P1-05) resizes the whole image to 512 × 512 with no
padding and no aspect-ratio preservation. So `x512 = x × 512 / orig_w`, `y512 = y × 512 / orig_h`, and
the same for the far corner. Steps:
1. Convert `[x, y, w, h]` to corners `x0 = x`, `y0 = y`, `x1 = x + w`, `y1 = y + h`, and scale each corner.
2. Clip the corners to `[0, 512]`.
3. Recompute `w = x1 − x0`, `h = y1 − y0`, `area = w × h`.

Where the source is already 512 × 512 the scaling is the identity. A box with no positive area after step 2
fails the build (it would mean a corrupt annotation).

### 1.2 Cropped files, details the current spec leaves open

`data/boxes/v1/coco_{split}_m{margin:.2f}.json` (for example `coco_development_m0.10.json`) is produced
**only for a crop arm approved for the D24 study, at that arm's agreed detector margin** (P3 owns D24).
P3 needs these files before the crop arm is compared and the D24 winner is selected, so they are built
for each approved arm, not only for the winner. D09 governs P2 classifier preprocessing and does not set
the detector margin. Until an arm is approved, no cropped file is produced.

| Element | Rule |
|---|---|
| `images[]` | `crop_box` = `[x0, y0, x1, y1]` from C05 for that margin (half-open, TA-22). `width` = `x1 − x0`, `height` = `y1 − y0`. Full-image fallback rows have `crop_box` `[0, 0, 512, 512]`. |
| `annotations[].bbox` | The 512-frame box's corners clipped to the crop, then shifted by `(x0, y0)` into crop coordinates; `w`, `h` and `area` recomputed after clipping. |
| `annotations[].orig_bbox_512` | The box in the full 512 frame, as in the full-image file (not clipped to the crop). |
| `annotations[].visible_frac` | **New:** clipped area ÷ original area (TA-23 option a: no minimum, so every clipped box with positive area is kept). |
| Fully outside boxes | Left out of the cropped file, listed in `outside_crop_v1.csv`, and always present in the full-image file. |
| Full-image fallback images | Kept in the same cohort with `crop_box` `[0, 0, 512, 512]`. P3 proposes, for D24, to keep them in the development cohort and report how many fell back; the C06 validator reports the count per file. |

`outside_crop_v1.csv` columns (proposed): `image_id, split, margin, orig_x, orig_y, orig_w, orig_h, tb_subtype`.

### 1.3 Subtype mapping (TA-21)

| TBX11K category | `tb_subtype` |
|---|---|
| ActiveTuberculosis (972 boxes in train + val) | `active` |
| ObsoletePulmonaryTuberculosis (239 boxes) | `latent` |
| PulmonaryTuberculosis (category 3, 0 boxes) | **the build fails** (no silent mapping) |

### 1.4 Which splits (TA-19)

| Split | Full-image file | Notes |
|---|---|---|
| `train`, `development`, `calibration` | produced | open splits |
| `internal_test` | produced now (TA-19 option a) | sealed. Read only through the guard; never used by P3 development tooling |
| `challenge_test` | **not possible** | TBX11K publishes ground truth for train and val only |
| `external_test` (C02) | not applicable | Shenzhen and Montgomery have no boxes |

### 1.5 Release index (TA-34, separate decision)

Each C06 file is listed in the release index with its path, split, margin (or `full`), image count, box
count, SHA-256, and the C01 / C05 versions it was built from (and their SHA-256). For the pixel-digest
field, TA-35 option (c) is proposed: `"not_applicable"` plus the `built_from` C04 digest.

## 2. Rationale & Clinical/Technical Motivation

- D21 and P3-05 evaluate detection against **all** original boxes. The current C06 spec drops boxes that lie
  fully outside the crop, so no contract file carries them (P3 contract note 11).
- P3's D24 candidates include full-image arms, which need full-image boxes whether or not any crop arm is approved.
- The current spec does not state the crop-frame shift, the subtype field, the crop-box convention or the
  file name format. P3 and P1's mocks already use `orig_bbox_512`, `tb_subtype` and `crop_box`, which are not in the spec.

## 3. Impacted Modules & Consumers

- **Producer:** P1 (`p1_data`, P1-10).
- **Consumers:** P3 (`p3_det.data.boxes`, `p3_det.data.dataset`, `compare_preprocessing`); P4 (evaluation).
- **P2:** not a consumer.
- **No change for:** C01, C04, C14.
- **C05:** gains the TA-22 statement only.

## 4. Migration Plan & Mock Updates

- [x] P1 mocks: `mock/data/boxes/v1/coco_{split}_full.json` added and `visible_frac` added to the cropped mocks (`tharun` at `aae541b`; verified by P3 on 2026-12-04).
- [x] P1 validator, run before publishing (P1's atomic publish pattern): `src/p1_data/boxes.py` (`validate_c06`, `check_c06`, `validate_tree`, CLI `python -m p1_data.boxes <data root>`), tested on the mocks in `tests/test_p1_boxes.py`. It checks:
  - `file_name` matches C01 `image_id` and the split;
  - the set of boxed images matches C01 `has_boxes`, and per-image box counts match C01 `n_boxes`;
  - box counts per subtype;
  - every box lies within `[0, 512]` with `w, h > 0`;
  - in the full file, `orig_bbox_512 == bbox`;
  - in cropped files, `crop_box` equals C05 and satisfies `0 ≤ x0 < x1 ≤ 512`;
  - kept + outside = original boxes per image;
  - also: `categories`, `area = w × h`, `tb_subtype` in {`active`, `latent`} (a `latent_tb` image carries no `active` box), `visible_frac` equals the clipped share, and each `outside_crop_v1.csv` box really lies outside its crop.

  It reports, per file, the image and box counts, the boxes per subtype, the number of full-image fallback images and the number of outside boxes.

  After P4's review of `63e9df1`:
  - malformed `crop_box` values and zero-area or out-of-frame `orig_bbox_512` are reported as errors, never raised;
  - invalid `outside_crop_v1.csv` rows are rejected before they count toward the C01 totals.

  After P3's review of `63e9df1`: for each image, a cropped file's kept boxes (by `orig_bbox_512`) plus its
  outside-crop boxes must reproduce the originals in `coco_{split}_full.json`, in coordinates, subtype and
  multiplicity. A cropped file without the full file of its split is an error.

  All of these are covered by regression tests.
- [x] Validators in `tbcore`: **P4 decided (2026-12-04): yes**, implemented in this PR at P4's request.
  `tbcore.validate_c06_coco` checks what the C06 file itself shows:
  - `crop_box` is four integers, half-open within the 512 frame;
  - `width`/`height` match the crop;
  - full-image files (`coco_{split}_full.json`) use `[0, 0, 512, 512]`.

  It reports all errors together. Tests: `tests/tbcore/test_c06_crop_box.py`. P1's publish validator keeps
  checking each crop against C05.
- [x] C06 entries in `contracts/specs/README.md` and `contracts/README.md` updated in the same change as this
  file; C06 stays v1 (an added file, no field removed).

## 5. Approvals

Approvers named by P4 (2026-12-04): P1, P3 and P4.

| Approver | Role | Status |
|---|---|---|
| P1 (Tharun) | producer | [x] signed 2026-12-04 |
| P3 (Ritika) | consumer | [x] signed 2026-12-05 ("P3 (Ritika) signs CCR-001 §5", written message to P1; technical content confirmed 2026-12-03) |
| P4 (Kunal) | consumer and governance steward | [x] signed 2026-12-04 by PR #5 review [6194156412](https://github.com/gundatharuntej2006-hue/cv_proj/pull/5#pullrequestreview-6194156412) (APPROVED at `e40ebb2`; P4 asked that it be recorded as the P4 signature) |
| Guide | not required | P4 decision, 2026-12-04: the change does not alter the evaluation criterion. The full-image file provides the original boxes evaluation already requires. The guide may review the resulting study outputs later. |

**Where it is filed:** at P4's request (2026-12-04), P1 files it as
`contracts/ccr/CCR-001-c06-full-image-boxes.md` in one commit on `tharun`, together with the C06 entries in
`contracts/specs/README.md` and `contracts/README.md`, for P4 review in PR #5. P4 approved PR #5 on 2026-12-04
and merged it to `main` (`c9cedf8`).

**Status:** P1, P3 and P4 signed; CCR-001 is approved.

**Linked decisions:**
- TA-19: P1, P4.
- TA-20: P1, P3, P4.
- TA-21: P1, P3.
- TA-22: P1 owns; P3 confirmed 2026-12-03.
- TA-23: P1, P3, P4.

**Not blocked by this CCR, but needed before any real file:** C01 v1 (P1-07) and, for cropped files, an
approved D24 crop arm, C05 and the PSPNet weights (TA-17).

**Mocks:** published on `tharun` at `aae541b` (now on `main` through PR #5) and verified by P3 on 2026-12-04.
