# §3 Preprocessing, §5 lung segmentation and ROI (with 12.7)

*Owner: Person 1 (Tharun). Reviewer: Person 2 (P1-16). Code paths and records are named next to each claim.*

## 3.1 One standardisation for every image

Every image, whether stored in advance (TBX11K), built in the sealed window (Shenzhen, Montgomery) or uploaded
to the dashboard, goes through the same function, `p1_data.ingest.standardise` (R1):

1. **Decode.** PNG/JPEG via Pillow (EXIF orientation applied; 16-bit and float images rescaled to 8 bit).
   DICOM via pydicom: modality LUT, then the VOI LUT or window when the file has one, then scaling to
   8 bit; `MONOCHROME1` is inverted so bone is always bright (`src/p1_data/ingest.py`).
2. **Anonymise DICOM first.** Identity-bearing elements (patient name, ID, birth date, institution,
   physicians, accession number and others, plus every person-name element anywhere in the file) are
   deleted *before* any pixel handling, so nothing can leak into an error or a log. The count removed is
   recorded (`phi_tags_removed`).
3. **Greyscale, 512×512.** One channel, bilinear resize to 512×512, `uint8`.
4. **Never raise.** A zero-byte, truncated, wrong-extension or undecodable file returns `UNREADABLE` with a
   short error code that contains no path, tag value or decoder message. The dashboard shows it as an
   unreadable case and the batch continues.

The stored PNGs contain only the IHDR, IDAT and IEND chunks, so no metadata can travel with them
(`src/p1_data/store.py`, `ALLOWED_PNG_CHUNKS`).

**CLAHE.** Both decisions that could use it chose it off: D08 (`decisions/p2_clahe.json`,
`clahe: false`) for the classifier and D24 (`decisions/p3_detector_preprocessing.json`, `clahe: false`)
for the detector. The CLAHE store variant exists in code (`p1_data.store`, clip 2.0, 8×8 tiles) but is not
used in v1.

## 3.2 The image store (C04)

The TBX11K store holds one 512×512 PNG for every C01 row except the 77 excluded duplicates. The C04 v0
store covered all 8,400 train + val images with every validation check passing
(`artifacts/p1/c04_v0_validation.json`); the v1 store used for training is pinned by its digest
`f58e9bc7…` in D24 (`decisions/p3_detector_preprocessing.json`, `input_digests.c04`). Re-standardising
every source reproduced the stored bytes exactly (`artifacts/p1/c04_v0_validation.json`, check
"deterministic rerun"), and each manifest row carries the SHA-256 of its source file and of its PNG
(`docs/p1_c04_schema_draft.md`).

The external rows (Shenzhen, Montgomery) are written to a separate manifest only during the sealed run,
under the P4 `external_test` token (§2.2, `docs/p1_external_readiness.md`).

## 5.1 Lung segmentation and ROI in v1

The work plan had P1 build lung masks (C05), sanity-check them (D03) and crop to the lung box at a
development-chosen margin (C06 crop rows). **None of that is used in v1**, for two recorded reasons:

- the lung-crop arms were dropped on 2026-12-11 while the PSPNet weights licence was still open, so C01 v1
  and its release were built without masks (`-NoCrop`; D01 `build.command`);
- D24 then locked **full images with no crop margin** for the detector (`margin: null`), and the served
  classifier uses full images too (§P2 5.1).

D03 records this as `status: not_used_in_v1` with `data_used: none`, and states that if masks are used
later the sanity ranges must be computed on development by the preregistered rule and locked before any
consumer runs (`decisions/p1_seg_sanity_ranges.json`). The earlier placeholder ranges were never computed
from data and were removed.

Lung segmentation does still run inside the classifier: P2's lungs-only masking applies the TorchXRayVision
PSPNet before the regional embedding (§P2 5.1 step 3, `src/p2_cls/pipeline_v2.py`). That is P2's model
input, not the P1 crop, and it is not cropped: pixels outside the lungs are set to the image mean.

## 12.7 Sanity-check failure rate

Not reported for v1: no P1 crop or sanity check is applied, so there is no failure to count (D03). For
P2's lungs-only masking, the D23 calibration scoring run on the P1 machine recorded **869 of 869**
calibration images masked by the segmenter, none falling back to an empty mask (aggregate from the run's
private record; mask source counts only). Whether this figure belongs in table 12.7 is P4's call.
