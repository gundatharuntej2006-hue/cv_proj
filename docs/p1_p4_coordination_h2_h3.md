# P1 → P4 coordination: placeholder lung crop (H2) and blank-image loader (H3)

**Between:** Tharun (P1) and Kunal (P4) · **Dates:** first raised 2026-11-19; decisions 2026-12-03
**Status:** agreed. Kunal confirmed on 2026-12-04 that this note reflects P4's decisions. No P4 code, shared
contract or schema has been changed by P1.

## Outcome

| Item | Decision (source) | Who acts | State |
|---|---|---|---|
| **H2**: `CXRPreprocessor.segment_and_crop` returns a fixed crop, a constant `lung_area_ratio` and always applies CLAHE | P4 retires the legacy `triage_orchestrator` (P4 item 4.4) instead of P1 adding a fallback (Kunal, 2026-12-03) | P4 | open; P4 target 2026-12-05 (item 4.4) |
| **H2 schema**: `LungSegmentationResult` cannot express "not run" or "full-image fallback" | Any change goes to a **separate all-team review**; not part of this note (Kunal) | all | not started |
| **H3**: `TBDatasetLoader` returned a blank image for a missing file and bypassed the guard | **Done** on `tharun` (`5cf3dd9`): a missing file raises `FileNotFoundError`, and sealed splits are refused through `tbcore.guard.check_split_access(..., consume_token=False)`. Tests in `tests/test_p1_data.py`. Kunal: "H3 can be documented as done." | P1 | done |
| **M8**: `OrientationChecker` hard-coded confidences | Used only by the legacy orchestrator; retired with it under item 4.4 | P4 | open; P4 target 2026-12-05 |
| **R1 status casing** | P1's `OK` / `UNREADABLE` is the published interface; P4 adapts. `SEGMENTATION_UNAVAILABLE` (from `p1_data.api.lung_roi`) is treated as a fallback state (Kunal) | P4 | open |

## What P1 provides instead (on `tharun`)

- `p1_data.api.standardise(path) -> StdImage` (status `OK` or `UNREADABLE`).
- `p1_data.api.lung_roi(img512) -> Roi`. Until P1-08 masks exist it returns a **fail-safe full frame**:
  empty mask, `sanity_pass=False`, `fail_reasons=("SEGMENTATION_UNAVAILABLE",)`, `crop_box=(0,0,512,512)`,
  `fallback_full=True`. No CLAHE is applied.
- The real mask (P1-08 to P1-12) is blocked: PSPNet weights are on hold until their licence is verified
  (TA-17), and D03/D09 are not decided.

## Still open

1. P4 item 4.4, targeted for 2026-12-05: removing the legacy orchestrator's placeholder behaviour (H2/M8).
   Until then `main` still produces a fixed crop with CLAHE in every pipeline result. P1 has not changed
   `src/p1_data/preprocessing.py`.
2. Whether the `LungSegmentationResult` amendment is needed at all once the legacy path is gone, and who
   sponsors it.
3. The sanity-check definitions (TA-18) are under P4 review; their values wait for C01 v1 development data.
   The crop-box convention (TA-22) is confirmed by P3.

P1 will not touch `src/p4_pipeline/`, `src/tbcore/` or `contracts/`.
