# §11 Worklist and dashboard, §15 user interface, usability and scope honesty

*Owner: Person 1 (Tharun). Reviewer: Person 2 (P1-16). Screenshots and the overflow measurements are in
`docs/p1_usability/`; the usability record is `docs/p1_usability.md`.*

## 11.1 What the dashboard is

A Streamlit app (`src/p1_app/dashboard.py`) for a technician or clinician who uploads chest X-rays and needs
them sorted for confirmatory testing. It is a thin layer over the pipeline:

- every file goes through **R4 `run_case`** (`p4_pipeline.api`), written to a private temporary file that is
  deleted as soon as R4 returns;
- the page shows the returned **CaseResult (C14)** through a pure view model (`src/p1_app/view.py`) and never
  recomputes a probability, a threshold or a category;
- the thresholds shown are the locked ones as returned (D23). The one exception is a clearly labelled
  what-if preview (§11.4), which never changes a stored result.

## 11.2 Pages

| Page | Job |
|---|---|
| Upload | single or batch upload of PNG, JPEG or DICOM; each file analysed once per session |
| Results | the worklist, most urgent first, with counts per category and a strip of where the batch falls on the probability scale |
| Case | the verdict, calibrated probability with the locked thresholds, key findings, detector boxes, pipeline stages, provenance and timing; **PDF report** (R3) and JSON download |
| Operating point | the locked D23 thresholds, calibration-split sensitivity/specificity (C13), what-if preview and override logging (P1-14) |
| About & safety | intended use, WHO targets as targets (not results), review status, disclaimer and scope |

## 11.3 Worklist

Rows are ordered TB, then Refer, then Not TB, then cases without a verdict; within a group by calibrated
TB probability, highest first; ties keep upload order (`view.worklist`). Each row shows the file, the
category (always as text with an icon, never colour alone), the calibrated probability, the lesion count
and the processing time.

Cases without a verdict say why: **rejected by the quality/OOD gate** (send for manual review),
**unreadable** (the short error code), **a pipeline component unavailable** (not blamed on the image), or
**score only** while the triage thresholds are not locked, in which case the uncalibrated score is shown,
labelled as such, and no category is given. A corrupt file in a batch does not stop the batch.

Detector boxes are drawn on the upload, each with its score, and listed with their coordinates
(`view.draw_boxes`). D24 fixes their frame: the whole image resized to 512 × 512, which is what
`p1_data.ingest.standardise` does, so a box maps back to the upload by scaling x by width/512 and y by
height/512. For a DICOM upload, which has no preview, the boxes are only listed. A detector-triggered
upgrade (link rule, NOT_TB → REFER) is stated on the case page.

## 11.4 Operating point viewer (P1-14)

The default is D23 exactly, read from the locked record; until D23 is locked the page says there is no
operating point yet (`view.locked_operating_point`). A slider previews a different **lower** threshold:

- calibration-split sensitivity and specificity at the locked and at the what-if value come from the C13
  curve that D23 names, labelled as classifier-only (the link rule is not applied to C13);
- the what-if category of each case in the session uses R4's own rule (`p4_stats.triage.triage_case`) and
  is shown beside the stored category, which does not change;
- **Log this override** writes one prediction-log line (C15) per triaged case through R3 `log_case` with
  `operating_point = "user_override"`; the logged records are copies, and the stored results keep
  `locked_default`.

Tests: `tests/test_p1_threshold_viewer.py` (default equals D23, stored categories unchanged after an
override, C15 lines written).

## 15.1 Usability at 1366×768 (P1-15)

All five pages and the three case tabs were rendered at 1366×768 in Chrome and measured: **no horizontal
scroll on any of 19 views**, and the decision-support disclaimer and the scope-honesty text present on every
one (`docs/p1_usability/overflow_1366x768.json`). These screenshots use synthetic images and the seven
synthetic C14 fixtures (`mock/fixtures/case_results/`), so they test layout, not results.

One problem was found and fixed: opening a case from the worklist kept the worklist's scroll position, so
the case opened about 800 px down, below its verdict. Opening a case or changing page now scrolls to the
top.

TB-Triage is delivered as a prototype, so the unaided technician walkthrough was dropped from scope; the
usability check is the 1366×768 layout check above (`docs/p1_usability.md` §1).

## 15.2 Scope honesty

The disclaimer and the scope statement have one source, `tbcore.disclaimer` (P4). The dashboard imports
them, never retypes them, and shows both in the footer of every page; a test opens every page and checks
for both (`tests/test_p1_usability.py`). The PDF (R3) carries the same two texts. While P4 has not reviewed
the R4 providers, the Upload, Operating point and About pages also show *"Not for clinical or study use"*,
and the sidebar shows *Research prototype · not reviewed* on every page (`view.PROVIDERS_REVIEWED`).

The WHO target product profile (sensitivity ≥ 90%, specificity ≥ 70%) is shown on the About page as a
**target**, never as a result of this tool. Sensitivity and specificity on the Operating point page are
labelled as calibration-split, classifier-only figures.
