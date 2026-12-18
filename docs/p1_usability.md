# P1-15 usability record

*Owner: Person 1 (Tharun). Acceptance (work plan P1-15): screenshots of every page at 1366×768 with no
horizontal scroll; a test asserts the banner on all pages; a non-ML user completes upload → worklist →
PDF in ≤ 5 minutes unaided.*

## 1. Layout at 1366×768 — done (2026-12-18)

The real dashboard (`src/p1_app/dashboard.py`) was run with R4 replaced by the seven synthetic C14 fixtures
(`mock/fixtures/case_results/`: TB, Refer, Not TB, link rule fired, gate-rejected, unreadable, lung-crop
fallback) and seven synthetic images. Chrome headless, viewport 1366×768, zoom 100%. Each page was scrolled
through its full height.

| Result | Value |
|---|---|
| Views measured (5 pages, 3 case tabs, scrolled parts) | 19 |
| Horizontal overflow (document, app container, main area) | 0 px on all 19 |
| Elements past the right edge of the window | 0 on all 19 |
| Decision-support disclaimer present | 19 / 19 |
| Scope-honesty text present | 19 / 19 |

Raw measurements: `docs/p1_usability/overflow_1366x768.json`. Screenshots (one per page; synthetic data
only): `docs/p1_usability/*.png`, including the case PDF (`8_case_pdf.png`).

Synthetic results test the layout, not the models. The demo (P1-18) shows the same pages with real R4
output on the team's public X-rays.

## 2. Banner test — done

`tests/test_p1_usability.py` opens Results, a case and every sidebar page in a headless AppTest and asserts
the disclaimer and the scope-honesty text (both from `tbcore.disclaimer`) on each. It also checks that the
case PDF is built by R3 for a TB case, a link-rule case, a gate-rejected case and an unreadable case.

## 3. Findings and fixes

| # | Finding | Fix |
|---|---|---|
| 1 | The scope-honesty text was only on About & safety; the work plan wants it on every screen. | Footer of every page shows the disclaimer and the scope text. |
| 2 | Opening a case from the worklist kept the scroll position: the case opened about 800 px down, below the verdict card. | Changing page or opening a case scrolls to the top (measured: 0 px). |
| 3 | No PDF from the dashboard, but the acceptance flow ends in a PDF. | **PDF report** button on the case page (R3 `make_pdf_with_original`, built once per case in a temporary folder). |
| 4 | On the new Operating point page the slider sat against the review notice. | Spacing added. |

## 4. Technician walkthrough — to do

A person with no ML background, using only `docs/p1_demo_script.md` § "Before you start" for setup and no
help during the task:

1. upload the agreed public X-rays;
2. say which case is most urgent and why;
3. open it and download its PDF.

Record below. Pass: all three steps in ≤ 5 minutes without help.

| Date | Participant (role, no name) | Time | Completed unaided? | Where they hesitated |
|---|---|---|---|---|
| | | | | |
