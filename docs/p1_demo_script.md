# P1-15 demo script (≤ 5 minutes): upload → worklist → case → PDF

*Owner: Person 1 (Tharun). Used for the live demo and for the backup video (P1-18, `report/demo_video.md`).*

## Before you start

- **Images:** only the team's agreed public X-rays from outside TBX11K and outside Shenzhen/Montgomery (the
  set used in the browser check after D18). **Never** an internal-test, challenge-test, calibration or
  external-test image, and never a file whose origin you cannot name.
- **App:** `streamlit run src/p1_app/dashboard.py` on the laptop with the served bundle and detector; window
  at **1366×768**; browser zoom 100%; notifications off; no local paths, terminals or credentials on screen.
- **State:** fresh session (About & safety → Clear results). Have the PDF viewer ready.
- **Thresholds:** if D23 is locked, cases get TB / Refer / Not TB and the Operating point page is filled in.
  If not, cases show "Score only"; say so, and skip step 5.

## Script

| Time | Do | Say |
|---|---|---|
| 0:00–0:30 | Upload page. Point at the yellow box and the sidebar's *Research prototype*. | "This is decision support for TB triage, not a diagnosis. It sorts chest X-rays so the most urgent go first to confirmatory testing. The models have not been reviewed for clinical use." |
| 0:30–1:00 | Drop the batch of public X-rays. Wait for the progress card. | "Each file goes through one pipeline: quality and out-of-distribution check, lung masking, classifier, lesion detector, calibration and triage. The file is deleted as soon as the result comes back." |
| 1:00–1:50 | Results page: the four count tiles, the strip, the worklist. | "TB first, then Refer, then Not TB, then anything without a verdict, each sorted by calibrated probability. Categories are always written out, never just a colour. A rejected or unreadable image says why and goes to manual review; it never gets a score." |
| 1:50–3:00 | Open the top case. Verdict card, ring with the two locked thresholds, key findings. Open *Detected regions*. | "The calibrated probability sits against the locked thresholds from decision D23. The detector found these boxes; a box is a reason for review, not proof of TB. If the classifier says Not TB but the detector finds a lesion, the case is moved up to Refer, never down." |
| 3:00–3:40 | Click **PDF report**; show the one-page report. | "The PDF has the result, thresholds, model and data versions, the detector findings, the disclaimer and the scope statement. The case is identified only by a salted ID." |
| 3:40–4:30 | Operating point page. Move the slider; show the sensitivity/specificity change and the What-if column. Click *Back to the locked D23 value*. | "These thresholds were set once on the calibration split. Moving the lower one trades sensitivity for specificity; these are calibration figures for the classifier alone. It is only a preview: stored results do not change, and any override is logged as an override." |
| 4:30–5:00 | About & safety. | "The WHO targets, 90% sensitivity and 70% specificity, are targets, not results of this tool. It was checked on retrospective public data only and needs prospective validation before any use." |

## If something goes wrong

- A file comes back **Unreadable** or **Rejected by gate**: show it; that is the intended behaviour.
- **"A pipeline component is unavailable"**: a model file is missing on this machine. Switch to the backup
  video (`report/demo_video.md`).
- The app is slow on the first upload: the first call imports the pipeline and loads the models. Warm it
  up with one image before the audience arrives, then Clear results.
