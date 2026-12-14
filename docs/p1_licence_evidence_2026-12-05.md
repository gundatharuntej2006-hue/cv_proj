# P1 licence evidence addendum: PSPNet weights and NIH images (TA-17, item 2.13)

**Owner:** P1 · **Date:** 2026-12-05 · **Status:** evidence and a recorded P4 decision. Nothing has been
downloaded; there is no weights SHA-256. This adds to `docs/p1_licence_evidence_2026-12-03.md` §3 and is
cited by the D05 draft (`docs/p1_d05_licences_DRAFT.json`).

## 1. Decision recorded (P4, TA-17 item 2.13, 2026-12-05)

P4 (Kunal) chose **option (b)**:

- P1 asks the TorchXRayVision maintainers to confirm in writing:
  - which licence covers the exact release asset `pspnet_chestxray_best_model_4.pth`;
  - whether that licence permits our local research use;
  - whether it permits sharing the masks we generate.
- **Hold:** no weights download and no real-data P1-08 run until that confirmation is received.
- Google Cloud's NIH image-use and attribution guidance is recorded in D05 as **secondary evidence for
  the training images**. The checkpoint licence is a **separate item**.
- **If the maintainers confirm terms that cover our intended use,** D05 records, before P1-08 runs:
  - their reply;
  - the release URL;
  - the SHA-256 of the downloaded file.

Options (a) "accept the folder's Apache-2.0 as an assumption" and (c) "do not use the weights" were not
chosen.

## 2. The weights release asset (GitHub API, read 2026-12-05)

| Item | Value |
|---|---|
| Release page | https://github.com/mlmed/torchxrayvision/releases/tag/v1 |
| Asset URL (also the URL in the installed code, `chestx_det/__init__.py`) | https://github.com/mlmed/torchxrayvision/releases/download/v1/pspnet_chestxray_best_model_4.pth |
| Size | 272,988,989 bytes |
| Asset last updated | 2022-12-28T16:00:08Z |
| Checksum published by GitHub (`digest`) | none |
| Repository licence as detected by GitHub (`license.spdx_id`) | `NOASSERTION` (GitHub could not match one licence; this does not change the library licence recorded on 3 Dec) |

There is no published checksum, so the SHA-256 recorded at download is the only identity of the file.

## 3. NIH ChestX-ray14 image terms: secondary evidence

| Source | Result (2026-12-05) |
|---|---|
| NIH news release (nih.gov) | HTTP 403, not readable |
| NIH download site (https://nihcc.app.box.com/v/ChestXray-NIHCC) | page loads with no text; `README_CHESTXRAY.pdf` not reachable |
| Google Cloud Healthcare API, public dataset page "NIH Chest X-ray", section "License and attribution" (https://docs.cloud.google.com/healthcare-api/docs/resources/public-datasets/nih-chest) | read; quoted below. P4's decision cites "NIH dataset attribution guidance"; that this is the same page is assumed, not checked. |

Verbatim (Google Cloud, a **secondary source**, not an NIH page):

> "There are no restrictions on the use of the NIH chest x-ray images. However, the dataset has the
> following attribution requirements:"
> - "Provide a link to the NIH download site: https://nihcc.app.box.com/v/ChestXray-NIHCC"
> - "Include a citation to the CVPR 2017 paper:" (Wang et al., ChestX-ray8, IEEE CVPR 2017, pp. 3462–3471)
> - "Acknowledge that the NIH Clinical Center is the data provider"

The page says nothing about redistribution, and nothing about models trained on the images.

If the PSPNet's masks are used, P1 carries the three attribution items wherever they appear (C05 docs,
report). This is about the images. It does not license the checkpoint.

## 4. Open point: which data the checkpoint was trained on

The 3 Dec record links the checkpoint to the ChestX-Det dataset ("3578 images from NIH ChestX-14"). A
maintainer comment puts that link in doubt:

- TorchXRayVision issue #158 (open), https://github.com/mlmed/torchxrayvision/issues/158.
- 2024-08-06, maintainer `ieee8023`: the model documentation points to
  https://github.com/Deepwise-AILab/ChestX-Det-Dataset.
- Another user then noted that this dataset has pathology labels, not the model's 14 anatomy classes
  (lungs, clavicles, heart, and so on).
- 2024-08-07, the maintainer replied: "Hmm, I'm not sure. I reached out to the authors of the model to
  find out of the training data is available. … It may not be made public."
- No later answer is recorded in the issue.

So section 3 may not describe this checkpoint's training images at all. The request to the maintainers
asks about this too.

## 5. Request to the maintainers

| Item | Status |
|---|---|
| Channel | GitHub issue on `mlmed/torchxrayvision` (the repository has issues enabled and no Discussions) |
| Posted | https://github.com/mlmed/torchxrayvision/issues/205, 2026-12-10 15:15 UTC, by P1 (`gundatharuntej2006-hue`). Text as drafted: questions 1–4 on the licence of this asset, local non-commercial use, sharing the generated masks, and the training data. |
| Reply | 2026-12-10 21:06 UTC: Apache-2.0, local use and sharing masks permitted, cite TorchXRayVision. Recorded in `docs/p1_licence_evidence_2026-12-14.md`; the hold in §6 is closed. |
| Response time seen | The five most recent issues (2026-10-17 to 2026-11-26) had no comments when read on 2026-12-05. A reply may take a while. |

## 6. What stays blocked

- Downloading the weights (P1-08 plan §8, "Network download").
- P1-08 items 4–5 on real data (benchmark, full run, QC, report), and so C05.
- Everything that needs C05: a D24 crop arm and P2's D09 rerun (item 1.6).

P1-08a (stub-based code and offline tests) is not affected.
