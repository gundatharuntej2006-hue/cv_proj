# P1 licence evidence for TA-17 / D05 (retrieved 2026-12-03)

**Status:** evidence only. TA-17 is **not decided** and D05 is **not locked**. The draft D05
record (`docs/p1_d05_licences_DRAFT.json`) cites this file. Quotes are verbatim from the
pages listed. "Fetched directly" means the text was downloaded and read in the P1 session
on 2026-12-03; "via helper" means a helper agent read the page and quoted it, and the quote
was not re-fetched.

## 1. TBX11K dataset

| Source | URL | How read | Statement |
|---|---|---|---|
| Official project page, section "Terms of Use" | https://mmcheng.net/tb/ | fetched directly | "This dataset belongs to the Media Computing Lab at Nankai University and is licensed under a Creative Commons Attribution 4.0 License." (links to https://creativecommons.org/licenses/by/4.0/legalcode) |
| Official code repository, `LICENSE.md` | https://github.com/yun-liu/Tuberculosis/blob/main/LICENSE.md | fetched directly | "The code is released under the Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International Public License … for NonCommercial use only. Any commercial use should get formal permission first" |
| Official code repository, `README.md` | https://github.com/yun-liu/Tuberculosis | via helper | "If you are using the code/model/data provided here in a publication, please consider citing our papers"; "We only release the ground truths for the training and validation sets of our TBX11K dataset." |
| Download pages (Google Drive, Baidu) linked from the README | — | via helper | No licence text. The Baidu share link is reported as expired. |

**Confirmed:** the official project page states CC BY 4.0 for the dataset. The official code
repository states CC BY-NC-SA 4.0 for **the code**; its text does not mention the data.

**Not confirmed:**
- Whether any official source applies the code's NonCommercial/ShareAlike terms to the data.
  None of the pages above says so.
- The earlier note that "the TBX11K annotation JSON says CC BY-NC-SA 2.0" (TA review C1) was
  **not re-checked**: the local annotation file was not located in this session. A possible
  explanation, **not verified**, is the MS-COCO boilerplate `licenses` block that COCO-format
  files often carry.
- The README inside the downloaded archive and the CVPR 2020 / TPAMI papers were not read.

## 2. Shenzhen and Montgomery (NLM) — external test sets (C02)

| Source | URL | How read | Statement |
|---|---|---|---|
| Jaeger et al. 2014, *Quant Imaging Med Surg* (open access) | https://pmc.ncbi.nlm.nih.gov/articles/PMC4256233/ | via helper | "We ask that requesters do not share the datasets outside of their research groups and organization"; "we request that publications resulting from the use of this data attribute the source (National Library of Medicine, National Institutes of Health, Bethesda, MD, USA) and cite the following publications"; "Both datasets were de-identified by the data providers and were exempted from IRB review at their respective institutions." |
| NLM download pages | https://lhncbc.nlm.nih.gov/LHC-downloads/tbxpredict-data-sets.html, https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets/ | via helper | HTTP 403; not read. |

**Confirmed (from the paper):** no named licence; a request not to share outside the
research group and organisation; attribution and citation required. Naming
`CHNCXR_####_X.png` / `MCUCXR_####_X.png`, X = 0 normal, 1 abnormal. Paper counts:
Shenzhen 662 (326 normal, 336 TB), Montgomery 138 (80 normal, 58 TB).

**Not confirmed:** the terms on the current NLM download page; whether the files P1 holds
match the 2014 counts.

**Consequence for P1 (proposal, not a decision):** treat Shenzhen and Montgomery as
"do not redistribute"; never commit their images; C02 holds only file names, labels and
sizes. Sharing derived outputs needs a TA-17 decision.

## 3. TorchXRayVision PSPNet (P1-08 lung segmentation)

| Source | URL | How read | Statement |
|---|---|---|---|
| Installed `torchxrayvision==1.5.7`, `dist-info/licenses/LICENSE` | (local package metadata) | read directly | "Licenses vary by subpackage" … "# Main library (https://www.apache.org/licenses/LICENSE-2.0)" … "# Baseline models (check each model's license)" |
| Model folder licence at tag 1.5.7 | https://github.com/mlmed/torchxrayvision/blob/1.5.7/torchxrayvision/baseline_models/chestx_det/LICENSE.txt | fetched directly | Apache License, Version 2.0 (unmodified template; copyright line "[yyyy] [name of copyright owner]" not filled in). Not shipped in the installed wheel. |
| Weights URL in the installed code (`chestx_det/__init__.py`) | https://github.com/mlmed/torchxrayvision/releases/download/v1/pspnet_chestxray_best_model_4.pth | read directly | — |
| Release `v1` page | https://github.com/mlmed/torchxrayvision/releases/tag/v1 | via helper | No licence text; asset list did not load. |
| ChestX-Det dataset (training data) | https://github.com/Deepwise-AILab/ChestX-Det-Dataset | via helper | Repository licence Apache-2.0 (unfilled template). README: "consists of 3578 images from NIH ChestX-14"; links a separate `.pkl` copy of the PSPNet weights. |
| NIH ChestX-ray14 terms | https://nihcc.app.box.com/v/ChestXray-NIHCC | via helper | Page returned no readable text; **not verified**. |

**Confirmed:** library code Apache-2.0; the `chestx_det` model folder carries an Apache-2.0
licence file.

**Not confirmed:** that the Apache-2.0 file is meant to cover the weights file (no source says
so explicitly); the NIH ChestX-ray14 terms for the training images; whether the GitHub `.pth`
and Deepwise `.pkl` copies are identical. The weights have not been downloaded, so no SHA-256
is recorded.

## 4. Open questions for TA-17 (approvers: P1, P4; guide if needed)

1. Which TBX11K licence P1 records: CC BY 4.0 (project page), with a note on the code licence.
2. Whether outputs derived from TBX11K (C04, C05, C06) and from Shenzhen/Montgomery may be
   shared beyond the team, and with whom.
3. Whether the PSPNet weights may be downloaded and used on the strength of the model
   folder's Apache-2.0 file, and how the unverified NIH terms are recorded.
