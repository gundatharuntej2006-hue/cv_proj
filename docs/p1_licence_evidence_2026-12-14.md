# P1 licence evidence: PSPNet weights confirmed (TA-17 item 2.13, closes the hold)

**Owner:** P1 · **Date:** 2026-12-14 · **Status:** evidence for D05 (`decisions/p1_licences.json`). This
follows `docs/p1_licence_evidence_2026-12-05.md` §5–6 and closes the hold P4 set there (option (b)).

## 1. Maintainer reply

| Item | Value |
|---|---|
| Where | https://github.com/mlmed/torchxrayvision/issues/205#issuecomment-7600450167 |
| Who | `ieee8023` (Joseph Paul Cohen, TorchXRayVision maintainer; GitHub association: member) |
| When | 2026-12-10 21:06:34 UTC |

The reply, question by question (quoted):

1. *Which licence covers `pspnet_chestxray_best_model_4.pth`?* "It is my understanding that the weights are
   under the Apache license. The source repo is here: https://github.com/Deepwise-AILab/ChestX-Det-Dataset".
   He quotes a 2023 email from the ChestX-Det author (Jie Lian), who points to that repository's LICENSE
   and agrees to the model being added to TorchXRayVision.
2. *Local, non-commercial research use?* "My understanding of the Apache license is yes."
3. *Sharing the generated masks; attribution?* "My understanding of the Apache license is yes. If you
   access this model using the XRV library I request that you to cite it."
4. *Training data?* "The dataset is discussed in the original repo, that is all the info I have."

## 2. Upstream licence checked

`Deepwise-AILab/ChestX-Det-Dataset`, file `LICENSE`: **Apache License 2.0** (GitHub licence API:
`spdx_id: Apache-2.0`), read 2026-12-14.

## 3. The weights file

| Item | Value |
|---|---|
| Release asset | https://github.com/mlmed/torchxrayvision/releases/download/v1/pspnet_chestxray_best_model_4.pth |
| Size | 272,988,989 bytes, the same size as the release asset recorded on 2026-12-05 |
| SHA-256 | `019b167eac6b729fc1bb92bbbc185fc1730aaa65819f4e3fe718186cadc044fc` |
| Local copy | `~/.torchxrayvision/models_data/` on the P1 laptop, written 2026-12-12 02:04 UTC by TorchXRayVision's automatic download during D23 set-up |

**Order of events, recorded plainly:** the file was downloaded after the maintainer's reply (2026-12-10)
but before this record, so the hold's step "D05 records the reply, the URL and the SHA-256 first" ran in
the wrong order. The file is the official release asset (same URL and size); no masks from it were used
in any P1 artifact before this record.

## 4. What this decides for D05

- **PSPNet weights: usable** for local research use and for sharing the generated masks, under Apache-2.0
  (P1 decision, 2026-12-14, on the maintainer's written answer).
- **Duty:** cite TorchXRayVision (Cohen et al.) wherever the masks or the model are used, and cite the
  ChestX-Det source (Lian et al., "A Structure-Aware Relation Network for Thoracic Diseases Detection and
  Segmentation").
- **Still open, stated as a limitation:** the checkpoint's training data. The maintainer gives no more than
  the ChestX-Det repository, and in issue #158 (2024-08-07) he was unsure whether ChestX-Det is the source.
  The NIH ChestX-ray14 terms (secondary evidence, 2026-12-05 §3) may or may not apply.

## 5. Unblocked by this

- P1-08 items 4–5 on real data (masks, QC), and so C05 and D03.
- The PSPNet lung masking used by P2's regional embedding (`scripts/p2_31b_embed_regional_missing.py`),
  which D23 needs.
