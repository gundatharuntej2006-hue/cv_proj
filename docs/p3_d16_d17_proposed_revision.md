# PROPOSED: D16/D17 re-pre-registration on locked D24 (draft for team review)

**Status: PROPOSED draft. Not registered, not committed into `decisions/`, not locked.**
Nothing here changes `decisions/p3_det_input_size.json` or `decisions/p3_det_checkpoint.json`.
P3 and P4 review it, the team approves it, and only then does P3 write the new criteria with
the decision tools and commit them before any final run exists.

## Why a revision is needed

The registered D16 and D17 criteria (both pre-registered 2026-10-08, unlocked) still name
"the LOCKED D08/D09 preprocessing". The tools now check for "the LOCKED D24 preprocessing"
(`src/p3_det/select_size.py` `CRITERION`, `src/p3_det/lock_checkpoint.py` `CRITERION`), so
`decisions.load_for_result` refuses both records as they stand. D24 replaced D08/D09 for the
detector under TA-31(a). `docs/p3_detector_preprocessing_protocol.md` (P4 and P3 actions) asks
for versioned D16/D17 pre-registration that keeps the existing rules and references D21.

## Proposed D16 wording (input size)

> The D-FINE TB-lesion detector input size is chosen between 512 and 640 by development AP at
> IoU 0.50 (methodology section 7), computed with p3_det.metrics.ap50 (pycocotools-equivalent,
> full 512-image coordinates, all original ground-truth boxes) on each run's FINAL-epoch EMA
> weights. Both runs use configs identical except input size (same schedule hash: seed, epochs,
> batch size, learning rates, augmentation) and the same approved, LOCKED D24 detector
> preprocessing; runs on provisional preprocessing, and D24 study arms, are not eligible. The size
> with the higher point estimate is kept; an exact tie keeps 512 (native TBX11K resolution). 95%
> CIs: percentile bootstrap over development images, stratified TB/non-TB, with B and seed from
> the guide-reviewed D21; the paired bootstrap CI of AP50(640) - AP50(512) is reported and does not
> change the rule. Contingency: if the chosen size has development AP50 < 0.05, D16 is not locked,
> tuning stops, and the detector contingency is raised with P4 (negative result reported, link
> rule disabled, Grad-CAM as the main localisation evidence).

Changes from the registered text: "D08/D09" becomes "approved, LOCKED D24"; D24 study arms are
named as ineligible (the tools already refuse them); "B and seed from D21 (default B=2000,
seed 0)" becomes "from the guide-reviewed D21", so no default applies to a reportable result.
Selection rule, tie break and contingency are unchanged.

## Proposed D17 wording (checkpoint / training length)

> The D-FINE detector checkpoint (training length) is the epoch with the highest development AP
> at IoU 0.50 (p3_det.metrics.ap50 on the EMA weights, as logged after every epoch in
> train_log.csv to five decimal places) within the fixed P3-06 schedule of the D16-chosen input
> size, trained on the same approved, LOCKED D24 preprocessing as the D16 runs; ties on the logged
> value go to the earliest epoch. Only train (training) and development (selection) are used. The
> checkpoint is that epoch's ckpt_best.pt, identified by its SHA-256; inference uses its EMA
> weights. Its development AP50 is reported with a 95% percentile bootstrap CI over images,
> stratified TB/non-TB, with B and seed from the guide-reviewed D21.

Changes from the registered text: "D08/D09" becomes "the same approved, LOCKED D24 preprocessing
as the D16 runs"; "logged ... to five decimal places" and "ties on the logged value" make explicit
what the tool already compares (it reads `train_log.csv`). The trainer now chooses `ckpt_best.pt`
on the same logged value, so the saved best checkpoint is always the earliest tied epoch.
Peak-AP selection and the earliest-epoch tie break are unchanged.

## Points for the reviewers (not part of the wording)

1. **Comparability evidence.** `select_size` now refuses a 512/640 pair whose GPU type,
   torch/CUDA, cuDNN, D-FINE commit, pip-freeze SHA-256, seeding mode or code bundle differ, unless
   a reason is recorded (`--environment-override`). The 512 and 640 finals run on different
   accounts (Parts C and B), so reviewers should read the D16 difference next to the Stage 1
   baseline replicate gap, as descriptive context only.
2. **Resumed runs** are flagged in the D16 value (`resumed_runs`). The plan is one session per run;
   a resume is a failure guard.
3. **D21 dependency.** `bootstrap_settings()` falls back to B=2000, seed 0 when D21 is not locked.
   `select_size compare --lock` already refuses unless the settings came from the locked, guide-reviewed
   D21 (`src/p3_det/select_size.py`, the `source != "D21"` check). `lock_checkpoint result --lock` does
   not: it only records `bootstrap.source` in `d17_evidence.json`. The proposed D17 wording requires the
   guide-reviewed D21, so enforcing that in the D17 lock path is a code change for P3 after approval.
4. **Order and history.** Register both revisions in one commit before any final run, with the
   tools' `criterion` commands writing the approved text. The tools write and compare their own
   `CRITERION` constant, so the approved wording must first be put into `select_size.py` and
   `lock_checkpoint.py` (today they differ from the text above: no D24-only eligibility sentence,
   "(default B=2000, seed 0)", no "logged ... five decimal places"). Until then `select_size compare`
   and `lock_checkpoint result` refuse the committed record if it differs from the constant. Keep the 2026-10-08 records in git history
   (do not rewrite them); the commit message should state that the earlier D08/D09 wording is
   superseded by D24 and that no D16/D17 result existed under it.
5. **Open schedule decision.** The LR never decays in the current schedule (MultiStepLR milestone
   500 stepped per epoch over 75 epochs, as upstream D-FINE does) and lr 4e-4 was not rescaled for
   batch 16. If the team changes either, it changes `schedule_hash` for all runs and must be settled
   before Stage 1, not only before the finals.
