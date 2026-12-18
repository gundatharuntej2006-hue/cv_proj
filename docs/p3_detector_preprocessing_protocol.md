# P3 Detector Preprocessing Protocol

**Status: D24 draft for team review, 30 November 2026.** Under TA-31(a), D24
is proposed as a separate P3-owned detector preprocessing decision. Atul
confirmed P2 approval for the registry and gate addition. Tharun asked P3 to
circulate the draft and confirmed
the full-image, CLAHE-off baseline is feasible after the C04 refresh. The
full-image CLAHE-on arm needs approval before P1 builds its store. Crop arms
also need approved D24 detector margins, C05 and matching cropped C06.
P4 reviewed the study design and proposed
D24 in [PR #4](https://github.com/gundatharuntej2006-hue/cv_proj/pull/4), subject
to team approval. Confirm P4's position on the final proposal, the P1 input
plan, and explicit D16/D17 re-pre-registration before seeking team approval.
Keep the registry and gate unchanged and hold all real detector comparisons
until the team explicitly approves.

Kunal supports the four proposed arms, keeping full image with CLAHE off
as the baseline and declaring any available subset before training.
Kunal also supports the separate P3-owned D24 and the registry/gate
proposal subject to team approval. Bring the D24 draft, registry/gate
proposal and prospective D16/D17 revisions into a scoped PR #4 follow-up.
D24 selection needs the study evidence and runtime/interface review before lock.

The prospective D21 review uses 2,000 stratified draws, master seed 42,
the SHA-256-derived analysis seed and PCG64. Use one shared draw file and
record its SHA-256. Report paired percentile 95% intervals. A non-finite
point estimate or replicate invalidates the comparison and requires a rerun
after investigating the failure. The guide review and real D21 commit are
still pending.

### Proposed registry and gate change for P4 review

- Register one P3-owned D24 decision with `development` as its study evidence
  split. Require the selected view, CLAHE setting, applicable detector crop
  margin and the reviewed evidence references. Record the approved study arms,
  protocol commit, P1 release and input digests, D21 settings, comparison
  artifacts and runtime/interface evidence.
- Apply the same D24 record requirements in both C16 schema copies and the
  decision validation used by `p4_eval.gate`. Update the gate's required list,
  decision-count messages and sealed access help together. Validate D24's
  approval state and evidence before sealed token issuance. Review how the
  approved record is included in `tbcore.version` decision provenance.
- Test missing, unlocked, malformed and duplicate D24 records with synthetic
  fixtures. Check that a complete fixture set passes decision validation and
  that changing the approved D24 record changes the composite decision digest.
  Run issuance tests with fixture split hashes and isolated token paths.

## Scope

This protocol governs the D-FINE lesion detector.
[D08](../decisions/p2_clahe.json) and [D09](../decisions/p2_crop_margin.json)
concern classification. Atul's [provisional classifier sweep](https://github.com/gundatharuntej2006-hue/cv_proj/blob/atul/docs/p2_d08_d09_recommendation.md)
describes the previous split. Atul's proposed records for the C01 v0 rerun
specify CLAHE off and a 0.00 lung-crop margin, with both records unlocked
and pending review. D09 is also blocked until P2 reruns the sweep with
validated C05 lung boxes. The D09 `mask_source` caveat records that the sweep
used crops built from P2's local PSPNet masks. A 0.00 margin still uses the lung
ROI. The frozen classifier bundles use full images, and changing their serving
preprocessing is a separate decision. Lung cropping can exclude lesions that
the detector is expected to find, and classifier results do not measure that
effect. D24 evaluates detection against all original development boxes,
including lesions outside the crop.

## Detector comparison

Use one D-FINE-S configuration at 512 for this study. The 512 setting is fixed
for the preprocessing comparison. D16 will compare 512 and 640 afterward.

| Candidate | View | CLAHE |
| --- | --- | --- |
| Baseline | Full 512 × 512 image | Off |
| Full-image CLAHE | Full 512 × 512 image | On |
| Lung crop | Lung ROI with margin 0.10 | Off |
| Lung crop with CLAHE | Lung ROI with margin 0.10 | On |

The 0.10 study margin is the existing provisional H4 setting. P1 should
confirm how the CLAHE image is generated and the ROI fallback policy.
For a crop candidate, apply the same P1 geometry and fallback
rule consistently across train and development. Record the CLAHE settings and
whether it is applied before crop generation.

Retain eligible C05 `fallback_full` cases in the development cohort. Their
crop is `[0, 0, 512, 512]`. The comparison records the fallback count
among retained development cases for each arm.

Keep the same train/development split, starting weights, input size, seed,
optimizer, epochs, batch size, augmentation, and model evaluation settings.
Verify the exact C01 split file against P1's published SHA-256 before every
run. The detector runner holds the verified split in memory for both dataset
loaders. Use the P2 sweep as a reference for split verification. Detector paired
intervals follow D21 exclusively.
Select the training schedule from measured T4 feasibility. Record the eligible
training counts and exclusions in each arm, including any positive images whose
boxes are outside the crop or too small after clipping.

## Selection rule agreed with P4

1. Score the final-epoch EMA model for every candidate on the same reviewed
   development images. Map detections back to full 512 × 512 coordinates and
   score against all original development boxes, including out-of-crop lesions.
2. Start with **full image without CLAHE** as the current choice. Visit
   **full image with CLAHE**, **0.10 lung crop without CLAHE**, and
   **0.10 lung crop with CLAHE** in that order. Compare each candidate with
   the current choice. If a candidate replaces it, use that candidate as
   the reference for the next comparison.
3. Replace the current choice only when **both** conditions hold for
   `AP50(candidate) - AP50(current)`:

   - The unrounded point estimate is **at least 0.01 absolute AP50**.
   - The lower bound of the paired 95% confidence interval is **strictly above zero**.

   Otherwise, keep the current, simpler choice. An interval whose lower
   endpoint equals zero does not qualify.
4. In each paired bootstrap replicate, resample development image IDs with
   replacement within TB and non-TB strata. Use the same resampled IDs for
   both candidates. Recompute both AP50 values and subtract them. Take the
   2.5th and 97.5th percentiles of those differences. The prospective
   [D21 addendum](https://github.com/gundatharuntej2006-hue/cv_proj/blob/3d569172d656a26e05ddcb8da21997371d768c48/docs/p4_statistical_protocol_draft_2026-11-24.md)
   defines analysis ID `p3_detector_preprocessing_v1`. Interpret the first
   four SHA-256 digest bytes of UTF-8 `D21:v1|42|p3_detector_preprocessing_v1`
   as an unsigned big-endian integer to derive seed `380664076`. Initialize
   NumPy `Generator(PCG64(380664076))` once. Sort the unique IDs lexicographically
   within each stratum and draw the original stratum size in TB then non-TB
   order for each of 2,000 replicates. Save one UTF-8 CSV with LF newlines and
   columns `replicate,stratum,draw_position,image_id`, using zero-based replicate
   and position values and `tb` or `non_tb` for the stratum. Order rows by
   replicate, then TB before non-TB, then draw position. Use this exact file
   for each paired comparison. If the point estimate or any replicate is
   non-finite, mark the comparison invalid, record the count and affected
   replicate IDs, fix the cause, and rerun the complete study. Retain every
   replicate.
5. Record all four AP50 values, the three comparisons and their intervals,
   development image and lesion counts, eligible training counts, and each
   promotion decision. Include the analysis ID, derived seed, RNG, input
   hashes, replicate count, and SHA-256 of the canonical resampling CSV.
6. Record the reviewed setting with the protocol commit, input checksums, run
   metadata, and result artifacts. Apply it unchanged to both D16 sizes.

If P4 has approved the settings and the draws have yet to be generated, use
`--create-resampling-csv <draws.csv>` with the completed baseline run and the
approved `--resamples` and `--seed`. For the reviewed study, pass that canonical file to
`python -m p3_det.compare_preprocessing` with `--resampling-csv <draws.csv>`,
the approved `--resamples` count, and the approved `--seed` base seed.
The comparison verifies the draw sequence, records the CSV hash and per-replicate
results, and exits with status 2 after reporting an invalid study.
Before calculating AP50 and paired
intervals, verify that the split, manifest, original development annotations,
detector configuration, and initialization are comparable. The comparison also
refuses runs whose GPU, torch/CUDA, cuDNN, D-FINE commit, pinned packages, seeding or
code bundle differ, unless `--environment-override REASON` records why. A declared
same-seed baseline replicate (`--baseline-replicate <run>`) is reported beside the rule
as descriptive run-to-run noise only and never changes the choice. Submit the resulting
choice and evidence for review. The real detector loader reads the selected D24
value after approval. The value records `view` (`full` or `lung`), `margin`
(`null` for full-image inference), and Boolean `clahe`.

Before D24 sign-off, run `python -m p3_det.profile_preprocessing --arm full-off
--out <new-json>` on the verified release. Repeat `--arm` for every feasible arm
and pass `--bundle <compatible-p2-bundle>` for crop arms. The check compares
the serving provider's pixels and crop against C04/C05 on a fixed development
sample and records warmed-up median and p95. Share the aggregate report for
interface review alongside the AP50 evidence.

### What the code accepts as a locked D21 or D24

The trainer, the comparison tools and the Kaggle package builder all read the record with
`p3_det.decisions.reviewed_lock_problem`. A record counts as locked only when its JSON has
`locked: true`, a non-empty `value`, a 40-hex `git_sha`, and non-empty `reviewed_by`,
`locked_at` and `evidence`. Otherwise the tools say, for example, "an approved value and lock are
required". Two more conditions:

- **D21** (`decisions/p4_analysis_plan.json`) also needs `guide_ack: true` and a `value` with a
  positive integer `bootstrap_replicates` (or `bootstrap.B`) and a non-negative integer `seed`
  (or `bootstrap.seed`) that do not conflict.
- **D24** (`decisions/p3_detector_preprocessing.json`) needs `value` = `{view, margin, clahe}` with
  `view` `full` and `margin` `null`, or `view` `lung` and a margin of 0.00, 0.05, 0.10 or 0.15.

Both records must be committed and inside the code bundle the parts attach, so the package is
rebuilt after each lock (`SHARED_VALUES.md` shows the gate status). Locking is a team decision
with P4; no tool in this repository writes these two records.

## Proposed P1 release index interface

P1 owns the TA-34 format and publication. The P3 reader currently supports
`data/releases/tbx11k.json` relative to `TB_DATA_ROOT`. Set
`TB_P1_RELEASE_INDEX` to select a different index file. Confirm this proposed
format against P1's publication before running the study.

```json
{
  "format": "tbx11k_release_v1",
  "files": {
    "c01": {"path": "relative/splits.csv", "sha256": "<P1 digest>"},
    "c04": {"path": "relative/manifest.parquet", "sha256": "<P1 digest>"},
    "c05": {"path": "relative/lung_roi.parquet", "sha256": "<P1 digest>"},
    "c06.train.full": {"path": "relative/train_full.json", "sha256": "<P1 digest>"},
    "c06.development.full": {"path": "relative/dev_full.json", "sha256": "<P1 digest>"},
    "c06.train.m0.10": {"path": "relative/train_crop.json", "sha256": "<P1 digest>"},
    "c06.development.m0.10": {"path": "relative/dev_crop.json", "sha256": "<P1 digest>"}
  }
}
```

A CLAHE-on arm adds a `c04.clahe` entry (the manifest of the separate CLAHE store). C04 also
carries a `pixel_digest`, as the handoff extract writes it.

P1's handoff extract (`python -m p1_data.handoff`, `docs/p1_c01_v1_build.md`
section 7) writes this index at `data/releases/tbx11k.json`, derived from P1's
own draft index next to it, with `pixel_digest` on `c04`. TA-34/35 still has
to settle which of the two formats is canonical.

All file paths are relative to the authorized data root and digests are the
SHA-256 of the delivered bytes. Full-image arms require C01, C04 and the full
annotations. Crop arms require C05 and the corresponding cropped C06 files.
Development scoring always uses the full-image annotations. The run records
the release-index digest and the contracts it used. Use
`--available-arms-only` only once the team has recorded the eligible arms.

Only the train and reviewed development splits are used for this study.
C01 v0 results remain provisional. Confirm how the study will be repeated on
or reconciled to C01 v1 before using its outcome for final training.

## Data handoff and sign-off

- **C01 v1 input plan.** P1 will refresh the C04 baseline against C01 v1
  and build and validate original full-image C06 for train and development
  before handoff. Full image with CLAHE off is feasible at that point.
  For an approved CLAHE-on arm, P1 will build a store with clip limit
  2.0 and an 8 × 8 tile grid. Lung-crop arms remain blocked on TA-17
  (PSPNet weights licence), TA-18/D03 sanity checks, and an agreed D24
  detector margin. Cropped C06 then follows CCR-001.
- **Sign-off.** P3 will review CCR-001 v3 once Kunal files it. Kunal
  will confirm who signs the release index v3. The team still needs
  to approve which arms are eligible for the study.

- **P1** confirmed provisional C01 v0 and C04 v0, including the 8,400
  full-image, CLAHE-off images. The private C01 split stays unshared until
  licensing and the sharing method are agreed. The input plan must confirm
  the reviewed split and annotation coverage, standardized C06 full-image
  box files, CLAHE-on images and parameters, C05 masks and crops, the 0.10
  crop fallback implementation, and out-of-crop lesion counts.
- **P4 and P3** should document P4's position on TA-31(a) and the proposed
  registry and gate addition, then record versioned D16/D17 pre-registration
  for team review. Proposed D16 wording uses approved D24 preprocessing for
  both sizes and keeps the existing final-epoch EMA AP50 selection, 512 tie
  break, and AP50 contingency. Proposed D17 wording uses the D16-selected run
  with the same approved D24 preprocessing and keeps peak development EMA
  AP50 and the earliest-epoch tie break. Both should reference the applicable
  D21 rules and preserve the earlier decision history for audit.
- **P3:** Verify the published C01 and C04 hashes and check the coverage and
  full-image geometry of the original annotations before running comparisons.
  For the provisional handoff, pass `--c04-version v0 --c04-sha256 <P1-published-SHA-256>`
  to the training command. For a verified v1 handoff, use `--c04-version v1`
  and its matching digest. Both loaders use the verified manifest bytes.
  The comparison records the manifest path and digest and refuses mixed versions.
  Run the agreed comparison and share
  the evidence for review. The [provisional runner](p3_completion_status.md#detector-preprocessing-study)
  supports both views. Final training remains gated on approval and integration
  of the reviewed protocol.

### TA-36 reference hashes

Tharun supplied the C01 v0 reference and recomputed the C04 v0 references
read-only for the canonicalisation review with P4. He reported that all
8,400 PNG file hashes matched the manifest.

| Reference | SHA-256 |
|---|---|
| C01 v0 file | `ef552611d966a1760fd557fc335cbfda515f9096b4e2b1be91e0c187030f0af5` |
| C04 v0 pixel digest | `5619d04bf3512d7ec7440c9934e3155d6c05548024f7d33c3f8ae534d8598fe1` |
| C04 v0 canonical manifest content | `ffabce3da9a9435e32c0e315faa1aa22583af24f110526e712560d56d20867e6` |
| C04 v0 manifest file bytes | `c271f7cf6374854375595f88c65b9361e72716005fdffeebccb21344580cf184` |

For each decoded 512 × 512 uint8 image, compute
`pixel_sha256 = SHA-256(b"uint8[512,512]:" + array.tobytes())`.
Sort by `image_id`, serialize each row as `image_id,pixel_sha256\n`
with LF endings, then hash the concatenated bytes with SHA-256. The
approved handoff will carry the hashes for its own release files.
