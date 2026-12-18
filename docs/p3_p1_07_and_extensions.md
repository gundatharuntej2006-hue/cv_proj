# P3 preparation for P1-07 and optional extensions

> Historical planning notes. The [current decision procedure](../decisions/README.md) supersedes earlier guide sign-off instructions.

## Batch-01 viewing gate

Tharun confirmed all seven P1-07 rev 4 items are agreed. Ritika's
appointment covers Batch-01. Proposed TA-17a v4 uses separate sessions
on Atul's offline laptop, with the mapping kept away from the device and
verdicts recorded independently on paper or on each viewer's own laptop.
No copy leaves Atul's custody. Atul posts the mapping commitment before
review. Each viewer records packet-file hashes at the start of the session
for comparison at reveal. Kunal accepted v4 and confirmed that packet
preparation requires all four recorded ACCEPTs and a guide acknowledgement
of v4. Keep the mapping sealed through recorded adjudication. The guide's
earlier decision is background. Kaggle R-7 v2 remains unapproved.

## P1-07 reply to Tharun (historical draft)

> Hi Tharun, could you send the final wording or exact revision for R-3, R-6,
> R-7, and the neutral-ID procedure? I’ll reply to each item against that
> revision so the team can record the decision. I’m willing to review Batch-01,
> subject to confirming my prior exposure from memory. I’ll wait for the
> approved blinded packet before starting the review.

Use this reply once Tharun circulates the final wording. Replace each blank
with your own response. Where you reject an item, give the specific wording
or handling change that would resolve it.

> Hi Tharun, these are my P3 responses to P1-07 revision **[revision or date]**.
>
> - **R-3:** [Accept / Reject] — [reason or requested change]
> - **R-6:** [Accept / Reject] — [reason or requested change]
> - **R-7:** [Accept / Reject] — [reason or requested change]
> - **Neutral-ID procedure:** [Accept / Reject] — [reason or requested change]
>
> Please record my responses against this revision and share the team’s final
> disposition when it is available.

Tharun authorised CPU E6 at `D:\tb-triage-e6\E6-CPU` on 4 December.
Track the private Kaggle upload proposal separately alongside the R-7 response.
[P3 handoff](p3_handoff.md)

## 3.10 Optional extensions after the core work

### RT-DETRv2 detector comparison

- Start with the pinned RT-DETRv2 source referenced in the
  [licence and feasibility record](p3_dfine_feasibility.md). Record the source
  commit, starting-weight licence and checksum, model size, training seed,
  schedule, and actual compute used.
- Compare against the approved D-FINE baseline on the same verified C01
  train and development splits, D24 preprocessing and original C06 evaluation
  boxes. Match the training budget where feasible and record any differences.
- Report development AP50, FROC at the same false-positive rates, paired
  confidence intervals where supported by D21, cohort counts, and timing
  under the same measurement setup. Save a separate config, run manifest,
  detections and comparison table for review.

### Pixel-level lesion segmentation

- Check whether independently annotated **lesion masks** are available for
  development evaluation. C05 provides lung geometry and C06 provides lesion
  boxes. Pixel-level accuracy requires a lesion-mask reference.
- If the approved inputs contain only boxes, scope the experiment as
  box-supervised feasibility. Use a synthetic fixture to check mask geometry
  and output format before using approved development data. Report only
  measurements supported by the available annotations.
- If independently annotated lesion masks are available, fix the evaluation
  cohort and mask protocol before training. Report Dice and IoU with the
  number of evaluated cases and the handling of images without lesions.
  Keep the extension evidence with its own config, manifest and report.

Both work items are outlined in the [project methodology](methodology.md).
