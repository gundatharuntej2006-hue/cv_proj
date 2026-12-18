# Operations: report PDF, prediction log and latency (E6)

*Owner: P3. Reviewer: P4.*

## Verification status

The [development factory](../src/p3_ops/verified_pipeline.py) adds the V2
explanation provider to the configured R4 pipeline. It rejects an analysed case
if detector or explanation output is missing. A real public sample showing
the link flag requires locked D23, which P4 locked on 18 December. GPU and CPU E6 both
passed on 18 December (median 0.66 s and 7.16 s; see [Latency](#latency-experiment-e6)).
Detector-only timing cannot establish end-to-end latency.

**Public-image PDF check, 18 December 2026.** Three credited Wikimedia Commons X-rays from the launch kit
(cxr1, cxr4, cxr6; the three with detector boxes) ran through the verified factory on CPU
with D23 locked and the D19 result recorded (this development factory does not require the D19 lock). Each PDF showed the original image beside an aligned Grad-CAM overlay, the lesion
boxes and count, both thresholds, the link-rule state, the disclaimer and the scope statement, and
identified the case only by its salted ID. cxr1 was REFER before the link rule (p_tb_cal 0.756), so the
rule was applied and did not fire. cxr4 (p_tb_cal 0.028) and cxr6 were NOT TB before the rule and moved to
REFER because of detector boxes. Box counts were 45, 170 and 97. The GPU launch-kit reference is 45,
172 and 97: at the 0.011 threshold, CPU and GPU numerics can move a few low-scoring boxes across it.
On these non-TBX11K images the low threshold makes the link rule refer images the classifier scores as
very unlikely TB (see the [limitations](p3_limitations.md)). The PDFs stay off Git.
See the [run instructions](../docs/p3_v2_handoff.md).

## Per-case PDF report

`make_pdf` produces a one-page A4 report for each case [src/p3_ops/pdf_report.py]. It contains:
- the image next to the Grad-CAM overlay, captioned "Attention evidence, not a finding";
- the calibrated TB probability, the final category with a colour tag, both thresholds, the link-rule flag and
  whether it fired;
- the lesion boxes with their scores, and the operating point.

Rejected and unreadable images get a report that shows only the reason and "Send for manual review". The
decision-support disclaimer and scope statement are imported from their single source in `tbcore`, never retyped,
and no PDF is produced without them. The case is identified only by its salted case ID. Free text from the input
is redacted, and an overlay is embedded only if it belongs to the same case.

Tests cover the 7 CaseResult scenario types [tests/p3_ops/test_pdf_report.py]:
- the disclaimer and scope text are extractable from every PDF;
- planted identifiers (DICOM tags and names, user paths, file names, personal names, dates of birth) never appear
  in the text or metadata;
- every file is below 2 MB [tests/p3_ops/test_pdf_report.py].

The integration tests also exercise a synthetic P4 CaseResult through the current
contract validators, PDF generation and C15 logging. The real development output
and dashboard review are pending. [Integration checks](../tests/p3_ops/test_pipeline_integration.py)

## Prediction log (no PHI)

`log_case` appends exactly one JSON line per case to `logs/predictions.jsonl` (contract C15) [src/p3_ops/logger.py].
- **Content.** Each line is built only from whitelisted, type-checked fields: case ID, run ID, status, final
  category, link-rule flag, gate result, calibrated probability, thresholds, operating point, latency and four
  required version fields. A line without its version fields is refused.
- **No free text.** Free text and file paths never reach the log, and version strings are limited to a safe
  character set.
- **Concurrency.** A file lock makes appends safe across threads and processes; tested with 50 parallel writers
  [tests/p3_ops/test_logger.py].
- **No identifiers.** A grep test over a log built from all scenario types, with identifiers planted in every
  free-text field, finds none [tests/p3_ops/test_logger.py].

## Latency (experiment E6)

**Targets.** Under 2 s per image on a GPU and under 10 s per image CPU-only [src/p3_ops/latency.py, TARGET_MS].

**Protocol** [src/p3_ops/latency.py; docs/p3_latency_e6.md]:
- P4's configured full pipeline (`run_batch`) on 100 readable images from the verified C01 development
  split, after 3 warm-up images from the same seeded sample;
- each image timed on its own;
- median and p95 for every stage and for wall-clock;
- the verdict uses the median, taking the larger of pipeline total and wall-clock;
- the aggregate CSV and Markdown identify the C01 version and full pipeline commit. Per-image
  outputs stay on the authorised laptop. CPU testing records peak process memory against the
  8 GB limit. [E6 runbook](../docs/p3_latency_e6.md)

| Mode | Machine | Median total | p95 total | Median wall-clock | n | Target | Verdict | Source |
|---|---|---|---|---|---|---|---|---|
| GPU | RTX 4050 Laptop, Ryzen 7 8845HS, 16 GB | 0.63 s | 0.67 s | 0.66 s | 100 | < 2 s | PASS | [artifacts/p3/latency/e6/e6_gpu.md](../artifacts/p3/latency/e6/e6_gpu.md) |
| CPU-only (8 GB) | Ryzen 7 8845HS, 16 GB, CUDA disabled | 7.13 s | 7.77 s | 7.16 s | 100 | < 10 s | PASS | [artifacts/p3/latency/e6/e6_cpu.md](../artifacts/p3/latency/e6/e6_cpu.md) |

Both runs used pipeline commit `67ec435`, C01 v1 and 100 development images after 3 warm-ups, on
18 December 2026. The verdict uses the larger of the pipeline total and wall-clock medians. One
measured image stopped before analysis in each run. Total and wall-clock count all 100 images, as the
protocol specifies. Peak process memory of the CPU run was 3.12 GB against the 8 GB budget.

Per-stage medians as received, in ms (GPU / CPU): standardise 11 / 12, gate 28 / 879, segment 0 / 0,
classify 154 / 2331, detect 48 / 144, explain 376 / 3788. Explain and classify dominate the CPU time.
These received tables count the stopped image as 0 ms in the stages it never reached, so the
classify, detect and explain rows show n = 100. The E6 summary fix of 18 December leaves those stages out. The corrected
rows (n = 99) follow from `python -m p3_ops.latency --mode <gpu|cpu> --out-dir <run folder> --resummarise`
on the private per-image files. Excluding one image changes these medians very little and does not
affect either verdict. The CPU run needed `CUDA_VISIBLE_DEVICES=-1`, which `_force_mode` now sets.

Detector alone on the laptop GPU (target ≤ 500 ms per image) [src/p3_ops/laptop_checks.py, LATENCY_LIMIT_MS]: TBD: waiting on the `make p3-latency-detect` output.
