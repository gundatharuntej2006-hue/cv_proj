# P3-16 · Latency experiment E6

Targets (methodology / README): **< 2 s per image on the GPU** (RTX 4050 laptop) and **< 10 s per image CPU-only**
(8 GB RAM deployment). Verdict on the **median**, p95 shown alongside. Measured once per mode, reported as it is:
nothing is tuned to make it pass.

## Protocol (fixed before measuring)

- Full pipeline: P4's `p4_pipeline.api.run_batch` (R4), one `run_batch([path])` call per image, so every
  image's wall-clock time is measured on its own as a cross-check of `CaseResult.timing_ms.total`.
- Inputs: 103 **development** images (seeded sample, seed 0, readable), given as the original files
  `data/raw/tbx11k/<rel_path>`. The first 3 are warm-up and discarded; 100 are measured. No sealed data.
- Per stage (standardise, gate, segment, classify, detect, explain, total) and wall-clock: median, p95
  (numpy linear interpolation), n. Rejected or unreadable images have fewer stages; n says so.
- Verdict: the larger of the median pipeline total and the median wall-clock, compared with the target.
- CPU mode hides CUDA before torch is imported (`CUDA_VISIBLE_DEVICES=""`) and records
  peak process memory in both aggregate files (`peak_rss_gb` in the CSV).

## How to run

### GPU on Atul's RTX 4050

On 3 December 2026, Tharun (P1, data owner) authorised GPU timing on Atul's RTX 4050 laptop
using the C01 development split and Atul's existing TBX11K copy. This authorisation applies
until R-7 is agreed. Use 3 warm-up cases and 100 measured cases. The aggregate report must
identify the C01 version and pipeline commit.

Use the reviewed pipeline checkout, verified P1 release index and configured R4 factory. Point
`TB_DATA_ROOT` and `TB_P1_RELEASE_INDEX` at the local P1 inputs and release index. The raw root
under `TB_DATA_ROOT` is `data/raw/tbx11k`. Use the existing dataset in place. Keep pipeline
logs, caches and all per-image outputs on Atul's laptop. Configure the factory's output paths
and `TB_LOG_PATH` to point to non-synced local storage. Keep raw inputs and per-image
outputs off OneDrive, other cloud storage and USB.

Close other heavy programs, plug the laptop in, and set Windows to *Best performance*.
Replace `module:factory` with the reviewed factory and run from the configured project environment.

```powershell
$e6Dir = Join-Path $env:LOCALAPPDATA 'TB-Triage\E6'
New-Item -ItemType Directory -Force -Path $e6Dir | Out-Null
$env:TB_LOG_PATH = Join-Path $e6Dir 'predictions.jsonl'
python -m p3_ops.latency --mode gpu --orchestrator-factory module:factory --out-dir $e6Dir
```

Share only `e6_gpu.csv` and `e6_gpu.md`, which contain aggregate timings and provenance.
Keep `e6_gpu_per_image.csv` and any prediction logs on the laptop.

### CPU

On 4 December 2026, Tharun (P1, data owner) authorised CPU-only E6 on
Atul's Windows 11 laptop with an AMD Ryzen 7 8845HS (8 cores, 16 threads)
and 15.3 GB RAM before applying the 8 GB test limit. Use the development
split of the verified C01 v1 release from Atul's existing TBX11K copy.
Run 3 warm-ups and 100 measured cases after the release and reviewed R4
pipeline are available. Start a separate process so CUDA is off from the start.

Write outputs to `D:\tb-triage-e6\E6-CPU`, outside OneDrive. Inputs,
per-image outputs and logs stay on the laptop. Share only aggregate timing,
peak process memory, C01 version and pipeline commit. These terms apply
until R-7 is agreed. Kaggle upload requires its own decision.

```powershell
$e6Dir = 'D:\tb-triage-e6\E6-CPU'
New-Item -ItemType Directory -Force -Path $e6Dir | Out-Null
$env:TB_LOG_PATH = Join-Path $e6Dir 'predictions.jsonl'
python -m p3_ops.latency --mode cpu --orchestrator-factory module:factory --out-dir $e6Dir
```

Use local non-synced storage and share only `e6_cpu.csv` and `e6_cpu.md`.

### Limiting the CPU run to 8 GB of RAM (pick one)

1. **Windows, whole machine (simplest, most faithful):** `Win+R` → `msconfig` → *Boot* → *Advanced options* →
   tick *Maximum memory* → `8192` → OK → restart. Run the CPU command above. Afterwards untick the box and
   restart again. Check *Task Manager → Performance → Memory* shows about 8 GB.
2. **WSL2 (Ubuntu):** in `%UserProfile%\.wslconfig` put
   ```
   [wsl2]
   memory=8GB
   processors=4
   ```
   then `wsl --shutdown`, open Ubuntu, install the repo there and run the CPU command above.
3. **Docker:** `docker run --memory=8g --memory-swap=8g --gpus none ...` with the repo mounted.

Whatever you choose, the CPU report states the peak process memory and flags it if it is above 8 GB. The
machine row records CPU model, total RAM visible to the OS and GPU. With option 1 the RAM shown will be about
8 GB.

## Results (fill in from `e6_gpu.md` / `e6_cpu.md`)

| Mode | Machine | Median total (s) | p95 total (s) | Median wall-clock (s) | Target | Verdict |
|---|---|---|---|---|---|---|
| GPU | | | | | < 2 s | |
| CPU | | | | | < 10 s | |

Per-stage tables: paste `e6_gpu.md` and `e6_cpu.md` here.
