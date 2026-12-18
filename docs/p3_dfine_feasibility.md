# P3-01 · D-FINE setup, licences and T4 feasibility

Status: **synthetic T4 rerun passed at common batch 16**.
The training configs use 75 epochs at batch 16 for both input sizes. D20
(`decisions/p3_licences.json`) is `locked=false`.

## 3 December 2026 first synthetic T4 run

The attached JSON and CSV agree on the timings and memory results. On the
Tesla T4 (15.64 GB, PyTorch 2.11.0+cu130, D-FINE commit `956d170`, AMP,
pretrained, 320 synthetic images), the common batch 20 gave these results:

| Input | Largest tested probe within 14 GB | Timed peak at batch 20 | Estimated train / eval per epoch |
| --- | --- | --- | --- |
| 512 | Batch 24, 11.532 GB | 10.421 GB | 277.9 s / 8.5 s |
| 640 | Batch 20, 13.170 GB | **14.185 GB** | 349.9 s / 12.0 s |

The 640 result exceeded the reserved-memory limit of 14 GB. Both sizes
passed the batch-16 probe (7.774 GB and 10.616 GB). Atul then timed both
sizes at batch 16 using the same verified bundle. Section 5 records that
rerun and the schedule derived from it.

The source bundle used a fallback seed helper with seed 0 because tbcore
was absent. The dirty Git SHA identifies the base checkout. The verified
bundle manifest SHA-256
`29c51506635e20a62fea2f2129230b86d60e52b71b3c6b8fd95724e22809fe9d`
identifies the actual snapshot for the rerun.

- [Raw JSON](../artifacts/p3/feasibility/dfine_t4_20261203_123956.json) SHA-256 `3250ff229318a6adf71385176aaf608520a2f632e71698477cf559e17bae2b76`
- [Raw CSV](../artifacts/p3/feasibility/dfine_t4_20261203_123956.csv) SHA-256 `3673e49bb3e6519d4c2bb91059367a2b4cca899d2cc87a0463af939c38ea4e3f`

## 1. D-FINE pin

| Item | Value |
|---|---|
| Repository | https://github.com/Peterande/D-FINE (official) |
| Path | `third_party/D-FINE` (git submodule) |
| Pinned commit | `956d1709314c2c6a4df6f34de232054578a7449f` (2026-08-19, "Update README with license note for Objects365") |
| Why this commit | Upstream has no release tags, so we pin the tip of `master` on 2026-10-07. It includes `03f5cb3` (2026-07-09), which replaces the unsafe `yaml.Loader` with `yaml.SafeLoader` (CWE-502); the only later change is a README licence note. Since 2025-07-09 (`d669475`) only three files changed: `src/core/yaml_utils.py` (the SafeLoader fix), a TensorRT C++ example and the README. Model and training code are untouched. |
| Check | `make p3-setup` fails if the submodule HEAD differs from the pin in `mk/p3.mk` |

## 2. Licences (read from the actual LICENSE files, 2026-10-07)

| Component | Version inspected | Licence (file) | SHA-256 of LICENSE | Verdict |
|---|---|---|---|---|
| D-FINE | commit `956d170` | Apache-2.0 (`LICENSE`, Apache License Version 2.0) | `c71d239d…e87dcf35d0ab4` (Git blob, LF) | accepted |
| pytorch-grad-cam | PyPI `grad-cam==1.5.7` (sdist), cross-checked with GitHub `7043934` | MIT, © 2021 Jacob Gildenblat | `daaa1016…e668abc7403` (sdist, CRLF) | accepted |
| RT-DETRv2 (extension) | `lyuwenyu/RT-DETR` commit `29320b6`, `rtdetrv2_pytorch/` | Apache-2.0 (root `LICENSE`; no separate licence in subdir) | `1eb85fc9…a2a761ae9c8c6` | accepted |

Full hashes are in D20. Notes:
- **Configured P3-06 weights.** The official GitHub release asset [`dfine_s_coco.pth`](https://github.com/Peterande/storage/releases/download/dfinev1.0/dfine_s_coco.pth) is 41,841,422 bytes. SHA-256 of the downloaded release bytes is `48a6c8cc43eb57186843f752e2e8461ddd3326e0d3c575e71e6e960844683e89`. The [upstream maintainer statement](https://github.com/Peterande/D-FINE/issues/357) identifies COCO-only checkpoints as Apache-2.0. Objects365 checkpoints are outside this initialization.
- **TBX11K dataset.** The [publisher terms](https://mmcheng.net/tb/#terms-of-use) state CC BY 4.0. The [P1 evidence](p1_licence_evidence_2026-12-03.md) separately records CC BY-NC-SA 2.0 in the core annotation metadata. P4's conditional on-device approval covers the verified core train/development handoff on Atul's laptop with P1 attribution and licence notices. Follow TA-17 and R-7 for any other use. The D20 evidence has P4 review. See the [current decision index](../decisions/README.md).
- D-FINE's `requirements.txt` omits `matplotlib` (imported in `src/solver/validator.py`), and torchvision's `CocoDetection` needs `pycocotools`. Both are in `requirements/p3.txt`.

## 3. Feasibility method

Script: `notebooks/p3/p3_01_dfine_feasibility.py` (Kaggle wrapper: `notebooks/p3/p3_01_dfine_feasibility.ipynb`, or `make p3-feasibility`).

- **Data:** synthetic COCO, 320 images of 512 × 512, single category `{id: 1, name: "tb_lesion"}`, about 60% with 1–4 boxes and the rest negatives (`src/p3_det/synthetic_coco.py`). No real or sealed data.
- **Model:** official `dfine_hgnetv2_{s,m}_custom.yml` with the dataset, input size, batch and AMP overridden. `num_classes = 2` because C06 uses `category_id = 1` and D-FINE uses the id as the label index. P3-04 decides whether to remap to 0; the effect on memory is negligible.
- **Peak memory / batch:** for each batch in {2, 4, 6, 8, 12, 16, 20, 24, 32, 48}, run 3 AMP training steps (forward, loss, backward, optimiser, EMA) at the **largest multi-scale size** D-FINE trains at (`int(1.25·base/32)·32`: 512 → 640 px, 640 → 800 px). Record `torch.cuda.max_memory_reserved` and `max_memory_allocated`. Stop at the first OOM.
- **Seconds per epoch:** at ONE common batch for both sizes (the smaller of the two chosen batches, because D16 needs identical schedules), run 2 real D-FINE epochs (`train_one_epoch`: augmentation, multi-scale, EMA). The second epoch is timed, and its peak memory is recorded as a cross-check. s/epoch for the real training set = s/image × n_train. One evaluation pass (EMA weights + postprocessor, as P3-06 runs on development every epoch) is timed too and extrapolated to n_dev.
- **Schedule intake:** keep the raw results JSON and CSV from the run's output directory. The notebook verifies the extracted code bundle and records the snapshot hash in the JSON. Pass the raw single-model JSON or the compact JSON printed by the last notebook cell to `python -m p3_det.fill_training_config --json <file> --hours-per-session <h>`. This checks the rule, picks the common `batch_size`, proposes the same `epochs` for both sizes, and shows the diff. With `--write`, it fills the configs and section 5.
- **Seed:** 0, via `tbcore.seed.set_all` (fallback seeding while tbcore is missing; the JSON records which was used).
- **Units:** GB = 10⁹ bytes. A T4 reports about 15.6 GB of total memory.

## 4. Acceptance rule (pre-registered)

> For each input size, the **chosen batch** is the largest batch size whose peak **reserved** GPU memory is **≤ 14 GB** at the largest multi-scale training size, with AMP on a single Kaggle T4. The real-epoch peak at that batch must also be ≤ 14 GB. If it is not, step down to the next smaller batch.

This only fixes the batch size per input size for P3-06. The 512-vs-640 choice itself is D16, made on development AP@0.50.

### Local RTX 4050 memory probe

Run these commands from the P3 repository root in a Windows PowerShell environment
with CUDA-enabled PyTorch and the P3 requirements installed. Use a fresh pair of
scratch directories for each run.

```powershell
$env:PYTHONPATH = 'src'
python -m p3_det.setup --fetch
python -m p3_ops.preflight --stage setup
python -c "import torch; assert torch.cuda.is_available(), 'CUDA is unavailable'; print(torch.cuda.get_device_name(0))"
python notebooks/p3/p3_01_dfine_feasibility.py --device cuda --models s --sizes 512 640 --batches 1 2 4 --n-mock 32 --workers 0 --no-pretrained --probe-only --peak-limit-gb 5.5 --work-dir .tmp/rtx4050-probe-work --out .tmp/rtx4050-probe-results
```

Return the generated JSON and CSV. This preliminary probe records synthetic
training-step memory and OOMs against a 5.5 GB local budget. The 14 GB T4 rule
and timed-epoch evidence still govern the final schedule.

Atul's two 2 December 2026 runs reported an RTX 4050 Laptop GPU with 6.44 GB
total memory, PyTorch 2.6.0+cu124, AMP on, and the pinned D-FINE revision.
All four SHA-256 checksums were verified and each CSV agrees with its JSON.

| Model input | Largest training scale | Batch 1 | Batch 2 | Batch 4 | Batch 6 | Batch 8 | Batch 12 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 512 | 640 | 0.528 GB | 1.109 GB | 2.129 GB | 2.961 GB | 3.945 GB | 5.906 GB |
| 640 | 800 | 0.751 GB | 1.409 GB | 2.829 GB | 4.058 GB | 5.358 GB | 8.072 GB |

The values are peak reserved memory. Batch 8 was the largest tested batch
within the 5.5 GB budget at both sizes. The `largest_workable_batch` field
records the largest batch that finished without an OOM. At 640, batch 12
reported 8.072 GB against 6.44 GB of GPU memory. Atul attributed that to
shared-memory fallback on Windows. The reports contain no shared-memory
telemetry or epoch timing. The official T4 schedule still uses the 14 GB
budget and timed-epoch measurements.

- `dfine_local_probe_20261202_222551.json` SHA-256
  `5e4d02d75d62f7d395ef018c432382294810a639478de2af724cbc9a7bfcb83e`
- `dfine_local_probe_20261202_222551.csv` SHA-256
  `fc1edb772b4a244735683d261b988b942e3610a308edcc5f6807315b1881b363`
- `dfine_local_probe_20261202_225208.json` SHA-256
  `840a744611652894cbf40162280928b4f6a63704048fc5b7cc632cd78b4444a3`
- `dfine_local_probe_20261202_225208.csv` SHA-256
  `d1be8fad9f6e182fbd2cee6600fabd6e19030ee7f7635f7872cd0d3ba851fd6a`

## 5. Results (Kaggle T4 batch-16 rerun)

Run info: date `2026-12-03`, platform `kaggle`, GPU `Tesla T4` (`15.64` GB), torch `2.11.0+cu130` / CUDA `13.0`, D-FINE commit `956d170`, seed `0`, seed util `fallback (tbcore.seed not available)`, AMP `on`, n_mock `320`, n_train (extrapolation) `5940`, n_dev `660`, artifact `artifacts/p3/feasibility/t4_paste_2026-12-03.json`.

- [Raw JSON](../artifacts/p3/feasibility/dfine_t4_20261203_174146.json) SHA-256 `ac82871c4770aed65bbd3d5f048692700f47407fd769e49ab0792118e43314eb`
- [Raw CSV](../artifacts/p3/feasibility/dfine_t4_20261203_174146.csv) SHA-256 `ee70bd86a4de2aea1e3ea1cdae58e08db4920ee01245c1c0a55120d465e08019`

### 5.1 Peak reserved memory per batch at the largest multi-scale size (GB; OOM = out of memory)

| Model | Input | Train-scale max | bs 2 | 4 | 6 | 8 | 12 | 16 | 20 | 24 | 32 | 48 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| D-FINE-S | 512 | 640 |  |  |  |  |  | 7.68 |  |  |  |  |
| D-FINE-S | 640 | 800 |  |  |  |  |  | 10.538 |  |  |  |  |
| D-FINE-M | 512 | 640 | | | | | | | | | | |
| D-FINE-M | 640 | 800 | | | | | | | | | | |

### 5.2 Summary

| Model | Input | Largest workable batch tested in rerun | Chosen batch (≤ 14 GB) | Peak reserved @ chosen (GB) | Timed synthetic epoch peak (GB) | ≤ 14 GB? | s/epoch (320 mock) | s/image | s/epoch extrapolated (n_train) |
|---|---|---|---|---|---|---|---|---|---|
| D-FINE-S | 512 | 16 | 16 | 7.68 | 8.598 (bs 16) | yes | 15.39 | 0.0481 | 285.7 (+ 8.4 eval) |
| D-FINE-S | 640 | 16 | 16 | 10.538 | 11.752 (bs 16) | yes | 19.36 | 0.0605 | 359.4 (+ 12.2 eval) |
| D-FINE-M | 512 | | | | | | | | |
| D-FINE-M | 640 | | | | | | | | |

### 5.3 Outcome

- Largest batch within 14 GB: 512 -> `16`, 640 -> `16` (model `s`). Acceptance rule (section 4) met for both sizes: `yes`.
- Rows for models that were not run stay empty.

### 5.4 Candidate training schedule for P3-06

Ritika used 8 hours per size as a planning assumption. On 4 December 2026,
Atul confirmed he will launch both sizes on his Kaggle account. He reports
30 GPU hours per week, resetting Saturday at 05:30 IST. Check the remaining
quota when scheduling. Set dates after C01 v1 and the D21/D24 approvals are
available. Real runs also need the team-approved R-7 amendment and P1's
exact, hash-verified file list for the private train/development upload.

The original estimate used one session per size with 15 minutes for setup.

- `batch_size: 16` and `epochs: 75` in both `src/p3_det/configs/dfine_512.yaml` and `dfine_640.yaml` (identical schedule, D16). D17 then picks the checkpoint by development AP50.
- largest batch that fits: 512 -> 16, 640 -> 16; common batch_size = min = 16
- peak at batch 16, size 512: 7.68 GB (<= 14.0 GB)
- peak at batch 16, size 640: 10.538 GB (<= 14.0 GB)

Arithmetic:

```
size 512: 285.7 s training (5940 images) + 8.4 s development eval (660 images) = 294.1 s/epoch
size 640: 359.4 s training (5940 images) + 12.2 s development eval (660 images) = 371.6 s/epoch
slower size = 640 (371.6 s/epoch); both sizes use the same epochs
usable seconds per session = 8.0 h x 3600 - 15.0 min x 60 = 27900 s
budget per size = 27900 s x 1 session(s) = 27900 s
epochs = floor(27900 / 371.6) = 75
GPU time for both runs = 75 x (294.1 + 371.6) s = 13.9 h, plus setup; compare with your weekly Kaggle quota (runbook section 8)
```

The original estimate leaves 30 seconds after setup for 640. Atul agreed
to the checkpoint plan on 4 December. It keeps the same 75-epoch schedule
for both sizes and stops
each first session after 60 completed epochs. At the measured 640 rate, that
is about 6 h 27 min including setup, leaving about 1 h 33 min against the
8-hour planning assumption. Resume to epoch 75 in a fresh session using the
same config and checkpoints. Budget about 14.9 GPU hours across both sizes
including four 15-minute setups, plus any extra checkpoint or restart time.
Use observed real timings to choose an earlier stop if needed.

### D24 candidate quota estimate

Each D24 arm is a D-FINE-S 512 run. At the synthetic estimate of
`294.1 s/epoch`, 75 epochs take about 6.13 GPU hours. Allow 15 minutes
of setup per session and reserve more time for checkpoint transfer,
restart or slower epochs on the real release.

| Approved D24 arms, including baseline | D24 GPU hours, one setup per arm | Combined with both final sizes |
|---|---:|---:|
| 1 | 6.38 | 21.3 |
| 2 | 12.75 | 27.7 |
| 3 | 19.13 | 34.0 |
| 4 | 25.51 | 40.4 |

These figures budget the final pair separately. With four arms, schedule
the study and final pair across at least two quota weeks. Three arms also
exceed Atul's approximately 28-hour planning ceiling for a single week.
Two arms leave about 20 minutes against that ceiling before additional
overheads. If the 60 + 15 split is also used for the candidates, add
15 minutes per arm for the extra setup.

Atul agreed to use two quota weeks for three or four arms and to check
the first real run before committing two arms and both finals to one
week. He will return the Kaggle evidence directory unchanged.

## 6. CPU smoke run (plumbing only, not a feasibility result)

`make p3-feasibility-smoke` (D-FINE-N, batch 2, CPU, no AMP, no pretrained weights) completed for 512 and 640 on 2026-10-07 (Windows, Python 3.14, torch 2.14.1+cpu). Memory figures are not available on CPU.
