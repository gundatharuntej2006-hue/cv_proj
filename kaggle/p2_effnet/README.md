# P2-12: train the EfficientNet-B3 baseline (D12) on Kaggle

One notebook, `p2_12_effnet_train.ipynb`, trains EfficientNet-B3 on one free Kaggle T4 GPU and writes:

| File (in `p2_effnet_out/`) | What it is |
|---|---|
| `effb3_full_clahe0_bin_best.pt` | best checkpoint (highest development AUC), about 45 MB |
| `scores_tbx11k_development_v1_effb3.parquet` | development C08 scores, model_id `effb3_full_clahe0_bin`, validated before writing. **Contains image IDs: keep it private.** |
| `d12_effnet_baseline_draft.json` | D12 draft: checkpoint SHA-256, dev AUC, best epoch, C01 SHA-256, settings, timing |
| `effnet_b3_train_log.csv` | per epoch: train loss, dev AUC, seconds (no IDs) |

The settings are fixed by the decisions and are not changed in the notebook: full image (D09), CLAHE off (D08),
weighted sampler (D10), 40 epochs, patience 8, batch 32, 512 px, seed 17. Only `train` is trained on and only
`development` is scored. The script refuses a C01 file with any other split or with a row that is not
`split_version` v1.

## 1. Data dataset (once per account)

If this Kaggle account already has the private dataset **`p3-c01v1-extract`** (uploaded for the P3 detector runs),
reuse it and skip to step 2.

Otherwise: kaggle.com, **Create**, **New Dataset**, upload `D:\TB_Triage_Kaggle_Training\p3_c01v1_extract.zip`
(1.9 GB, takes a while), name it `p3-c01v1-extract`, keep it **Private**, **Create**. Kaggle unpacks the zip; that is
expected. The notebook reads only `data/splits/` and `data/processed/v1/` (not `v1-clahe`).

## 2. Code dataset (again after every code change)

On the laptop, in the repository checkout on this branch (the files must be committed):

```
cd D:\tb-effnet
git archive -o D:\p2_effnet_code.zip HEAD scripts/p2_12_train_effnet_kaggle.py src/p2_cls/__init__.py src/p2_cls/contracts.py src/p2_cls/heads.py src/tbcore
```

Upload `D:\p2_effnet_code.zip` as a new private dataset named **`p2-effnet-code`** (a few hundred KB). After a
later code change, rebuild the zip and use **New Version** on the same dataset.

## 3. Make the notebook

1. kaggle.com, **Create**, **New Notebook**. In the notebook: **File**, **Import Notebook**, choose
   `kaggle/p2_effnet/p2_12_effnet_train.ipynb` from this repository.
2. Right-hand panel, **Session options**:
   - **Accelerator**: **GPU T4 x1** (not P100, not 2 x T4).
   - **Internet**: **On**. timm downloads the EfficientNet-B3 ImageNet weights (47 MB) from Hugging Face the
     first time. Internet needs a phone-verified Kaggle account.
3. **Add Input** (right panel), **Your Datasets**: add `p3-c01v1-extract` and `p2-effnet-code`.

### If Internet cannot be turned on

- Weights: upload this file from the laptop as a private dataset (for example `effb3-imagenet-weights`):
  `D:\hf-cache\hub\models--timm--efficientnet_b3.ra2_in1k\snapshots\<folder>\model.safetensors`
  (if it is not there, run `py -c "import timm; timm.create_model('efficientnet_b3', pretrained=True)"` once).
  Add it as an input and set `WEIGHTS = '/kaggle/input/effb3-imagenet-weights/model.safetensors'` in the
  settings cell (check the exact path in the input panel). The smoke cell still downloads, so skip it.
- timm: the notebook uses Kaggle's preinstalled torch and timm. The environment cell prints the timm version;
  if it says timm is missing and Internet is on, run `!pip install -q timm` in a new cell. With Internet off, on
  the laptop run `py -m pip download timm --no-deps -d D:\timm_wheel`, upload that folder as a dataset and run
  `!pip install --no-deps /kaggle/input/<that dataset>/timm-*.whl`.

## 4. Run

1. Run the first cells one by one (**Shift+Enter**) up to and including the smoke cell. Check that:
   - the data root is found and it says `v1 PNGs: 6582`,
   - the GPU line says `Tesla T4`,
   - the smoke cell ends with `SMOKE PASS`.
2. For the real run use **Save Version**, **Save & Run All (Commit)**, **Save**. It runs in the background, so the
   browser can be closed. Follow it under **View Active Events** (bottom left) or the notebook's **Versions**.
3. The run prints one line per epoch (loss, dev AUC, seconds) and ends with
   `best epoch N, development AUC 0.xxxx; checkpoint sha256 ...`.

**Expected time**: about 1-2 minutes per epoch; early stopping usually ends the run before epoch 40, so about
45-90 minutes in total including setup. This estimate has not been measured on a T4 yet; the log records the
real seconds per epoch, so correct this line after the first run. Kaggle's 12-hour session limit is far away.

## 5. Download the outputs

Open the finished version, **Output** tab, download **`p2_effnet_outputs.zip`** (all four files above). Check the
download on the laptop:

```
py -c "import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest())" effb3_full_clahe0_bin_best.pt
```

The printed value must equal `value.checkpoint_sha256` in `d12_effnet_baseline_draft.json`. Hand the zip to P2 for
review. The draft is not a decision: `decisions/p2_effnet_baseline.json` is updated only after review.

## If the session stops

The script saves `ckpt/ckpt_last.pt` after every epoch and continues from it when it finds it. If a run is
killed, download `ckpt/ckpt_last.pt` from that version's Output tab (if Kaggle kept it), upload it as a private
dataset, add it as an input, set `RESUME_FROM` in the settings cell to its path and run again. The script refuses a
checkpoint written with other settings or another C01 file.

## Rules

- Keep every dataset and the notebook **Private**. Do not print or share image IDs or images.
- The extract holds only train and development data; never attach calibration, test or challenge data.
