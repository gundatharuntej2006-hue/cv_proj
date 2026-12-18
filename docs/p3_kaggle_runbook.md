# P3-02 · Kaggle / Colab runbook: GPU training that survives a killed session

**Who this is for:** anyone on the team training on a free cloud GPU (P2-12 EfficientNet-B3, P2-17 RAD-DINO fine-tune, P3-06 D-FINE).
**Goal:** if the session dies, you lose **at most one epoch**. The next session picks up where the last one stopped.

The helper is `src/p3_ops/cloud` (owner P3). You don't need to understand it to follow this runbook.

> Kaggle's interface and quotas change from time to time. If a menu name below doesn't match what you see, look for the closest equivalent. When the numbers in section 8 disagree with what Kaggle shows you, trust Kaggle.

---

## 0. One-time setup (about 20 minutes)

### 0.1 Kaggle account
1. Sign up at https://www.kaggle.com.
2. **Verify your phone number** (profile picture → *Settings* → *Phone verification*). Without it, Kaggle won't give you a GPU or internet access in notebooks.

### 0.2 Google Drive access for Kaggle (rclone)
Kaggle can't "mount" Google Drive the way Colab can. We copy checkpoints to Drive with **rclone**, a command-line file copier, after every epoch. You set it up once on your laptop:

1. Install rclone: https://rclone.org/downloads/ (on Windows, unzip it and keep `rclone.exe` somewhere handy).
2. In a terminal, run `rclone config` and answer:
   - `n` (new remote) → name: **`gdrive`**
   - storage: **`drive`** (Google Drive)
   - client_id / client_secret: press Enter (leave empty)
   - scope: **`drive.file`** (rclone can only see files it created itself, which is the safest choice)
   - leave the rest at the defaults, then say **yes** to "auto config". A browser opens; log in with your Google account and allow access.
   - `q` to quit.
3. Test it: `rclone mkdir gdrive:tb_checkpoints`, then `rclone lsd gdrive:` should list `tb_checkpoints`.
4. Run `rclone config show gdrive` and copy **all** of the output, starting at the `[gdrive]` line.

⚠️ That text contains a login token for your Drive. Treat it like a password: never paste it into a notebook cell, a commit or a chat. If it ever leaks, revoke it at https://myaccount.google.com/permissions ("rclone").

### 0.3 Kaggle secrets
In any Kaggle notebook: top menu **Add-ons → Secrets → Add a new secret**.

| Label | Value |
|---|---|
| `RCLONE_CONF` | the whole `rclone config show gdrive` output from step 0.2.4 |
| `GITHUB_TOKEN` | only if the team repo is private: a GitHub *fine-grained* token with **read-only "Contents"** access to that one repo (GitHub → Settings → Developer settings → Personal access tokens) |

Secrets are attached per notebook. In each new notebook, open *Add-ons → Secrets* and tick the ones it needs.

---

## 1. Create a Kaggle notebook
1. https://www.kaggle.com/code → **+ New Notebook**.
2. Rename it (click the title), e.g. `p3-06-dfine-s-512`.
3. Right-hand panel (**Session options**; if you don't see it, click the `>|` icon):
   - **Accelerator → GPU T4 x2** (or *GPU T4*). Our code uses one GPU.
   - **Internet → On**.
   - **Persistence → Files only** if offered. This keeps `/kaggle/working` between interactive restarts, which is a useful extra safety net.
4. Data: **+ Add Input** → search for the dataset you need (e.g. TBX11K, or the team's private processed dataset). Inputs appear read-only under `/kaggle/input/<name>/`.
   - Datasets you upload yourself must be **Private**. Never upload anything with patient identifiers. Never upload sealed splits (`internal_test`, `challenge_test`); training uses train and development only.

## 2. Add the repo (first cell)
```python
import os, subprocess
from kaggle_secrets import UserSecretsClient

REPO = "github.com/<org>/cv_proj.git"      # TODO: team repo
BRANCH = "main"                            # or your p3/... branch
try:
    token = UserSecretsClient().get_secret("GITHUB_TOKEN")
    url = f"https://x-access-token:{token}@{REPO}"
except Exception:
    url = f"https://{REPO}"                # public repo
subprocess.run(["git", "clone", "-q", "--recurse-submodules", "-b", BRANCH, url, "/kaggle/working/cv_proj"], check=True)
os.chdir("/kaggle/working/cv_proj")
print(subprocess.run(["git", "log", "-1", "--oneline"], capture_output=True, text=True).stdout)
```
(The token is never printed. Don't add `print(url)`.)

## 3. Install requirements (second cell)
Kaggle already has CUDA PyTorch. Do **not** reinstall torch; install only the extras:
```python
!pip install -q -r requirements/p3.txt      # P2 uses requirements/p2.txt
import sys; sys.path.insert(0, "src")
import torch; print(torch.__version__, torch.cuda.get_device_name(0))
```
If you see `CUDA not available`, the accelerator is off: go back to step 1.3.

## 4. Connect Drive

### 4a. Kaggle (rclone)
```python
!wget -q https://downloads.rclone.org/rclone-current-linux-amd64.zip -O /tmp/rclone.zip \
  && unzip -q -o /tmp/rclone.zip -d /tmp && cp /tmp/rclone-*-linux-amd64/rclone /usr/local/bin/
from p3_ops.cloud import setup_rclone_from_kaggle_secret
print("rclone configured:", setup_rclone_from_kaggle_secret())   # reads the RCLONE_CONF secret
!rclone lsd gdrive:tb_checkpoints
```
`CheckpointStore` finds the secret by itself and mirrors every checkpoint to `gdrive:tb_checkpoints/<run>`. To use a different folder, set `os.environ["TB_RCLONE_REMOTE"] = "gdrive:some/other/folder"` before creating the store.

### 4b. Colab (alternative)
Runtime → *Change runtime type* → **T4 GPU**. Then:
```python
from p3_ops.cloud import CheckpointStore
store = CheckpointStore.for_run("p3_dfine_s_512")   # mounts Drive (a consent popup appears) and saves to MyDrive/tb_checkpoints/
```
On Colab, checkpoints are written straight to Drive, so no rclone is needed.

## 5. Run a job
Every training script uses the helper in the same way:
```python
from p3_ops.cloud import CheckpointStore, resume_if_exists, save_checkpoint

store = CheckpointStore.for_run("p3_dfine_s_512")   # Kaggle: /kaggle/working/checkpoints/<run> + Drive mirror
store.pull()                                         # fetch checkpoints from Drive (needed after a dead session)
state = resume_if_exists(store.dir, model, optimizer, scheduler, extra={"scaler": scaler})
for epoch in range(state.start_epoch, EPOCHS):
    train_one_epoch(...)
    metrics = evaluate_on_development(...)
    save_checkpoint(model, optimizer, scheduler, epoch, metrics, SEED, store.dir,
                    is_best=..., extra={"scaler": scaler})
    store.push()                                     # copy to Drive; failures only print a warning
```
- Use the **same run name** every time you restart the same experiment. A new run name starts from scratch.
- The run's seed is saved in every checkpoint. Resuming with a different seed is refused.
- Only the **last 2 epochs + the best** are kept, locally and on Drive.

**Try it with the toy demo first (about 1 minute):**
```python
!PYTHONPATH=src python -m p3_ops.cloud.demo --run demo_check --epochs 4
```

### Long jobs: "Save & Run All"
An interactive session stops when you close the tab or go idle. For runs longer than about an hour, click **Save Version → Save & Run All (Commit)**. Kaggle then runs the whole notebook in the background (up to the session limit, see section 8), and you can close the browser. Follow progress under *Your Work → the notebook → Versions → Logs*.

## 6. When the session dies
Symptoms: "Session stopped", "Kernel died", a quota or time limit, or a frozen tab.

1. **Don't panic, and don't change the run name.**
2. Check Drive: `rclone ls gdrive:tb_checkpoints/<run>` (laptop or a new notebook) should list `ckpt_epochNNNN.pt` files.
3. Start a new session (*Run → Restart & clear*, or open the notebook again → *Edit*). Re-run sections 2–4.
4. Re-run the training cell **unchanged**. The first line printed should say `resumed from ckpt_epochNNNN.pt`, and training continues at epoch NNNN+1.
5. If nothing was mirrored (rclone was not set up), check `/kaggle/working/checkpoints/<run>` (still there if *Persistence* was on), or the **output** of a saved version. To use a saved version's output: *+ Add Input → Your Work → notebook output*, then
   `os.environ["TB_CKPT_SEED_DIR"] = "/kaggle/input/<that-output>/checkpoints/<run>"` before `store.pull()`.
6. A half-written checkpoint is skipped automatically: you'll see the warning `skipping unreadable checkpoint`, and the previous epoch is used instead.

## 7. P3-06 D-FINE training on three Kaggle accounts (Parts A, B, C)

For the D-FINE notebook (`notebooks/p3/p3_06_train_dfine.ipynb`), use this
no-Drive workflow once the R-7 amendment that covers three accounts is
recorded. The Drive instructions in sections 0.2–6 apply only to the separate
synthetic recovery exercise or a separately approved setup.

### 7.1 Accounts and roles
- Three Kaggle accounts, **one person per account**, each running only its own
  part. Kaggle's terms allow one account per person; nobody operates another
  person's account.
- **Every session of a run stays on the same account.** A private output cannot
  be attached on another account, and the trainer refuses a resume whose part
  label differs from the run's earlier sessions.
- The part label (A, B or C) is recorded in every session. No person names go
  into the notebook, plan or run outputs.

### 7.2 Gates before Stage 1, in order
1. D21 locked with `guide_ack`, **inside the code snapshot** (the trainer refuses
   study arms without it).
2. The team's recorded list of eligible arms, written into
   `src/p3_det/configs/kaggle_plan.json` as `stage1_variant` (`all_arms`,
   `no_crop_arms` or `baseline_only`). The notebook refuses while it is null.
3. The R-7 amendment for three accounts, including how the C01 extract is shared.
4. P1's v1 inputs: the C01 v1 train/development extract with its release index;
   the CLAHE store (clip 2.0, 8 × 8 grid, `path_img512_clahe` **and a per-image
   `sha256_img512_clahe`**) for any CLAHE-on arm; for crop arms also C05, cropped
   C06, TA-17, TA-18/D03 and an agreed margin.
5. Confirmation that every arm runs on C01 v1 (the trainer refuses any other
   split version or split).
6. The baseline replicate declared before training (it is in the plan, which
   travels in the code bundle and is hashed into every run). It is descriptive
   run-to-run noise evidence only; `compare_preprocessing --baseline-replicate`
   reports it beside the rule and never changes the choice. Using it in the rule
   needs P4 and team approval before any arm result is seen.
7. **Open team decision: the learning-rate schedule.** D-FINE's MultiStepLR
   milestone (500) is stepped once per epoch, as upstream D-FINE does, so over
   75 epochs the LR never decays; and lr 4e-4 was not rescaled from batch 64 to
   16. The code follows the recorded config unchanged. Changing either changes
   `schedule_hash` for all six runs and needs team approval before Stage 1.

### 7.3 Assignment (from the bundled plan)
| Stage | Part A | Part B | Part C |
|---|---|---|---|
| 1, all four arms | baseline (full, CLAHE off), then lung 0.10 CLAHE on | full, CLAHE on | lung 0.10 CLAHE off, then baseline replicate |
| 1, no crop arms | baseline | full, CLAHE on | baseline replicate |
| 1, baseline only | baseline | — | baseline replicate (optional) |
| 2, finals | spare / rerun | 640 final | 512 final |

Between the stages, locally: build the resampling CSV from the baseline, run
`compare_preprocessing` (it refuses runs whose GPU, torch/CUDA, cuDNN, D-FINE
commit, pinned package versions, lock list, seeding or code bundle differ, unless a
recorded `--environment-override` reason is given. Pinned packages are read from each
session's recorded `pip freeze` lines: the packages of the lock file that session ran
with (recorded as `lock_packages`; both runs' lists must be identical) plus
torch/torchvision/numpy. Other `pip freeze` differences are listed in the report
without refusing. A session whose `pip freeze` failed, or that recorded no lock list,
is never comparable. The COCO init-weights and deps-manifest SHA-256 are compared
too) and `profile_preprocessing`; the team
locks D24; D16/D17 are re-registered (see `docs/p3_d16_d17_proposed_revision.md`);
rebuild the code bundle so it carries the locked D24. A Stage 2 spare rerun on
Part A uses `RERUN_OF = ('B', 1)` (or `('C', 1)`) and starts from scratch, in its
own run folder (`..._rerun-of-B1`), recorded as `rerun_of` in the run metadata.

### 7.4 What each account uploads (all private, byte-identical)
- **The code bundle** `p3_code_bundle.zip` (`python -m p3_ops.kaggle_bundle`). It
  contains `src/tbcore`, so seeding is the same as in a full checkout, and the
  pinned `requirements/p3-kaggle-lock.txt`. The notebook uses only this bundle (no
  git clone) and checks `CODE_BUNDLE_MANIFEST_SHA256`. Kaggle unpacks an uploaded
  `.zip`, but the notebook needs `p3_code_bundle.zip` to stay a zip, so the dataset
  is uploaded as that zip inside an outer zip (the package builder writes it as
  `code/upload/p3_code_bundle_upload.zip`). Upload the deps folder and the extract
  the same way, as one zip of the folder, so that their sub-folders survive and the
  per-dataset file cap is not hit.
- **The deps dataset**, built locally once and uploaded unchanged by each account:
  `python -m p3_ops.kaggle_deps build --python-version <Kaggle Python, e.g. 3.11>`
  (first print `python --version` in a CPU Kaggle session). It downloads the
  pinned wheels for that Python and Linux, packs the pinned D-FINE commit as a
  git bundle and the COCO weights, and prints the manifest SHA-256 for
  `DEPS_MANIFEST_SHA256`. Torch, torchvision and CUDA come from the Kaggle image
  and are never reinstalled. Internet can stay **off** during training.
- **P1's train/development extract**, unchanged (`python -m p1_data.handoff`,
  `docs/p1_c01_v1_build.md` section 7; it prints the detector index SHA for
  `P1_RELEASE_INDEX_SHA256` and the `extract_sha256.json` SHA that all three uploads
  must share). Before uploading, and on any downloaded or attached copy, run
  `python -m p1_data.handoff verify <folder>`: it re-hashes every file against
  `extract_sha256.json` and prints only counts (match, missing, changed, not listed)
  and the `extract_sha256.json` SHA-256; it exits 1 on any difference and refuses a
  folder holding a symlink or junction. The trainer's data gate runs at the start of every session: the
  release index must match `P1_RELEASE_INDEX_SHA256`; C01 must hold only v1 train/development rows;
  C04, C05 and every C06 file must list only those IDs; the image folders must
  hold exactly the files C04 lists, each matching its C04 SHA-256; the CLAHE store
  (`c04.clahe`) must list the same images and agree with the C04 CLAHE columns; no
  file anywhere in the extract may be missing from the index (apart from its declared
  `other_files`: P1 index, NOTICE, C01 report, hash manifest); no symlink or junction
  may appear anywhere in it; and the C04 pixel digest
  must equal the 64-hex value on the index's `c04`. It prints
  counts and the C04 pixel digest only, never image IDs. All three parts must
  print the same pixel digest. Sealed splits, calibration rows, pair CSVs and
  the mapping are never uploaded.

### 7.5 Each session
1. Session options: **GPU T4** (one GPU is used even on "T4 x2"; the notebook sets
   `CUDA_VISIBLE_DEVICES=0`, training is one process). Pin the notebook to its
   original environment after the first run and use the same Kaggle image on
   all three accounts; every session records its `pip freeze` lines and lock list,
   and the pinned packages are compared later (section 7.3).
2. Attach the code bundle, the deps dataset and the extract. Set `PART`,
   `STAGE` and `RUN_NUMBER`, and the four shared values posted for the stage
   (`CODE_BUNDLE_MANIFEST_SHA256`, `DEPS_MANIFEST_SHA256`, `P1_RELEASE_INDEX_SHA256`,
   `R7_APPROVAL_REF`).
   Leave `GPU_OVERRIDE = None`: the trainer refuses anything but one Tesla T4
   unless a reason is given, and records it.
3. **Save Version → Save & Run All.** Each run is planned to fit one session
   (512 about 6.4 h, 640 about 7.9 h, from synthetic T4 timing: time the first
   real epochs). The trainer freezes checkpoints and evidence into
   `/kaggle/working/p3-checkpoints/<run>/handoff_eNNNN` after every epoch and stops
   cleanly before `SESSION_BUDGET_HOURS` (default 11 h of the 12 h limit), counted
   from the notebook's start, so setup and the data gate are inside the budget.
4. Download `/kaggle/working/p3-evidence/<run>/` unchanged and verify the printed
   SHA-256 of `handoff_sha256.json` (the package's `tools/verify_download.py <run folder>
   <printed SHA-256>` prints `OK`).

### 7.6 Resume (failure guard only)
A resumed run is flagged in its evidence (`resumed`, `sessions`, `stop_reasons`)
and in the compare and select_size reports, because a resume is not bit-identical
to an unbroken run. To resume on the **same account**: attach the stopped
session's output, set `RESUME_RUN_DIR` to its `p3-evidence/<run>` folder and
`RESUME_MANIFEST_SHA256` to the printed handoff SHA. If the session died before
publishing, use the folder and SHA of the last `checkpoint handoff` line in its log
(`p3-checkpoints/<run>/handoff_eNNNN`), if Kaggle saved that output. Each of these
folders is frozen before its SHA is printed (a copy of the checkpoints, logs and
evidence), and older `handoff_e*` folders are deleted only after the new folder's
SHA is printed. So a kill at any point, even during the next checkpoint save, the
next handoff or that deletion, leaves the folder of the last printed SHA intact
(an older folder may be partly deleted: do not use it). Keep the same
code bundle, deps dataset and extract. A planned split (for example a 640 run
that does not fit) uses `STOP_AFTER_EPOCHS = 60`, then `None`.

### 7.7 Retention
Each account owner keeps the downloaded run folders outside synced folders, shares
only the evidence R-7 lists with P3, sends development detections privately and
keeps them out of the public repository, and records the chosen checkpoint's
SHA-256 in D17. Within 14 days of the last approved run, each account owner
deletes their datasets, notebooks with all saved versions and all outputs, and
confirms the three deletions in the team chat.

## 8. GPU quota and limits (check the live numbers on Kaggle)
- **Weekly GPU quota:** Kaggle gives a fixed number of GPU hours per week, historically around **30 h/week**. Your remaining hours are shown in the notebook's session panel and on your profile (*Settings / Quotas*). The counter resets once a week; hover it to see when.
- **Session limit:** Kaggle lists **12 hours** per CPU or GPU notebook session. This is separate from the account's weekly GPU quota. [Kaggle Notebook technical specifications](https://www.kaggle.com/docs/notebooks#technical-specifications)
- **P3 training plan:** six runs at most (four 512 study arms plus the replicate in Stage 1, two finals in
  Stage 2), spread over three accounts as in section 7.3. Each run fits one 12 h session; check each
  account's weekly quota and its reset time on the quota page before scheduling.
- **Idle interactive sessions** are stopped after a period of inactivity. Use *Save & Run All* for anything long.
- Time with the accelerator switched on counts against the quota **even when idle**. Turn the GPU off (or stop the session) when you're just reading or editing.
- `/kaggle/working` holds about 20 GB of output; `/kaggle/temp` is not saved.
- The training notebook keeps the last two epoch checkpoints and the best
  checkpoint within each approved private output.
- **Colab (free):** GPU availability isn't guaranteed, sessions are shorter, and idle sessions are disconnected sooner. Use it as a backup.

## 9. Troubleshooting
| Problem | Fix |
|---|---|
| No GPU option, or Internet greyed out | Verify your phone (0.1) |
| `rclone configured: False` | Secret `RCLONE_CONF` is not attached to this notebook (*Add-ons → Secrets*, tick it) |
| `WARNING: no rclone remote; checkpoints are NOT copied to Drive` | As above, or rclone isn't installed: re-run cell 4a |
| `rclone sync failed: ... quota` | Drive is full: delete old runs in `tb_checkpoints/` |
| `checkpoint seed X != requested seed Y` | You changed the seed of an existing run. Use the original seed or a new run name |
| `CUDA out of memory` | Lower the batch size (see `docs/p3_dfine_feasibility.md` for the T4 limits) |
| `Attach exactly one P3 code bundle (found 0)` | Kaggle unpacked the inner zip: upload the wrapped `p3_code_bundle_upload.zip` (7.4). `found 2`: remove the old bundle input |
| `Set <NAME> to the approved value for this stage` | A shared value in the first cell is empty or not 64 hex characters (7.5.2) |
| `... already exists: start a fresh session` | The setup cell ran twice in one session: Restart the session, then Save & Run All |
| Clone asks for a password | Private repo without a `GITHUB_TOKEN` secret (0.3) |

---

## 10. Deliberate-kill test log (P3-02 acceptance: a killed session resumes losing ≤ 1 epoch)

**Procedure: notebook `notebooks/p3/kill_resume_test.ipynb`** (Kaggle, GPU optional, about 20 minutes)

Before you start: build the code bundle on your laptop (`python -m p3_ops.kaggle_bundle`, which writes
`artifacts/p3/kaggle/p3_code_bundle.zip`) and upload it as a **private** Kaggle dataset. Do sections 0.2-0.3 once,
so the `RCLONE_CONF` secret exists.

1. Kaggle → *+ New Notebook* → *File → Import Notebook* → upload `notebooks/p3/kill_resume_test.ipynb`.
   Session options: Accelerator **GPU T4** (or None), Internet **On**. Then *+ Add Input* → your bundle
   dataset, and *Add-ons → Secrets* → tick **RCLONE_CONF**.
2. Run **Cells 1-3**. Cell 3 must print `rclone configured: True`.
3. **Part A (automatic):** run **Cell 4**. It kills its own training process half-way through epoch 4, deletes
   the local checkpoints and resumes from Drive. It prints a one-row table.
4. **Part B (the I3 acceptance test):** run **Cell 5**. When the output shows `epoch   4` (or later), stop the
   whole session: top-right power button → **Stop session**. Save the run name printed by Cell 5 and the last
   `epoch N` number you saw.
5. Open the notebook again (*Edit*). Set `RUN_B_OVERRIDE` to that exact run name and `LAST_PRINTED_B = N`
   in Cell 1. Run **Cells 1-3**, then **Cell 6** to resume from Drive. Cell 6
   uses a fresh local checkpoint folder to verify Drive recovery. Run **Cell 7**
   to collect the results.
6. Copy everything Cell 7 prints (the table and the `KILLTEST_RESULT` lines) and send it to the P3 owner,
   or log it yourself: save it to a file and run
   `python -m p3_ops.kill_test_log --paste <file>` (shows the rows), then the same command with `--write`
   (appends them to the table below). Only a Part B row from Kaggle is written as a "Kaggle" row; Part A is a
   supporting row.

Manual alternative (no notebook): sections 1-4a, then
`!PYTHONPATH=src python -m p3_ops.cloud.demo --run killtest_<date> --epochs 20 --epoch-seconds 30`, stop the
session after `epoch   4`, reopen, re-run sections 2-4a and the same command, and check the first line
(`start at epoch …`).

**Pass rule:** epochs lost ≤ 1, where epochs lost = (last epoch printed before the kill + 2) − (epoch the restart begins at). So the restart must begin right after the last completed epoch, and only the interrupted epoch is re-run. Checkpoints must be on Drive, and the run must finish to epoch 19. (Before 2026-10-10 the wording was "resumed epoch ≥ last completed epoch", which would have allowed 2 lost epochs.)

| Date | Platform / GPU | Run name | Last epoch printed before kill | Killed how | Checkpoints on Drive after kill | First line after restart | Epochs lost | Pass? | Notes |
|---|---|---|---|---|---|---|---|---|---|
| | Kaggle / T4 | | | Stop session | | | | | |
| | Colab / T4 (optional) | | | Runtime → Disconnect and delete runtime | | | | | |
| 2026-12-03 | Kaggle / no GPU (CPU) | `killtest_B_2026-12-03` | 6 | Stop session | `ckpt_best.pt`, `ckpt_epoch0005.pt`, `ckpt_epoch0006.pt` | `start at epoch 7 (resumed from ckpt_epoch0006.pt)` | 1 | yes | Part B finished at epoch 19. |

CPU simulation (automated, `tests/p3_ops/`): kills at epochs 0, 1, 3 and 5 plus a double kill. Each time the run resumes at the killed epoch, and the final weights are bit-identical to a run that was never killed. Passed on 2026-10-07.
