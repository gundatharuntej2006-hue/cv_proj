# Kaggle-to-Drive checkpoint recovery

The [recovery notebook](kill_resume_test.ipynb) trains a small synthetic model
on Kaggle and saves its checkpoints to Google Drive. The acceptance test
passes when a fresh Kaggle session resumes the same run from Drive, finishes
training, and reports at most one epoch lost. A GPU is optional. The only
dataset to attach is the code bundle.

## 1. Connect Google Drive from Windows

1. [Download and unzip rclone](https://rclone.org/install/). Open PowerShell in
   the folder containing `rclone.exe` and run:

   ```powershell
   .\rclone.exe config
   ```

2. Choose **New remote**, name it `gdrive`, select **Google Drive** as the
   storage type, and use the `drive.file` scope. Complete the browser sign-in
   with the Drive account you will use for this test. If the shared sign-in
   fails or your team uses its own OAuth credentials, follow
   [rclone's Google Drive client setup](https://rclone.org/drive/#making-your-own-client-id).
3. Create the checkpoint folder and copy the connection settings to the
   clipboard:

   ```powershell
   .\rclone.exe mkdir gdrive:tb_checkpoints
   .\rclone.exe config show gdrive | Set-Clipboard
   ```

   The clipboard now contains a Drive login token. Paste it only into the
   Kaggle secret in the next section.

## 2. Set up the private Kaggle notebook

1. Import [kill_resume_test.ipynb](kill_resume_test.ipynb) into a private
   Kaggle notebook. Set **Accelerator** to **None** and **Internet** to **On**.
2. Use the existing
   [recovery code bundle](../../artifacts/p3/kaggle/drive-recovery/p3_code_bundle.zip)
   if it is available in your checkout. Otherwise, build one from the
   repository root in PowerShell:

   ```powershell
   $env:PYTHONPATH = "src"
   python -m p3_ops.kaggle_bundle
   ```

   The build writes `artifacts/p3/kaggle/p3_code_bundle.zip`. Upload the ZIP as
   a **private** Kaggle dataset and attach it with **Add Input**.
   [Kaggle notebook inputs](https://www.kaggle.com/docs/notebooks)
3. Open **Add-ons → Secrets**, create `RCLONE_CONF`, paste the settings from
   the clipboard, and enable the secret for this notebook.
4. Run **Cells 1–3** individually. Use the cell numbers in the notebook's
   code comments. Cell 3 should print `rclone configured: True`. If it prints
   `False`, check that the secret is enabled before starting training.

## 3. Stop the session while training

1. **Optional:** Run **Cell 4** for an automatic process-kill check. The
   actual acceptance test starts in **Cell 5**.
2. Run **Cell 5** and copy the exact `killtest_B_...` run name it prints.
3. After `epoch 4` or a later epoch appears, write down the last epoch number
   you saw. Use **Stop session** while the cell is still running. This stops
   the Kaggle session, which is the interruption the test measures.

## 4. Resume from Drive

1. Reopen the same notebook in **Edit** mode. In **Cell 1**, set
   `RUN_B_OVERRIDE` and `LAST_PRINTED_B` to the values you recorded. For
   example:

   ```python
   RUN_B_OVERRIDE = "killtest_B_2026-12-03"
   LAST_PRINTED_B = 4
   ```

2. Run **Cells 1–3**, then **Cell 6**, then **Cell 7**. Skip Cells 4 and 5 after
   the restart. Cell 6 creates an empty local checkpoint folder, lists the
   checkpoints found on Drive, and restores the saved run.
3. Copy the **Part B** results table and the `KILLTEST_RESULT` line from
   **Cell 7**. The test passes when the table says **PASS**, training
   finished, and at most one epoch was lost. Keep the output for section 10
   of the [P3 Kaggle runbook](../../docs/p3_kaggle_runbook.md).
