# P3 review and remaining checks

## What the team needs to decide

- Kunal, please confirm the D19 history boundary and review the
  [regional amendment](p3_regional_protocol_draft.md). Record the agreed rule
  before formal development checks. The original D19 remains unchanged.
- A second team member should review the [D20 evidence](../decisions/p3_licences.json),
  including the checkpoint terms and dataset restrictions. Resolve the outstanding
  acknowledgement with the guide. Record the actual reviewer before locking.
- Atul, please arrange time on the RTX 4050 with the launch kit and the
  verified C01 v1 development release. The launch kit alone lacks that release.

## On the project laptop

Use the reviewed code in a clean checkout and record its commit. The launch kit
README supplies the four TB_P2 settings, gate bank and detector files. Verify
their hashes, initialise the pinned D-FINE submodule and use the CUDA-enabled
project environment. Set TB_DATA_ROOT and TB_P1_RELEASE_INDEX for the verified
development release. Use private local storage outside synced folders for outputs.
Do not use sealed or calibration images.

The commands below use PowerShell in the repository root. Choose a new folder
for each run. Stop on a nonzero exit or a failed check. Keep per-image JSON,
CSVs, PDFs and overlays off Git and out of chat.

```powershell
$env:PYTHONPATH = "src"
$out = Join-Path $env:LOCALAPPDATA ("P3-" + [guid]::NewGuid())
New-Item -ItemType Directory -Path $out
$env:TB_OVERLAY_DIR = Join-Path $out "overlays"
$b = $env:TB_P2_BUNDLE_V2
python -c "import torch; print(torch.cuda.get_device_name(0))"
python -m p3_xai.regional --bundle $b --check-head --bundle-hashes docs/evidence/p3_d19_c01_hashes.json
```

After review, compare scores on development images first. Check the maximum
absolute logit error against the reviewer-approved tolerance and inspect
seed-region mismatches. The score command reports differences without deciding
acceptance. Then run randomisation and memory measurement in fresh processes.

```powershell
python -m p3_xai.regional --bundle $b --bundle-hashes docs/evidence/p3_d19_c01_hashes.json | Out-File "$out/parity.json" -Encoding utf8
python -m p3_xai.regional --bundle $b --randomisation | Out-File "$out/randomisation.json" -Encoding utf8
python -m p3_xai.regional --bundle $b --vram | Out-File "$out/vram.json" -Encoding utf8
```

For E6 use 3 warm-ups and 100 measured development images in each mode.
Confirm the analysed count and every measured stage before reporting timings.
The CPU command imports torch after disabling CUDA. The GPU command needs
the RTX 4050. Use a public image with known boxes for the PDF after D23 locks.
Set PUBLIC_XRAY to its credited local path. Inspect the original image,
overlay alignment, box count, link-rule flag, disclaimer and scope statement.

```powershell
python -m p3_ops.latency --mode gpu --orchestrator-factory p3_ops.verified_pipeline:factory --out-dir $out
python -m p3_ops.latency --mode cpu --orchestrator-factory p3_ops.verified_pipeline:factory --out-dir $out
python -m p3_ops.verified_pipeline --public-image $env:PUBLIC_XRAY --out "$out/public-sample.pdf"
```

Update the P3 report with reviewed aggregate outputs. Retain D18 at 0.011,
the public-image limitation and the small latent-TB sample caveat. Kunal reviews
the report. No command here locks a decision or starts a sealed run.
