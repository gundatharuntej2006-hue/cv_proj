# P3 review and remaining checks

## What the team needs to decide

- Kunal (P4) approved the [D19 amendment](p3_regional_protocol_draft.md)
  for development validation and the full-frame V2 orchestrator at `67ec435`.
  That commit is the exclusive D19 boundary. The rule-only commit is `f4d019b`.
  Review validation evidence before locking D19.
- Atul (P2) approved the [D20 code licences](../decisions/p3_licences.json)
  on the evidence in `67ec435`. He verified the D-FINE pin, the installed
  grad-cam 1.5.7 licence and all three evidence hashes, including RT-DETRv2.
  His approval covers code only. Kunal (P4) reviewed D20 at `67ec435`,
  independently verified all three hashes and matched the training checkpoint
  to its recorded digest. His review includes the upstream COCO-only terms,
  D05 restrictions and [private R-7 scope](team_decisions_2026-12-11.md).
  The [current decision rules](../decisions/README.md) supersede the separate
  acknowledgement step in the December 12 review. P4's review is recorded.
  P3 locked D20 on `ritika` on 18 December under the procedure at `1a346e0`.
  Kunal's review covers the evidence. His [earlier handoff](https://github.com/gundatharuntej2006-hue/cv_proj/blob/74b68bd/docs/p4_handover_kunal.md)
  still lists the separate acknowledgement as pending. Reconcile the procedure
  during integration before relying on this lock for the sealed run.
- D19 validation and E6 both need Tharun's verified manifest and release index
  by pendrive. Check `data/processed/v1/manifest.parquet` and
  `data/releases/tbx11k-r1-handoff.json` against the [D24 digests](../decisions/p3_detector_preprocessing.json)
  beginning `f58e9bc7` and `fb0443fb` respectively. The older `4f3193bb` manifest differs.
  Use the updated ritika checkout containing the D19 rule for validation.
  E6 can use the reviewed `67ec435` pipeline. Record the actual commit for each run.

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

Keep the raw parity and randomisation files private. Share only aggregate
statistics. Exclude the parity `images` array, randomisation `per_image` rows
and both `per_image_abs` arrays. For E6 share only the two summary CSVs
and Markdown tables. Keep overlays and per-image timing files local.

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
