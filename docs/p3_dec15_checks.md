# P3 development checks, 15 December 2026

Run from the repository root with src on PYTHONPATH. Keep the run folder private.

## D18 candidate threshold

```powershell
python -m p3_det.lock_threshold preview --run "$env:P3_RUN_512"
```

Point P3_RUN_512 at the final development run containing run_meta.json, train_log.csv,
dev_ground_truth.json, dev_detections_best.json and checkpoints_sha256.txt.
Include ckpt_best.pt to verify its bytes. Without it the digest is a manifest claim
and verified_from_file is false. Compare the output with the [Stage 2 handoff](../report/p3_detector.md#input-size-selection-d16).
The preview prints aggregate results only and leaves decisions untouched. The existing
result --dry-run command writes an unlocked decision and still checks registration history.

P4 confirmed the [D18 boundary](p3_decision_history_conflict.md#d18-history-review).
The formal result checks locked D17 and the published 512 px file hashes.
To lock the reviewed result, run

```powershell
python -m p3_det.lock_threshold result --run "$env:P3_RUN_512" --lock --reviewed-by "p4"
```

The [17 December amendment](p3_decision_history_conflict.md#d18-procedure-amendment-17-december-2026)
makes guide acknowledgement optional for D18.

## D19 head and development checks

Updated 17 December against main `b05c6f2`. Use the D14 weighted-sampler head
`2a9fe30b`. The previous check used the superseded logit-adjusted head.
The hashes come from promotion.json, using bundle_json_sha256_as_committed
for the LF checkout of bundle.json.

```powershell
$env:P2_BUNDLE = "artifacts/p2/bundle_v2_regional"
python -m p3_xai.regional --check-head --bundle "$env:P2_BUNDLE" --bundle-hashes docs/evidence/p3_d19_c01_hashes.json
python -m p3_xai.regional --bundle "$env:P2_BUNDLE" --bundle-hashes docs/evidence/p3_d19_c01_hashes.json --data-root "$env:C01_ROOT"
```

The first command uses synthetic tokens. The second requires the approved C01 release,
RAD-DINO and the serving segmentation model. Review seed peaks and image scores before
randomisation, CUDA memory measurement and guide review. D19 still describes the original
CLS approach. A reviewed regional criterion is required before accepting regional evidence.

## D20 offline evidence

Run `python -m pytest tests/p3_decisions/test_d20_licences.py -q`.
The [evidence index](evidence/p3_licences/README.md) links pinned sources.
The three archived licences matched D20 after LF normalisation. The D-FINE copy
also matched the checkout at 956d170. The dataset terms discrepancy remains with
P1 and P4. Reviewer and guide fields remain unset.
