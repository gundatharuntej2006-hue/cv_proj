# Stage 2 detector decision evidence

## Registration and approval

Kunal (P4) confirmed the 35-epoch registration at `cd25af98873e998a0f624e36ceb238c4ce2f58a4`
for D16 and D17 only. The exclusive lower bound is `9f05682ff20c50c5bede0d60adf69e85fc3e863d`.
The [pre-run agreement](team_decisions_2026-12-11.md) was recorded in
[8486d34](https://github.com/gundatharuntej2006-hue/cv_proj/commit/8486d34f07b29bff8e389fc31f7ec71d8fe39bcb).
P4 requested 512 px and the highest development AP50 from that run, with ties going to
the earliest logged epoch. The decision tools must compute the selections from the private runs.

## Atul's verification handoff, relayed to P3

Atul verified Kunal's 512 hashes, 35 of 35 epochs and matching settings apart from
input size. Part C (512) used R7 reference `30cb80f`. Part B (640) used `e885465`.

| Selection | Development evidence reported by Atul |
|---|---|
| D16, final EMA | 512 at 0.7331 versus 640 at 0.7249. Paired difference (640 minus 512) -0.008, 95% CI -0.086 to +0.065. |
| D17, 512 best EMA | Epoch 24 at 0.7568. The supplied SHA-256 prefix for ckpt_best.pt is `1f40c31c`. |

The prefix identifies the handoff only. D17 requires the full digest from the checkpoint manifest.
The paired interval includes zero. The registered selection uses the higher point estimate.

## P3 reproduction

Part B had all 35 log rows and all 11 manifest entries matched. Recomputed final AP50 was
0.72492268 on 642 development images. The SHA-256 of the Part B handoff manifest was
`a1609fbdfaa95e93bde2484f02a338c78dc2fe8985d8e188d09e67f1ce148215`.
Private checkpoints, detections and image-level annotations stay outside Git.

Part C also passed all 11 manifest checks. The final 512 AP50 was 0.73307254.
The best checkpoint file matched SHA-256
`1f40c31c5e31ea6b6f762032f8b64d5ba6dc69a128772e8d0798172986d5b8ba`.
The [aggregate handoff](../artifacts/p3/det/stage2_handoff.json) records the private
file digests, R7 references, training counts and timing for reproducibility.
