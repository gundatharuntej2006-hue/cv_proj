"""Regional D19 rule approved for development validation. Lock only after evidence review."""
from __future__ import annotations

import sys

from p3_det import decisions as dec

D19_PATH = dec.REPO / "decisions" / "p3_gradcam_config.json"

CRITERION = (
    "Regional D19 amendment approved by P4 for development validation only. Exclusive D19 history boundary "
    "67ec4351688e38a98ed5fc49742ba406704b6e07. Use the verified C01 v1 development release and D14 "
    "radino_regional_g12_max_bin head SHA-256 2a9fe30be5e149905134cc01296ef55050c84f301e0426f9bbd07f22b2b09a26. "
    "Use p2_cls.api_v2.classifier_module with the full 512x512 grayscale frame, CLAHE off and P2 lungs-only "
    "masking once. Explain TB output 1 of [0, logit] before calibration or fusion, the mean of five seed maxima "
    "over 12x12 regions. Target the last RAD-DINO block output because patch tokens directly supply the "
    "regional head. Drop prefix tokens by count and retain the final 37x37 patches (518 px input, 14 px "
    "patches). Apply pytorch-grad-cam 1.5.7 GradCAM with ReLU, bilinear resize to 512x512 and full-frame "
    "min-max scaling to [0,1], float16. Constant maps yield zeros. On all readable development images require "
    "absolute logit error <= 0.02 per image between the float32 provider and GPU serving. Report maximum error "
    "and seed-region disagreements. Resolve failures before interpreting maps. On 20 development images (seed "
    "0, 10 TB and 10 non-TB), reinitialise all five head weight and bias buffers using a fresh PyTorch "
    "Linear(768, 5) with default initialisation and seed 0. Compare trained and randomised heatmaps over all "
    "full-frame pixels. Require the unrounded mean of |Spearman rank correlation| for head-only randomisation "
    "to be below 0.5 (mean |rho| < 0.5). A signed rule could accept an inverted heatmap. Report signed and "
    "absolute correlations, maximum |Spearman| and undefined counts. Count undefined correlations as zero and "
    "investigate constant trained maps before sign-off. Keep per-image values private. Also report the same "
    "check with the same randomised head and last block reset. Require peak reserved GPU memory <= 5.5 GB for "
    "one explanation on the RTX 4050 after one warm-up. Review validation evidence before locking."
)


def criterion_template(today: str | None = None) -> dict:
    return dec.new_decision(
        "D19", "Regional Grad-CAM for RAD-DINO V2 on the full 512x512 frame", CRITERION,
        ["last block output"], ["development"], today)


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv != ["criterion"]:
        print("usage: python -m p3_xai.d19 criterion", file=sys.stderr)
        return 2
    dec.write_criterion(D19_PATH, criterion_template())
    print(f"wrote {D19_PATH.relative_to(dec.REPO)}; commit it before running the sanity check")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
