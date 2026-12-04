"""Compare a proposed D24 provider with verified development preprocessing and time the interface."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from p3_ops.latency import median_p95

from .data.config import DataPaths
from .export_c10 import split_images
from .integration_v2 import make_preprocessing_candidate_provider
from .result import check_inputs

ARMS = {
    "full-off": (None, False), "full-on": (None, True),
    "crop-off": (0.10, False), "crop-on": (0.10, True),
}


def measure(paths: DataPaths, providers: dict, *, n: int, synchronise) -> list[dict]:
    if n < 1:
        raise ValueError("Sample size must be positive")
    baseline, _ = split_images(paths, "development", "tbx11k", None, False)
    if len(baseline) < n:
        raise ValueError(f"Need {n} readable development images, found {len(baseline)}")
    ordered = sorted(baseline)
    indices = np.random.default_rng(0).choice(len(ordered), size=n, replace=False)
    sample = [ordered[i] for i in indices]
    summary = []
    for arm, provider in providers.items():
        expected, _ = split_images(paths, "development", "tbx11k", *ARMS[arm])
        by_id = {iid: (image, crop) for iid, image, crop in expected}
        if any(iid not in by_id for iid, _, _ in sample):
            raise ValueError(f"{arm}: the expected release inputs do not cover the development sample")
        timings = []
        pixel_matches = geometry_matches = 0
        for i, (iid, image_path, _) in enumerate(sample):
            with Image.open(image_path) as source:
                image = np.asarray(source.convert("L"))
            check_inputs(image, [0, 0, 512, 512])
            if i == 0:
                for _ in range(3):
                    check_inputs(*provider(image))
            synchronise()
            start = time.perf_counter()
            prepared, crop = check_inputs(*provider(image))
            synchronise()
            timings.append((time.perf_counter() - start) * 1000)
            expected_image, expected_crop = by_id[iid]
            with Image.open(expected_image) as source:
                pixel_matches += int(prepared.dtype == np.uint8
                                     and np.array_equal(prepared, np.asarray(source.convert("L"))))
            geometry_matches += int(crop == expected_crop)
        median, p95, count = median_p95(timings)
        summary.append({"arm": arm, "n": count, "median_ms": median, "p95_ms": p95,
                        "exact_pixel_matches": pixel_matches, "exact_crop_matches": geometry_matches})
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", action="append", choices=ARMS, required=True)
    parser.add_argument("--bundle", type=Path, help="Compatible P2 bundle for the crop arms")
    parser.add_argument("--sample-size", type=int, default=50)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error("--out must name a new report file")
    requires_bundle = any(ARMS[arm][0] is not None for arm in args.arm)
    bundle = None
    if requires_bundle:
        if args.bundle is None:
            parser.error("Crop arms require --bundle")
        from p2_cls.pipeline_v2 import load_bundle_v2

        bundle = load_bundle_v2(args.bundle)

    import torch

    use_cuda = requires_bundle and torch.cuda.is_available()
    paths = DataPaths.default(require_release=True)
    providers = {arm: make_preprocessing_candidate_provider(bundle, margin=ARMS[arm][0], clahe=ARMS[arm][1])
                 for arm in args.arm}
    results = measure(paths, providers, n=args.sample_size,
                      synchronise=torch.cuda.synchronize if use_cuda else lambda: None)
    passed = all(row["exact_pixel_matches"] == row["exact_crop_matches"] == row["n"] for row in results)
    report = {"status": "development_candidate_interface_check", "release_index_sha256": paths.release.sha256,
              "seed": 0, "warmup": 3, "scope": "preprocessing only",
              "device": torch.cuda.get_device_name() if use_cuda else "CPU",
              "all_parity_checks_pass": passed, "arms": results}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")
    print(args.out)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
