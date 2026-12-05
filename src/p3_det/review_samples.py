"""Prepare a local, reproducible visual review of 50 development detector inputs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .data.config import DataPaths, resolve_preprocessing
from .data.dataset import DetDataConfig, TBDetectionDataset


def render(paths: DataPaths, out: Path, *, n: int = 50, seed: int = 0) -> Path:
    margin, clahe, provisional = resolve_preprocessing()
    if provisional or paths.release is None:
        raise PermissionError("Review requires a locked D24 and verified P1 release")
    if n < 1:
        raise ValueError("Review sample size must be positive")
    data = TBDetectionDataset(DetDataConfig("development", augment=False, eval_mode=True), paths)
    ordered = sorted(range(len(data)), key=lambda i: data.samples[i].image_id)
    if len(ordered) < n:
        raise ValueError(f"Need {n} eligible development cases, found {len(ordered)}")
    indices = np.random.default_rng(seed).choice(ordered, n, replace=False).tolist()
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for start in range(0, n, 5):
        batch = indices[start:start + 5]
        sheet = Image.new("RGB", (536, 300 * len(batch)), "#111827")
        captions = ImageDraw.Draw(sheet)
        sheet_name = f"review-{start // 5 + 1:02}.png"
        for position, index in enumerate(batch):
            sample = data.samples[index]
            detector_image, detector_boxes, _ = data.load(index)
            with Image.open(sample.img_path) as source:
                full = source.convert("RGB").resize((256, 256))
            detector_view = Image.fromarray(detector_image).convert("RGB").resize((256, 256))
            full_draw, det_draw = ImageDraw.Draw(full), ImageDraw.Draw(detector_view)
            full_draw.rectangle(tuple(value / 2 for value in sample.crop_box), outline="#22d3ee", width=2)
            for box in sample.boxes_full512:
                full_draw.rectangle(tuple(box / 2), outline="#facc15", width=2)
            for box in detector_boxes:
                det_draw.rectangle(tuple(box / 2), outline="#facc15", width=2)
            top = 300 * position
            captions.text((8, top + 4), f"{start + position + 1:02}  Full frame and D24 region", fill="white")
            captions.text((272, top + 4), "Detector input", fill="white")
            sheet.paste(full, (8, top + 22))
            sheet.paste(detector_view, (272, top + 22))
            captions.text((8, top + 282), f"Lesion boxes: {len(sample.boxes_full512)} full, "
                                           f"{len(detector_boxes)} visible in detector input", fill="white")
            rows.append({"number": start + position + 1, "sheet": sheet_name, "image_id": sample.image_id,
                         "crop": list(sample.crop_box), "n_full_boxes": len(sample.boxes_full512),
                         "n_detector_boxes": len(detector_boxes)})
        sheet.save(out / sheet_name)
    manifest = out / "selection.json"
    manifest.write_text(json.dumps({"split": "development", "seed": seed, "release_sha256": paths.release.sha256,
                                    "margin": margin, "clahe": clahe, "cases": rows}, indent=2) + "\n",
                        encoding="utf-8")
    return manifest


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New private local output directory")
    args = parser.parse_args(argv)
    print(render(DataPaths.default(require_release=True), args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
