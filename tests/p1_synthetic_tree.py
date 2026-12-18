"""A tiny synthetic TBX11K-like tree for the P1 release-build tests (no real data).

Twelve generated 600 x 560 radiograph stand-ins with two dark "lungs" (the stub segmenter in
``test_p1_segmentation`` marks dark pixels as lung), the official list and COCO annotation files,
C01 v0 written by hand, and a C01 v1 built with ``p1_data.c01_v1`` from a two-pair ledger:

* ``h3`` is a confirmed duplicate of ``h1`` (both train): excluded in v1;
* ``h4`` (calibration) and ``h5`` (internal_test) are unresolved: ``h5`` moves to calibration.

``tb4`` has no dark region, so its mask is empty and it falls back to the full frame. ``tb2`` has a
latent box in the image corner, fully outside any lung crop; ``tb1`` has a box that straddles the
lung edge, so the 0.10 crop clips it.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from p1_data import c01_v1
from p1_data.splits import C01_COLUMNS, write_manifest

W, H = 600, 560
# image_id: (folder, official, v0 split, category, [(category_id, [x, y, w, h]) in source pixels])
IMAGES = {
    "h1": ("health", "train", "train", "healthy", []),
    "h2": ("health", "train", "development", "healthy", []),
    "h3": ("health", "train", "train", "healthy", []),
    "s1": ("sick", "train", "train", "sick_non_tb", []),
    "tb1": ("tb", "train", "train", "active_tb", [(1, [150, 200, 60, 50]), (1, [10, 200, 80, 60])]),
    "tb2": ("tb", "train", "train", "latent_tb", [(2, [380, 250, 70, 40]), (2, [2, 2, 25, 25])]),
    "tb3": ("tb", "train", "development", "active_tb", [(1, [400, 300, 50, 50])]),
    "tb4": ("tb", "train", "development", "active_tb", [(1, [200, 200, 40, 40])]),
    "h4": ("health", "val", "calibration", "healthy", []),
    "tb5": ("tb", "val", "calibration", "active_tb", [(1, [160, 150, 40, 40])]),
    "h5": ("health", "val", "internal_test", "healthy", []),
    "tb6": ("tb", "val", "internal_test", "active_tb", [(1, [170, 160, 40, 40])]),
}
NO_LUNGS = {"tb4"}


def _pixels(image_id: str, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    image = np.full((H, W), 200, np.uint8) + rng.integers(0, 20, (H, W), dtype=np.uint8)
    if image_id not in NO_LUNGS:
        image[90:470, 80:270] = 40
        image[90:470, 330:520] = 40
    return image


def write_tree(root: Path) -> tuple[Path, Path, Path, Path, Path]:
    """Write the raw tree and C01 files under ``root``; return (raw, v0, v1, changes, c01 report)."""
    raw = root / "raw"
    coco = {o: {"images": [], "annotations": [], "categories": [
        {"id": 1, "name": "ActiveTuberculosis"}, {"id": 2, "name": "ObsoletePulmonaryTuberculosis"},
        {"id": 3, "name": "PulmonaryTuberculosis"}]} for o in ("train", "val")}
    lists: dict[str, list[str]] = {"train": [], "val": []}
    rows = []
    for k, (image_id, (folder, official, split, category, boxes)) in enumerate(sorted(IMAGES.items())):
        entry = f"{folder}/{image_id}.png"
        (raw / "imgs" / folder).mkdir(parents=True, exist_ok=True)
        Image.fromarray(_pixels(image_id, k), "L").save(raw / "imgs" / entry)
        lists[official].append(entry)
        doc = coco[official]
        coco_id = len(doc["images"]) + 1
        doc["images"].append({"id": coco_id, "file_name": entry, "width": W, "height": H})
        for category_id, bbox in boxes:
            doc["annotations"].append({"id": len(doc["annotations"]) + 1, "image_id": coco_id,
                                       "category_id": category_id, "bbox": bbox, "area": bbox[2] * bbox[3],
                                       "iscrowd": 0})
        tb = int(folder == "tb")
        active = 1 if category == "active_tb" else (0 if not tb else None)
        rows.append({"image_id": image_id, "rel_path": f"imgs/{entry}", "official_split": official,
                     "split": split, "category": category, "tb_label": tb, "active_tb_label": active,
                     "has_boxes": bool(boxes), "n_boxes": len(boxes), "dup_of": None, "split_version": "v0",
                     "seed": 7})
    (raw / "lists").mkdir(parents=True)
    (raw / "annotations" / "json").mkdir(parents=True)
    for official in ("train", "val"):
        (raw / "lists" / f"TBX11K_{official}.txt").write_text("\n".join(lists[official]) + "\n", encoding="utf-8")
        (raw / "annotations" / "json" / f"TBX11K_{official}.json").write_text(json.dumps(coco[official]),
                                                                            encoding="utf-8")
    frame = pd.DataFrame(rows)[C01_COLUMNS]
    frame["active_tb_label"] = frame["active_tb_label"].astype("Int8")
    v0 = root / "data/splits/tbx11k_splits_v0.csv"
    write_manifest(frame, v0)

    pairs = [("C000", "h1", "h3", "DUPLICATE"), ("C001", "h4", "h5", "INCONCLUSIVE")]
    ledger = pd.DataFrame([{"candidate_id": c, "image_id_a": a, "split_a": IMAGES[a][2], "image_id_b": b,
                            "split_b": IMAGES[b][2], "cosine_similarity": "0.99", "duplicate_verdict": v}
                           for c, a, b, v in pairs])
    ledger_path = root / "artifacts/p1/ledger.csv"
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    ledger.to_csv(ledger_path, index=False)
    inventory = root / "artifacts/p1/inventory.csv"
    ledger.assign(duplicate_verdict="PENDING").to_csv(inventory, index=False)
    v1, changes, report = (root / "data/splits/tbx11k_splits_v1.csv", root / "artifacts/p1/c01_v1_changes.csv",
                           root / "artifacts/p1/c01_v1_report.json")
    assert c01_v1.main(["--v0", str(v0), "--ledger", str(ledger_path), "--inventory", str(inventory),
                        "--out", str(v1), "--changes", str(changes), "--report", str(report)]) == 0
    return raw, v0, v1, changes, report


SANITY = {"area_min": 0.05, "area_max": 0.8, "min_components": 2, "min_box_frac": 0.3, "max_edges": 2}


def build_release(root: Path, release_id: str = "tbx11k-r1") -> tuple[Path, str]:
    """``write_tree``, then C04 v1, stub masks on v1 (``make_masks --version v1``) and
    ``p1_data.release_v1`` with CLAHE and C05. Returns (raw root, C01 v1 SHA-256)."""
    from p1_data import make_masks, make_store, release_v1
    from p1_data.store import file_sha256
    from test_p1_segmentation import FAKE_WEIGHTS, StubSegmenter

    raw, _v0, v1, _changes, _report = write_tree(root)
    sha = file_sha256(v1)
    assert make_store.main(["--raw-root", str(raw), "--version", "v1", "--c01", str(v1), "--c01-sha256", sha,
                            "--project-root", str(root),
                            "--report", str(root / "artifacts/p1/c04_v1_validation.json")]) == 0
    digest = json.loads((root / "artifacts/p1/c04_v1_validation.json").read_text(encoding="utf-8"))["pixel_digest"]
    assert make_masks.main(["--project-root", str(root), "--version", "v1", "--c01", "data/splits/tbx11k_splits_v1.csv",
                            "--c04-pixel-digest", digest], segmenter=StubSegmenter(), weights_sha256=FAKE_WEIGHTS) == 0
    (root / "sanity.json").write_text(json.dumps(SANITY), encoding="utf-8")
    assert release_v1.main(["--raw-root", str(raw), "--data-root", str(root), "--release-id", release_id,
                            "--c01-sha256", sha, "--c01-report", "artifacts/p1/c01_v1_report.json", "--clahe",
                            "--masks", "data/processed/v1/lung_masks.parquet",
                            "--masks-report", "artifacts/p1/c05_masks_v1_validation.json",
                            "--sanity", "sanity.json"]) == 0
    return raw, sha
