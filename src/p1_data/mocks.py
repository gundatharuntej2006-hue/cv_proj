"""P1-03: deterministic, synthetic mocks of the P1 contracts for ``TB_MOCK=1``.

``tbcore.paths.resolve_path`` redirects ``<rel_path>`` to ``mock/<rel_path>`` when
``TB_MOCK=1``, so the mocks use the contract paths under ``mock/``:

=====  ==========================================================  =========================
C01    ``mock/data/splits/tbx11k_splits_v1.csv``                   every split, incl. sealed
C02    ``mock/data/splits/external_v1.csv``                        Shenzhen + Montgomery rows
C05    ``mock/data/processed/v1/lung_roi.parquet`` + ``masks/``    open splits, 4 margins
C06    ``mock/data/boxes/v1/coco_{split}_m{margin:.2f}.json``      open splits, 4 margins
=====  ==========================================================  =========================

Everything here is synthetic: IDs start with ``mock_``, no value comes from TBX11K,
Shenzhen or Montgomery, and nothing here is evidence for any decision. Not mocked yet:
C04 (its schema is still a draft), C06 full-image files and ``outside_crop_v1.csv``
(both await the C06 change request, TA-19 to TA-23).

Conventions that are **not decided** and are illustrative only: half-open crop boxes
(TA-22 draft), the margin expansion (floor/ceil, then clamp; D09/P1-10), the
``tb_subtype`` mapping (TA-21 draft) and the extra COCO fields ``orig_bbox_512`` and
``tb_subtype`` (what P3's current reader expects; not in the frozen C06 spec).

Regenerate with ``python -m p1_data.mocks [--out mock]``; ``tests/test_p1_mocks.py``
checks the committed files equal a fresh generation.
"""

from __future__ import annotations

import argparse
import io
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from p1_data.artifacts import atomic_write_bytes

SEED = 20260921
SIZE = 512
MARGINS = (0.0, 0.05, 0.10, 0.15)
OPEN_SPLITS = ("train", "development", "calibration")
SEALED_SPLITS = ("internal_test", "challenge_test")
C01_COLUMNS = ["image_id", "rel_path", "official_split", "split", "category", "tb_label",
               "active_tb_label", "has_boxes", "n_boxes", "dup_of", "split_version", "seed"]
C05_COLUMNS = ["image_id", "mask_path", "lung_area_frac", "n_components", "lung_x0", "lung_y0",
               "lung_x1", "lung_y1", "sanity_pass", "fail_reasons", "margin", "crop_x0",
               "crop_y0", "crop_x1", "crop_y1", "fallback_full"]
C01_PATH = "data/splits/tbx11k_splits_v1.csv"
C02_PATH = "data/splits/external_v1.csv"
C05_PATH = "data/processed/v1/lung_roi.parquet"
MASK_DIR = "data/processed/v1/masks"


def c06_path(split: str, margin: float) -> str:
    return f"data/boxes/v1/coco_{split}_m{margin:.2f}.json"


# (image_id, split, category, n_lesions); one per category for each open split.
_OPEN_IMAGES = [
    (f"mock_{c}{i}", split, cat, n)
    for i, split in enumerate(OPEN_SPLITS, start=1)
    for c, cat, n in (("h", "healthy", 0), ("s", "sick_non_tb", 0),
                      ("tba", "active_tb", 2), ("tbl", "latent_tb", 1))
]
# The last development image fails the sanity check and falls back to the full frame.
_FALLBACK_ID = "mock_tbl2"


def _labels(category: str) -> tuple[int, object]:
    if category in ("healthy", "sick_non_tb"):
        return 0, 0
    if category == "active_tb":
        return 1, 1
    return 1, 0  # latent_tb


def c01_frame() -> pd.DataFrame:
    rows = []
    for image_id, split, category, n in _OPEN_IMAGES:
        tb, active = _labels(category)
        rows.append([image_id, f"imgs/mock/{image_id}.png", "train", split, category, tb, active,
                     n > 0, n, "", "v1", SEED])
    for i, split in enumerate(SEALED_SPLITS, start=1):
        image_id = f"mock_sealed{i}"
        official = "test" if split == "challenge_test" else "val"
        category, tb, active = ("unknown", -1, "") if split == "challenge_test" else ("healthy", 0, 0)
        rows.append([image_id, f"imgs/mock/{image_id}.png", official, split, category, tb, active,
                     False, 0, "", "v1", SEED])
    rows.append(["mock_dup1", "imgs/mock/mock_dup1.png", "train", "excluded_duplicate", "healthy",
                 0, 0, False, 0, "mock_h1", "v1", SEED])
    frame = pd.DataFrame(rows, columns=C01_COLUMNS)
    return frame.sort_values("image_id", kind="mergesort").reset_index(drop=True)


def c02_frame() -> pd.DataFrame:
    rows = [["mock_montgomery_0001", "montgomery/CXR_png/MCUCXR_0001_0.png", "montgomery", 0],
            ["mock_montgomery_0002", "montgomery/CXR_png/MCUCXR_0002_1.png", "montgomery", 1],
            ["mock_shenzhen_0001", "shenzhen/CXR_png/CHNCXR_0001_0.png", "shenzhen", 0],
            ["mock_shenzhen_0002", "shenzhen/CXR_png/CHNCXR_0002_1.png", "shenzhen", 1]]
    return pd.DataFrame([[i, p, s, t, "external_test", 2048, 2048, "v1"] for i, p, s, t in rows],
                        columns=["image_id", "rel_path", "source", "tb_label", "split",
                                 "orig_h", "orig_w", "manifest_version"])


def _rng(image_id: str) -> np.random.Generator:
    return np.random.default_rng([SEED, *image_id.encode("ascii")])


def _lung_box(image_id: str) -> tuple[int, int, int, int]:
    r = _rng(image_id)
    return (int(r.integers(70, 110)), int(r.integers(40, 70)),
            int(r.integers(400, 440)), int(r.integers(420, 460)))


def _lesions(image_id: str, n: int, lung: tuple[int, int, int, int]) -> list[tuple[int, int, int, int]]:
    r = _rng(image_id + "/lesions")
    x0, y0, x1, y1 = lung
    boxes = []
    for k in range(n):
        if k == 0 and n > 1:  # straddles the lung edge, so tight crops clip it
            bx0, by0 = x0 - 20, int(r.integers(y0 + 40, y1 - 80))
        else:
            bx0, by0 = int(r.integers(x0 + 20, x1 - 80)), int(r.integers(y0 + 20, y1 - 80))
        boxes.append((max(0, bx0), by0, max(0, bx0) + 50, by0 + 40))
    return boxes


def _mask(lung: tuple[int, int, int, int]) -> np.ndarray:
    """Two filled half-boxes inside the lung box: one component per lung."""
    x0, y0, x1, y1 = lung
    mid = (x0 + x1) // 2
    mask = np.zeros((SIZE, SIZE), dtype=np.uint8)
    mask[y0:y1, x0:mid - 8] = 255
    mask[y0:y1, mid + 8:x1] = 255
    return mask


def crop_for_margin(lung: tuple[int, int, int, int], margin: float) -> tuple[int, int, int, int]:
    """Illustrative only (TA-22 draft, D09 pending): expand by ``margin`` of the lung box
    size on each side, floor the start, ceil the end, clamp to the half-open frame."""
    x0, y0, x1, y1 = lung
    mx, my = margin * (x1 - x0), margin * (y1 - y0)
    return (max(0, math.floor(x0 - mx)), max(0, math.floor(y0 - my)),
            min(SIZE, math.ceil(x1 + mx)), min(SIZE, math.ceil(y1 + my)))


def c05_frame() -> pd.DataFrame:
    rows = []
    for image_id, _split, _category, _n in _OPEN_IMAGES:
        lung = _lung_box(image_id)
        mask = _mask(lung) > 0
        fallback = image_id == _FALLBACK_ID
        for margin in MARGINS:
            crop = (0, 0, SIZE, SIZE) if fallback else crop_for_margin(lung, margin)
            rows.append([image_id, f"{MASK_DIR}/{image_id}.png", float(mask.mean()), 2, *lung,
                         not fallback, "AREA_LOW" if fallback else "", margin, *crop, fallback])
    return pd.DataFrame(rows, columns=C05_COLUMNS)


def c06_documents() -> dict[str, dict]:
    docs: dict[str, dict] = {}
    for split in OPEN_SPLITS:
        for margin in MARGINS:
            doc = {"images": [], "annotations": [],
                   "categories": [{"id": 1, "name": "tb_lesion"}]}
            ann_id = 1
            for image_id, img_split, category, n in _OPEN_IMAGES:
                if img_split != split:
                    continue
                lung = _lung_box(image_id)
                crop = ((0, 0, SIZE, SIZE) if image_id == _FALLBACK_ID
                        else crop_for_margin(lung, margin))
                cx0, cy0, cx1, cy1 = crop
                coco_id = len(doc["images"]) + 1
                doc["images"].append({"id": coco_id, "file_name": image_id, "width": cx1 - cx0,
                                      "height": cy1 - cy0, "crop_box": list(crop)})
                subtype = "active" if category == "active_tb" else "latent"
                for bx0, by0, bx1, by1 in _lesions(image_id, n, lung):
                    c = [max(bx0, cx0) - cx0, max(by0, cy0) - cy0,
                         min(bx1, cx1) - cx0, min(by1, cy1) - cy0]
                    if c[2] <= c[0] or c[3] <= c[1]:
                        continue
                    doc["annotations"].append({
                        "id": ann_id, "image_id": coco_id, "category_id": 1, "iscrowd": 0,
                        "bbox": [c[0], c[1], c[2] - c[0], c[3] - c[1]],
                        "area": (c[2] - c[0]) * (c[3] - c[1]), "tb_subtype": subtype,
                        "orig_bbox_512": [bx0, by0, bx1 - bx0, by1 - by0]})
                    ann_id += 1
            docs[c06_path(split, margin)] = doc
    return docs


def _csv_bytes(frame: pd.DataFrame) -> bytes:
    buffer = io.StringIO()
    frame.to_csv(buffer, index=False, lineterminator="\n")
    return buffer.getvalue().encode("utf-8")


def _png_bytes(array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(array, mode="L").save(buffer, format="PNG", optimize=False)
    return buffer.getvalue()


def generate(out: str | Path = "mock") -> list[str]:
    """Write every P1 mock under ``out``; return the relative paths written."""
    out = Path(out)
    files: dict[str, bytes] = {C01_PATH: _csv_bytes(c01_frame()), C02_PATH: _csv_bytes(c02_frame())}
    for path, doc in c06_documents().items():
        files[path] = (json.dumps(doc, indent=1, sort_keys=True) + "\n").encode("utf-8")
    for image_id, *_rest in _OPEN_IMAGES:
        files[f"{MASK_DIR}/{image_id}.png"] = _png_bytes(_mask(_lung_box(image_id)))
    for rel, data in files.items():
        atomic_write_bytes(out / rel, data)
    (out / C05_PATH).parent.mkdir(parents=True, exist_ok=True)
    c05_frame().to_parquet(out / C05_PATH, index=False)
    return sorted([*files, C05_PATH])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Regenerate the synthetic P1 contract mocks.")
    parser.add_argument("--out", default="mock")
    args = parser.parse_args(argv)
    for rel in generate(args.out):
        print(rel)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
