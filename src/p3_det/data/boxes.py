"""P3-10: all original lesion boxes of a split in full 512 coordinates (D21: evaluate against ALL boxes).

Preferred source: an uncropped box file ``data/boxes/v1/coco_{split}_full.json`` (requested from P1,
docs/p3_contract_notes.md item 11). Until it exists, the widest-margin C06 file is used: it drops
only boxes lying fully outside the widest lung crop, and a warning says so.
"""
from __future__ import annotations

import json
import warnings

import numpy as np

from .config import MARGINS, DataPaths


def original_boxes(paths: DataPaths, split: str, *, required: bool = False) -> dict[str, dict]:
    """{image_id: {"boxes": float [k, 4] xyxy (512 coords), "subtypes": [str | None, ...]}}"""
    full = paths.full_boxes(split)
    if full.exists():
        src = full
        key = f"c06.{split}.full"
    elif required or paths.release is not None:
        raise FileNotFoundError(f"{full}: original full-image annotations are required")
    else:
        src = paths.coco(split, max(MARGINS))
        key = f"c06.{split}.m{max(MARGINS):.2f}"
        warnings.warn(f"no {full.name}; using {src.name}: boxes fully outside the widest crop are missing",
                      stacklevel=2)
    doc = json.loads(paths.source_bytes(key, src))
    return document_boxes(doc, src.name, full=src == full)


def document_boxes(doc: dict, name_for_errors: str = "C06 full", *, full: bool = True) -> dict[str, dict]:
    """``original_boxes`` output from an in-memory C06 document (``full``: a full-image file)."""
    name = {im["id"]: im["file_name"] for im in doc["images"]}
    out = {n: {"boxes": [], "subtypes": []} for n in name.values()}
    if len(out) != len(doc["images"]):
        raise ValueError(f"{name_for_errors}: duplicate C06 image IDs or file names")
    for a in doc["annotations"]:
        x, y, w, h = a.get("orig_bbox_512", a["bbox"])
        if full:
            corners = [x, y, x + w, y + h]
            if not (np.isfinite(corners).all() and 0 <= x < x + w <= 512 and 0 <= y < y + h <= 512):
                raise ValueError(f"{name_for_errors}: C06 full-image bbox must have positive area inside the 512 frame")
            if not np.allclose([x, y, w, h], a["bbox"], rtol=0, atol=1e-6):
                raise ValueError(f"{name_for_errors}: C06 full-image bbox disagrees with orig_bbox_512")
        e = out[name[a["image_id"]]]
        e["boxes"].append([x, y, x + w, y + h])
        e["subtypes"].append(a.get("tb_subtype"))
    for e in out.values():
        e["boxes"] = np.asarray(e["boxes"], float).reshape(-1, 4)
    return out
