"""P1-03: deterministic, synthetic mocks of the P1 contracts for ``TB_MOCK=1``.

``tbcore.paths.resolve_path`` redirects ``<rel_path>`` to ``mock/<rel_path>`` when
``TB_MOCK=1``, so the mocks use the contract paths under ``mock/``:

=====  ==========================================================  ==========================
C01    ``mock/data/splits/tbx11k_splits_v1.csv``                   every split, incl. sealed
C02    ``mock/data/splits/external_v1.csv``                        Shenzhen + Montgomery rows
C04    ``mock/data/processed/v1/manifest.parquet`` + ``img512/``   every C01 row except
                                                                   ``excluded_duplicate``
C05    ``mock/data/processed/v1/lung_roi.parquet`` + ``masks/``    open splits, 4 margins
C06    ``mock/data/boxes/v1/coco_{split}_full.json``               open splits, all boxes
C06    ``mock/data/boxes/v1/coco_{split}_m{margin:.2f}.json``      open splits, 4 margins
index  ``mock/data/releases/mock-r1.json`` + ``CURRENT``           every file above
=====  ==========================================================  ==========================

Everything here is synthetic: IDs start with ``mock_``, no value comes from TBX11K,
Shenzhen or Montgomery, and nothing here is evidence for any decision. Not mocked yet:
``outside_crop_v1.csv`` (no mock box lies fully outside its crop) and a CLAHE image variant
(no CLAHE arm approved).

Draft formats, illustrative only until approved:
- C04 follows the P1 draft schema (``p1_data.store.C04_DRAFT_SCHEMA``), with ``store_version``
  ``v1`` and v1 paths so that consumers can test against v1 locations.
- C06 follows the change request draft v2 (full-image files, ``visible_frac``,
  ``orig_bbox_512``, ``tb_subtype``) and the TA-21 subtype mapping draft.
- The release index follows the TA-34/35 draft v3. Its paths are relative to the data root
  (``mock/`` when ``TB_MOCK=1``).
- Crop boxes are half-open (TA-22). The margin expansion (floor/ceil, then clamp) and the
  margins themselves are illustrative; the D24 detector margin is not decided.

Regenerate with ``python -m p1_data.mocks [--out mock]``; ``tests/test_p1_mocks.py``
checks the committed files equal a fresh generation.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from p1_data import store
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
C04_PATH = "data/processed/v1/manifest.parquet"
RELEASE_ID = "mock-r1"
RELEASE_DIR = "data/releases"
RELEASE_PATH = f"{RELEASE_DIR}/{RELEASE_ID}.json"
CURRENT_PATH = f"{RELEASE_DIR}/CURRENT"
INDEX_FORMAT = "P1 release index, DRAFT TA-34/35 v3 (not approved)"


def c06_path(split: str, margin: float) -> str:
    return f"data/boxes/v1/coco_{split}_m{margin:.2f}.json"


def c06_full_path(split: str) -> str:
    return f"data/boxes/v1/coco_{split}_full.json"


def c04_image_path(image_id: str) -> str:
    return f"data/processed/v1/tbx11k/img512/{image_id}.png"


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


def _image(image_id: str, lesions: list[tuple[int, int, int, int]]) -> np.ndarray:
    """A smooth synthetic radiograph: vertical gradient, darker lungs, brighter lesions."""
    image = np.repeat(np.linspace(70, 150, SIZE, dtype=np.float32)[:, None], SIZE, axis=1)
    image[_mask(_lung_box(image_id)) > 0] -= 45
    for x0, y0, x1, y1 in lesions:
        image[y0:y1, x0:x1] += 60
    return np.clip(image, 0, 255).astype(np.uint8)


def c04_images() -> dict[str, np.ndarray]:
    """``image_id -> uint8[512, 512]`` for every C01 row that C04 holds."""
    n = {image_id: count for image_id, _split, _category, count in _OPEN_IMAGES}
    c01 = c01_frame()
    ids = c01.loc[c01["split"] != "excluded_duplicate", "image_id"]
    return {i: _image(i, _lesions(i, n.get(i, 0), _lung_box(i))) for i in ids}


def c04_frame(png_bytes: dict[str, bytes]) -> pd.DataFrame:
    """C04 draft-schema manifest for the PNGs in ``png_bytes`` (``image_id -> bytes``).

    The mock has no separate raw files, so ``src_sha256`` is the PNG hash."""
    rows = []
    for row in c01_frame().itertuples(index=False):
        if row.split == "excluded_duplicate":
            continue
        digest = hashlib.sha256(png_bytes[row.image_id]).hexdigest()
        rows.append({"image_id": row.image_id, "dataset": "tbx11k", "split": row.split,
                     "src_rel_path": row.rel_path, "src_sha256": digest, "src_format": "png",
                     "orig_h": SIZE, "orig_w": SIZE, "decode_status": "ok", "error_msg": "",
                     "phi_tags_removed": 0, "path_img512": c04_image_path(row.image_id),
                     "sha256_img512": digest, "store_version": "v1"})
    return store.conform(pd.DataFrame(rows))


def c06_full_documents() -> dict[str, dict]:
    """C06 change request draft v2, section 1.1: every original box of each open split."""
    docs: dict[str, dict] = {}
    for split in OPEN_SPLITS:
        doc = {"images": [], "annotations": [], "categories": [{"id": 1, "name": "tb_lesion"}]}
        for image_id, img_split, category, n in _OPEN_IMAGES:
            if img_split != split:
                continue
            coco_id = len(doc["images"]) + 1
            doc["images"].append({"id": coco_id, "file_name": image_id, "width": SIZE,
                                  "height": SIZE, "crop_box": [0, 0, SIZE, SIZE]})
            subtype = "active" if category == "active_tb" else "latent"
            for bx0, by0, bx1, by1 in _lesions(image_id, n, _lung_box(image_id)):
                box = [bx0, by0, bx1 - bx0, by1 - by0]
                doc["annotations"].append({
                    "id": len(doc["annotations"]) + 1, "image_id": coco_id, "category_id": 1,
                    "iscrowd": 0, "bbox": box, "area": box[2] * box[3], "tb_subtype": subtype,
                    "orig_bbox_512": list(box)})
        docs[c06_full_path(split)] = doc
    return docs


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
                    area = (c[2] - c[0]) * (c[3] - c[1])
                    doc["annotations"].append({
                        "id": ann_id, "image_id": coco_id, "category_id": 1, "iscrowd": 0,
                        "bbox": [c[0], c[1], c[2] - c[0], c[3] - c[1]], "area": area,
                        "tb_subtype": subtype, "orig_bbox_512": [bx0, by0, bx1 - bx0, by1 - by0],
                        "visible_frac": area / ((bx1 - bx0) * (by1 - by0))})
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


def _json_bytes(doc: object) -> bytes:
    return (json.dumps(doc, indent=1, sort_keys=True) + "\n").encode("utf-8")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _content_sha256(frame: pd.DataFrame, keys: list[str]) -> str:
    """Format-independent hash of a table: CSV sorted by ``keys``, LF line endings."""
    canonical = frame.sort_values(keys, kind="mergesort").to_csv(index=False, lineterminator="\n")
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def release_index(out: str | Path, c04_pixel_digest: str) -> dict:
    """The TA-34/35 draft v3 release index for the mocks under ``out``.

    File hashes are read from the files as written, so the index always describes the bytes
    next to it, whatever the PNG and Parquet library versions."""
    out = Path(out)
    sha = {rel: _sha256(out / rel) for rel in (C01_PATH, C02_PATH, C04_PATH, C05_PATH)}
    derived = {"value": "not_applicable", "built_from_c04": c04_pixel_digest}

    def entry(contract, path, *, rows, split=None, margin=None, built_from=(), boxes=None,
              pixel_digest=None, content_sha256=None):
        item = {"contract": contract, "path": path, "version": "v1", "split": split,
                "margin": margin, "rows": rows, "sha256": sha.get(path) or _sha256(out / path),
                "content_sha256": content_sha256, "pixel_digest": pixel_digest or derived,
                "built_from": [{"contract": c, "sha256": sha[p]} for c, p in built_from],
                "validation_report": None, "decisions": []}
        if boxes is not None:
            item["boxes"] = boxes
        return item

    c04 = pd.read_parquet(out / C04_PATH)
    c05 = pd.read_parquet(out / C05_PATH)
    entries = [
        entry("C01", C01_PATH, rows=len(c01_frame())),
        entry("C02", C02_PATH, rows=len(c02_frame()), pixel_digest={"value": "not_applicable"}),
        entry("C04", C04_PATH, rows=len(c04), built_from=[("C01", C01_PATH)],
              content_sha256=store.manifest_content_sha256(c04),
              pixel_digest={"value": c04_pixel_digest}),
        entry("C05", C05_PATH, rows=len(c05), built_from=[("C04", C04_PATH)],
              content_sha256=_content_sha256(c05, ["image_id", "margin"])),
    ]
    for split in OPEN_SPLITS:
        documents = [(c06_full_path(split), "full", [("C01", C01_PATH)])]
        documents += [(c06_path(split, m), m, [("C01", C01_PATH), ("C05", C05_PATH)]) for m in MARGINS]
        for path, margin, built_from in documents:
            doc = json.loads((out / path).read_text(encoding="utf-8"))
            entries.append(entry("C06", path, split=split, margin=margin, rows=len(doc["images"]),
                                 boxes=len(doc["annotations"]), built_from=built_from))
    return {
        "format": INDEX_FORMAT, "release_id": RELEASE_ID, "mock": True, "status": "provisional",
        "approved_by": [], "created_at": None, "git_sha": None, "p1_code_version": None,
        "paths_relative_to": "data root (TB_DATA_ROOT; mock/ when TB_MOCK=1)",
        "limitations": ["synthetic mock data; not evidence for any decision",
                        "draft formats: C04 schema, C06 change request v2, TA-34/35 v3"],
        "entries": entries,
    }


def generate(out: str | Path = "mock") -> list[str]:
    """Write every P1 mock under ``out``; return the relative paths written."""
    out = Path(out)
    files: dict[str, bytes] = {C01_PATH: _csv_bytes(c01_frame()), C02_PATH: _csv_bytes(c02_frame())}
    for path, doc in {**c06_documents(), **c06_full_documents()}.items():
        files[path] = _json_bytes(doc)
    for image_id, *_rest in _OPEN_IMAGES:
        files[f"{MASK_DIR}/{image_id}.png"] = _png_bytes(_mask(_lung_box(image_id)))
    images = c04_images()
    pngs = {image_id: _png_bytes(array) for image_id, array in images.items()}
    for image_id, data in pngs.items():
        files[c04_image_path(image_id)] = data
    for rel, data in files.items():
        atomic_write_bytes(out / rel, data)
    (out / C05_PATH).parent.mkdir(parents=True, exist_ok=True)
    c05_frame().to_parquet(out / C05_PATH, index=False)
    store.write_manifest(c04_frame(pngs), out / C04_PATH)
    digest = store.pixel_digest({i: store.pixel_sha256(a) for i, a in images.items()})
    atomic_write_bytes(out / RELEASE_PATH, _json_bytes(release_index(out, digest)))
    atomic_write_bytes(out / CURRENT_PATH, (RELEASE_ID + "\n").encode("ascii"))
    return sorted([*files, C05_PATH, C04_PATH, RELEASE_PATH, CURRENT_PATH])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Regenerate the synthetic P1 contract mocks.")
    parser.add_argument("--out", default="mock")
    args = parser.parse_args(argv)
    for rel in generate(args.out):
        print(rel)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
