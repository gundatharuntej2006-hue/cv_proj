"""C06 lesion-box validator (CCR-001, section 4), run before any C06 file is published.

Two file families, both in the 512 x 512 frame of C04:

- ``data/boxes/v1/coco_{split}_full.json``: every original box, uncropped (CCR-001 1.1).
- ``data/boxes/v1/coco_{split}_m{margin:.2f}.json``: boxes clipped to the C05 crop of one
  D24-approved margin and shifted into crop coordinates (CCR-001 1.2). Boxes that lie
  fully outside the crop are listed in ``outside_crop_v1.csv`` instead.

``validate_c06`` checks one document against C01 (and C05 for cropped files) and returns a
report. Its ``errors`` list is empty when the file is valid. ``check_c06`` raises instead, for
the validate-then-publish pattern. Nothing here reads images.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

SIZE = 512
FULL_FRAME = (0, 0, SIZE, SIZE)
CATEGORIES = [{"id": 1, "name": "tb_lesion"}]
SUBTYPES = ("active", "latent")
OUTSIDE_COLUMNS = ["image_id", "split", "margin", "orig_x", "orig_y", "orig_w", "orig_h",
                   "tb_subtype"]
FILE_PATTERN = re.compile(r"^coco_(?P<split>[a-z_]+)_(?:full|m(?P<margin>\d\.\d\d))\.json$")
TOL = 1e-6

__all__ = ["C06Report", "C06Invalid", "validate_c06", "check_c06", "validate_tree", "main"]


class C06Invalid(ValueError):
    """A C06 document failed validation; the message lists every error."""


@dataclass
class C06Report:
    split: str
    margin: float | None  # None = full-image file
    n_images: int = 0
    n_annotations: int = 0
    boxes_by_subtype: dict[str, int] = field(default_factory=dict)
    n_fallback: int = 0  # cropped files: images with the full-frame crop_box
    n_outside: int = 0  # cropped files: boxes listed in outside_crop_v1.csv
    errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    def summary(self) -> dict[str, object]:
        return {"split": self.split, "margin": "full" if self.margin is None else self.margin,
                "n_images": self.n_images, "n_annotations": self.n_annotations,
                "boxes_by_subtype": dict(self.boxes_by_subtype), "n_fallback": self.n_fallback,
                "n_outside": self.n_outside, "n_errors": len(self.errors)}


def _close(a: float, b: float) -> bool:
    return math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=TOL)


def _number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _margin_mask(frame: pd.DataFrame, margin: float) -> pd.Series:
    return frame["margin"].astype(float).sub(margin).abs().le(TOL)


def _box(value: object) -> list[float] | None:
    if isinstance(value, list) and len(value) == 4 and all(_number(v) for v in value):
        return [float(v) for v in value]
    return None


def _crop_box(value: object) -> tuple[int, int, int, int] | None:
    """A well-formed half-open crop box inside the 512 frame (TA-22), or None."""
    if not (isinstance(value, list) and len(value) == 4
            and all(isinstance(v, int) and not isinstance(v, bool) for v in value)):
        return None
    x0, y0, x1, y1 = value
    if not (0 <= x0 < x1 <= SIZE and 0 <= y0 < y1 <= SIZE):
        return None
    return (x0, y0, x1, y1)


def _positive_in_frame(box: list[float]) -> bool:
    return (box[2] > 0 and box[3] > 0 and box[0] >= -TOL and box[1] >= -TOL
            and box[0] + box[2] <= SIZE + TOL and box[1] + box[3] <= SIZE + TOL)


def _key(box: list[float], subtype: object) -> tuple:
    """One original box as a comparable key: coordinates to 1e-6, plus subtype."""
    return (*(round(float(v), 6) for v in box), subtype)


def _full_originals(full: dict) -> dict[str, Counter]:
    """Per file_name, the multiset of (box, subtype) in a full-image C06 document."""
    names = {img.get("id"): img.get("file_name") for img in full.get("images", [])
             if isinstance(img, dict)}
    originals: dict[str, Counter] = {}
    for ann in full.get("annotations", []):
        if not isinstance(ann, dict):
            continue
        box = _box(ann.get("bbox"))
        name = names.get(ann.get("image_id"))
        if box is not None and name is not None:
            originals.setdefault(name, Counter())[_key(box, ann.get("tb_subtype"))] += 1
    return originals


def _clip(orig: list[float], crop: tuple[int, int, int, int]) -> list[float] | None:
    """The original [x, y, w, h] box clipped to the half-open crop, in crop coordinates."""
    x0, y0, x1, y1 = crop
    cx0, cy0 = max(orig[0], x0), max(orig[1], y0)
    cx1, cy1 = min(orig[0] + orig[2], x1), min(orig[1] + orig[3], y1)
    if cx1 <= cx0 or cy1 <= cy0:
        return None
    return [cx0 - x0, cy0 - y0, cx1 - cx0, cy1 - cy0]


def _expected_images(c01: pd.DataFrame, split: str) -> pd.DataFrame:
    """CCR-001 1.1: the C01 rows of this split with tb_label 0 or 1."""
    rows = c01[c01["split"] == split]
    rows = rows[rows["tb_label"].astype(int).isin([0, 1])]
    return rows.set_index("image_id", drop=False)


def _c05_crops(c05: pd.DataFrame, margin: float) -> dict[str, tuple[tuple[int, int, int, int], bool]]:
    rows = c05[_margin_mask(c05, margin)]
    crops = {}
    for row in rows.itertuples(index=False):
        crops[row.image_id] = ((int(row.crop_x0), int(row.crop_y0), int(row.crop_x1),
                                int(row.crop_y1)), bool(row.fallback_full))
    return crops


def validate_c06(doc: dict, *, split: str, c01: pd.DataFrame, margin: float | None = None,
                 c05: pd.DataFrame | None = None, outside: pd.DataFrame | None = None,
                 full: dict | None = None) -> C06Report:
    """Validate one C06 document. ``margin=None`` means the full-image file.

    Cropped files need ``c05`` and ``full``, the full-image document of the same split: the
    kept boxes (by ``orig_bbox_512``) plus the outside-crop boxes must reproduce its originals
    per image, in coordinates, subtype and multiplicity. ``outside`` is
    ``outside_crop_v1.csv`` (all splits and margins; only this split and margin are used);
    leave it ``None`` when the file does not exist yet, which means no box is outside its crop.
    """
    report = C06Report(split=split, margin=margin)
    err = report.errors.append
    if margin is not None and c05 is None:
        raise ValueError("a cropped C06 file needs C05 to check crop_box")
    if margin is not None and full is None:
        raise ValueError("a cropped C06 file needs the full-image file of its split to check "
                         "the original boxes")

    if not isinstance(doc, dict) or not {"images", "annotations", "categories"} <= set(doc):
        err("document is not a COCO object with images, annotations and categories")
        return report
    if doc["categories"] != CATEGORIES:
        err(f"categories must be {CATEGORIES}")
    if not isinstance(doc["images"], list) or not isinstance(doc["annotations"], list):
        err("images and annotations must be lists")
        return report

    expected = _expected_images(c01, split)
    crops = _c05_crops(c05, margin) if margin is not None else {}

    # Images: one per expected C01 row, file_name = image_id, frame and crop_box.
    by_coco_id: dict[object, dict] = {}
    valid_crops: dict[object, tuple[int, int, int, int]] = {}  # coco image id -> checked crop_box
    seen_names: set[str] = set()
    for image in doc["images"]:
        if not isinstance(image, dict):
            err(f"image entry {image!r} is not an object")
            continue
        name, coco_id = image.get("file_name"), image.get("id")
        if coco_id in by_coco_id:
            err(f"duplicate image id {coco_id!r}")
        by_coco_id[coco_id] = image
        if name in seen_names:
            err(f"{name}: listed twice")
        seen_names.add(name)
        if name not in expected.index:
            err(f"{name}: not a C01 image of split {split!r} with tb_label 0 or 1")
            continue
        crop = _crop_box(image.get("crop_box"))
        if crop is None:
            err(f"{name}: crop_box {image.get('crop_box')!r} must be four integers "
                f"[x0, y0, x1, y1] with 0 <= x0 < x1 <= {SIZE} and 0 <= y0 < y1 <= {SIZE} "
                "(TA-22); its boxes are not checked against it")
            continue
        valid_crops[coco_id] = crop
        x0, y0, x1, y1 = crop
        if margin is None:
            if tuple(crop) != FULL_FRAME:
                err(f"{name}: full-image file must have crop_box {list(FULL_FRAME)}")
        else:
            c05_crop = crops.get(name)
            if c05_crop is None:
                err(f"{name}: no C05 row for margin {margin:.2f}")
            elif crop != c05_crop[0]:
                err(f"{name}: crop_box {list(crop)} differs from C05 {list(c05_crop[0])}")
            elif c05_crop[1]:
                report.n_fallback += 1
        if image.get("width") != x1 - x0 or image.get("height") != y1 - y0:
            err(f"{name}: width/height must equal the crop_box size ({x1 - x0} x {y1 - y0})")
    for name in sorted(set(expected.index) - seen_names):
        err(f"{name}: C01 image of split {split!r} missing from the file")
    report.n_images = len(doc["images"])

    # Outside-crop boxes for this file.
    outside_rows: dict[str, list[tuple]] = {}
    if margin is not None and outside is not None and len(outside):
        missing = set(OUTSIDE_COLUMNS) - set(outside.columns)
        if missing:
            err(f"outside_crop_v1.csv lacks columns {sorted(missing)}")
        else:
            mine = outside[(outside["split"] == split) & _margin_mask(outside, margin)]
            for row in mine.itertuples(index=False):
                # Each row is checked first; only valid rows count toward the C01 totals.
                where = f"outside_crop_v1.csv: {row.image_id}"
                try:
                    box = [float(row.orig_x), float(row.orig_y), float(row.orig_w),
                           float(row.orig_h)]
                except (TypeError, ValueError):
                    box = None
                crop = crops.get(row.image_id)
                if row.image_id not in expected.index:
                    err(f"{where} is not an image of split {split!r}; row not counted")
                elif (box is None or not all(math.isfinite(v) for v in box)
                      or not _positive_in_frame(box)):
                    err(f"{where}: box {box} is not a positive box inside [0, {SIZE}]; "
                        "row not counted")
                elif row.tb_subtype not in SUBTYPES:
                    err(f"{where}: tb_subtype {row.tb_subtype!r}; row not counted")
                elif crop is None:
                    err(f"{where}: no C05 crop for margin {margin:.2f}; row not counted")
                elif _clip(box, crop[0]) is not None:
                    err(f"{where}: box {box} overlaps the crop; row not counted")
                else:
                    outside_rows.setdefault(row.image_id, []).append(_key(box, row.tb_subtype))
                    report.n_outside += 1

    # Annotations.
    counts: dict[str, int] = {}
    kept_originals: dict[str, Counter] = {}
    subtypes: dict[str, int] = {s: 0 for s in SUBTYPES}
    ann_ids: set[object] = set()
    for ann in doc["annotations"]:
        if not isinstance(ann, dict):
            err(f"annotation entry {ann!r} is not an object")
            continue
        ann_id = ann.get("id")
        if ann_id in ann_ids:
            err(f"duplicate annotation id {ann_id!r}")
        ann_ids.add(ann_id)
        image = by_coco_id.get(ann.get("image_id"))
        if image is None:
            err(f"annotation {ann_id!r}: image_id {ann.get('image_id')!r} is not in images")
            continue
        name = image.get("file_name")
        where = f"{name} annotation {ann_id!r}"
        counts[name] = counts.get(name, 0) + 1
        if ann.get("category_id") != 1 or ann.get("iscrowd") != 0:
            err(f"{where}: category_id must be 1 and iscrowd 0")
        subtype = ann.get("tb_subtype")
        if subtype not in SUBTYPES:
            err(f"{where}: tb_subtype {subtype!r} is not one of {SUBTYPES} (TA-21)")
        else:
            subtypes[subtype] += 1
            if name in expected.index and expected.at[name, "category"] == "latent_tb" \
                    and subtype != "latent":
                err(f"{where}: a latent_tb image has an {subtype!r} box")
        bbox, orig = _box(ann.get("bbox")), _box(ann.get("orig_bbox_512"))
        if bbox is None or orig is None:
            err(f"{where}: bbox and orig_bbox_512 must be four finite numbers")
            continue
        if bbox[2] <= 0 or bbox[3] <= 0:
            err(f"{where}: bbox has no positive area")
        if not _number(ann.get("area")) or not _close(ann["area"], bbox[2] * bbox[3]):
            err(f"{where}: area must equal w x h of bbox")
        kept_originals.setdefault(name, Counter())[_key(orig, subtype)] += 1
        orig_ok = _positive_in_frame(orig)
        if not orig_ok:
            err(f"{where}: orig_bbox_512 {orig} is not a positive box inside [0, {SIZE}]")
        crop = valid_crops.get(ann.get("image_id"))
        if crop is None:
            continue  # the image's crop_box error is already reported
        width, height = crop[2] - crop[0], crop[3] - crop[1]
        if (bbox[0] < -TOL or bbox[1] < -TOL or bbox[0] + bbox[2] > width + TOL
                or bbox[1] + bbox[3] > height + TOL):
            err(f"{where}: bbox {bbox} leaves the {width} x {height} frame")
        if margin is None:
            if any(not _close(a, b) for a, b in zip(bbox, orig)):
                err(f"{where}: in the full-image file orig_bbox_512 must equal bbox")
        elif orig_ok:
            expected_box = _clip(orig, crop)
            if expected_box is None or any(not _close(a, b) for a, b in zip(bbox, expected_box)):
                err(f"{where}: bbox {bbox} is not orig_bbox_512 clipped to crop_box and shifted")
            frac = ann.get("visible_frac")
            if not _number(frac) or not 0 < frac <= 1 + TOL \
                    or not _close(frac, bbox[2] * bbox[3] / (orig[2] * orig[3])):
                err(f"{where}: visible_frac must be the clipped share of the original box (0, 1]")
    report.n_annotations = len(doc["annotations"])
    report.boxes_by_subtype = subtypes

    # Box counts per image against C01: kept + outside = n_boxes; has_boxes agrees.
    for name, row in expected.iterrows():
        kept = counts.get(name, 0)
        total = kept + len(outside_rows.get(name, []))
        if total != int(row["n_boxes"]):
            err(f"{name}: {kept} kept + {total - kept} outside boxes != C01 n_boxes {int(row['n_boxes'])}")
        if bool(row["has_boxes"]) != (int(row["n_boxes"]) > 0):
            err(f"{name}: C01 has_boxes disagrees with n_boxes")

    # Cropped files: kept + outside boxes reproduce the full-image originals exactly.
    if margin is not None:
        originals = _full_originals(full)
        for name in expected.index:
            have = kept_originals.get(name, Counter()) + Counter(outside_rows.get(name, []))
            want = originals.get(name, Counter())
            if have != want:
                missing = sum((want - have).values())
                extra = sum((have - want).values())
                err(f"{name}: kept + outside boxes do not match the full-image originals "
                    f"({missing} original box(es) missing, {extra} unmatched or repeated; "
                    "coordinates, subtype and multiplicity are compared)")
    return report


def check_c06(doc: dict, **kwargs) -> C06Report:
    """``validate_c06`` that raises ``C06Invalid`` listing every error."""
    report = validate_c06(doc, **kwargs)
    if report.errors:
        raise C06Invalid(f"C06 {report.split} {report.summary()['margin']}: "
                         + "; ".join(report.errors))
    return report


def _read_c01(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"image_id": str, "split": str, "category": str},
                       keep_default_na=False)


def validate_tree(root: str | Path, *, c01: str = "data/splits/tbx11k_splits_v1.csv",
                  c05: str = "data/processed/v1/lung_roi.parquet",
                  boxes: str = "data/boxes/v1") -> list[C06Report]:
    """Validate every ``coco_*.json`` under ``root/boxes`` against C01 and C05 in ``root``."""
    root = Path(root)
    c01_frame = _read_c01(root / c01)
    c05_frame = pd.read_parquet(root / c05) if (root / c05).exists() else None
    outside_path = root / boxes / "outside_crop_v1.csv"
    outside = pd.read_csv(outside_path, dtype={"image_id": str}) if outside_path.exists() else None
    paths = sorted((root / boxes).glob("coco_*.json"))
    parsed = []
    for path in paths:
        match = FILE_PATTERN.match(path.name)
        if match is None:
            raise ValueError(f"unexpected C06 file name: {path.name}")
        parsed.append((path, match["split"], float(match["margin"]) if match["margin"] else None))
    fulls = {split: json.loads(path.read_text(encoding="utf-8"))
             for path, split, margin in parsed if margin is None}
    reports = []
    for path, split, margin in parsed:
        doc = json.loads(path.read_text(encoding="utf-8"))
        if margin is not None and split not in fulls:
            report = C06Report(split=split, margin=margin)
            report.errors.append(f"no coco_{split}_full.json beside {path.name}: the original "
                                 "boxes cannot be checked (CCR-001 1.1 requires the full file)")
            reports.append(report)
            continue
        reports.append(validate_c06(doc, split=split, c01=c01_frame, margin=margin,
                                    c05=c05_frame, outside=outside, full=fulls.get(split)))
    return reports


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate C06 box files (CCR-001 section 4).")
    parser.add_argument("root", help="data root containing data/splits, data/processed, data/boxes")
    args = parser.parse_args(argv)
    reports = validate_tree(args.root)
    for report in reports:
        print(json.dumps(report.summary()))
        for error in report.errors:
            print(f"  ERROR {error}")
    if not reports:
        print("no C06 files found")
        return 1
    return 0 if all(r.ok for r in reports) else 1


if __name__ == "__main__":
    raise SystemExit(main())
