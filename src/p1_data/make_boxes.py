"""P1-10: build the C06 lesion-box files (CCR-001) from the TBX11K annotations, validated first.

    python -m p1_data.make_boxes --raw-root <TBX11K dir> --c01 data/splits/tbx11k_splits_v1.csv \
        --c04 data/processed/v1/manifest.parquet [--splits train development] \
        [--c05 data/processed/v1/lung_roi.parquet --margins 0.10] [--data-root .] [--force]

Full-image files ``data/boxes/v1/coco_{split}_full.json`` (CCR-001 1.1): one image per C01 row of
the split with ``tb_label`` 0 or 1, ``file_name`` = ``image_id``, every original box. Boxes come
from the official ``annotations/json/TBX11K_{train,val}.json``; each corner is scaled to the C04
frame with the image's decoded size (``x * 512 / orig_w``), clipped to ``[0, 512]``, and ``w``,
``h``, ``area`` are recomputed. Category 1 is ``active``, 2 is ``latent``; category 3, a box with
no area after clipping, an annotation size that differs from the decoded image, or an image
missing from C04 stops the build (no silent mapping).

With ``--c05``, cropped files ``coco_{split}_m{margin:.2f}.json`` (CCR-001 1.2): the C05 crop for
that margin (fallback rows: the full frame), each box clipped to the crop and shifted into crop
coordinates, ``visible_frac`` = clipped / original area. Boxes fully outside the crop go to
``outside_crop_v1.csv`` (CCR-001 columns), and ``outside_crop_v1_counts.csv`` gives per split and
margin the total, fully outside, clipped and "too small after clipping" counts (shorter side below
``--min-box-px`` in 512-frame pixels; descriptive only, the boxes are kept: TA-23 option a).

Only open splits are built; ``internal_test`` and ``challenge_test`` are refused. The one exception is
``sealed_full_document``: the sealed runner (``p3_ops.sealed_run``) calls it for ``internal_test``
inside the live scope of the single P4 gate token it has claimed, and it refuses outside that scope. It
returns the validated document and writes nothing. Every document is
checked with ``p1_data.boxes.check_c06`` before any file is written; an existing file with
different content is replaced only with ``--force``. The report has counts and hashes, no IDs.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from p1_data.artifacts import ArtifactConflict, atomic_write_text, environment, failed_report_path, publish_bytes, say
from p1_data.boxes import CATEGORIES, FULL_FRAME, OUTSIDE_COLUMNS, SIZE, C06Invalid, _clip, check_c06
from p1_data.store import conform, file_sha256

OPEN_SPLITS = ("train", "development", "calibration")
DEFAULT_SPLITS = ("train", "development")
SUBTYPE = {1: "active", 2: "latent"}  # TA-21; category 3 (PulmonaryTuberculosis) is refused
BOX_DIR = "data/boxes/v1"
OUTSIDE_PATH = f"{BOX_DIR}/outside_crop_v1.csv"
COUNTS_PATH = f"{BOX_DIR}/outside_crop_v1_counts.csv"
COUNT_COLUMNS = ["split", "margin", "n_boxes_total", "n_fully_outside", "n_clipped", "n_too_small", "min_box_px"]


class BoxBuildError(ValueError):
    """The annotations, C01 or C04 do not allow a faithful C06 file."""


def full_path(split: str) -> str:
    return f"{BOX_DIR}/coco_{split}_full.json"


def crop_path(split: str, margin: float) -> str:
    return f"{BOX_DIR}/coco_{split}_m{margin:.2f}.json"


def json_bytes(doc: dict) -> bytes:
    return (json.dumps(doc, indent=1, sort_keys=True) + "\n").encode("utf-8")


def read_tbx11k_boxes(raw_root: str | Path, officials: tuple[str, ...] = ("train", "val")
                      ) -> tuple[dict[str, list[dict]], dict[str, tuple[int, int]]]:
    """``image_id -> [{"id", "category_id", "bbox"}]`` and ``image_id -> (width, height)`` from the
    official COCO files named in ``officials`` (``image_id`` = file stem, as in C01).

    The official val file also holds the sealed splits' boxes, so callers that need only some splits
    pass just the official files those splits come from (see ``officials_for``)."""
    unknown = set(officials) - {"train", "val"}
    if unknown or not officials:
        raise BoxBuildError(f"officials must be a non-empty subset of train and val, got {sorted(officials)}")
    boxes: dict[str, list[dict]] = {}
    sizes: dict[str, tuple[int, int]] = {}
    for official in officials:
        coco = json.loads((Path(raw_root) / "annotations" / "json" / f"TBX11K_{official}.json")
                          .read_text(encoding="utf-8"))
        names = {}
        for image in coco["images"]:
            image_id = Path(image["file_name"]).stem
            if image_id in sizes:
                raise BoxBuildError("an image file stem appears twice in the TBX11K annotations")
            names[image["id"]] = image_id
            sizes[image_id] = (int(image["width"]), int(image["height"]))
        for ann in coco["annotations"]:
            boxes.setdefault(names[ann["image_id"]], []).append(
                {"id": ann["id"], "category_id": int(ann["category_id"]), "bbox": [float(v) for v in ann["bbox"]]})
    return boxes, sizes


def officials_for(c01: pd.DataFrame, splits: tuple[str, ...]) -> tuple[str, ...]:
    """The official TBX11K annotation files the C01 rows of ``splits`` come from, in a fixed order.

    In C01 v1, train and development come only from official train, so building them never opens
    the val file that holds the internal_test boxes."""
    official = set(c01.loc[c01["split"].isin(splits), "official_split"].astype(str))
    unknown = official - {"train", "val"}
    if unknown:
        raise BoxBuildError(f"C01 rows of {list(splits)} have official_split outside train/val: {sorted(unknown)}")
    if not official:
        raise BoxBuildError(f"C01 has no rows for {list(splits)}")
    return tuple(o for o in ("train", "val") if o in official)


def _refuse_sealed(split: str) -> None:
    if split not in OPEN_SPLITS:
        raise BoxBuildError(f"refusing split {split!r}: C06 is built here for open splits only {OPEN_SPLITS}")


def full_document(split: str, c01: pd.DataFrame, c04: pd.DataFrame, boxes: dict[str, list[dict]],
                  sizes: dict[str, tuple[int, int]]) -> dict:
    """CCR-001 1.1 full-image document for one open split."""
    _refuse_sealed(split)
    return _full_document(split, c01, c04, boxes, sizes)


SEALED_BUILD_SPLITS = ("internal_test",)


def _require_claimed_token(split: str, token_dir: str | Path, token: dict) -> None:
    """Refuse unless this code runs inside the live sealed scope for ``split`` and the P4 token is
    audited and already claimed by ``token``'s holder. A claim on disk alone is not enough: once the
    scope exits (the run ended or failed), the builder refuses."""
    from p3_ops._tbcore_adapter import in_sealed_scope
    from tbcore.guard import require_gate_audit_line

    if not in_sealed_scope("tbx11k", split):
        raise PermissionError(f"the {split} boxes are built only inside the live sealed-run scope")

    token_file = Path(token_dir) / f"token_{split}.json"
    claim_file = token_file.with_name(token_file.name + ".consumed")
    try:
        on_disk = json.loads(token_file.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise PermissionError(f"no readable gate token for {split}") from exc
    if (on_disk.get("split") != split or token.get("split") != split
            or not on_disk.get("token_id") or on_disk.get("token_id") != token.get("token_id")):
        raise PermissionError(f"the gate token does not match the claimed {split} token")
    if on_disk.get("consumed") is not True or token.get("consumed") is not True or not claim_file.is_file():
        raise PermissionError(f"the {split} gate token has not been claimed; claim it before reading annotations")
    require_gate_audit_line(Path(token_dir), on_disk, split)


def sealed_full_document(split: str, *, raw_root: str | Path, c01: pd.DataFrame, c04: pd.DataFrame,
                         token_dir: str | Path, token: dict) -> dict:
    """Build and validate the CCR-001 1.1 full-image document of a sealed split, inside a sealed run.

    Only ``internal_test``, only inside the live ``p3_ops`` sealed scope for it, and only after its
    single-use P4 token has been claimed (claim file present, token marked consumed, matching gate
    audit line). The token is checked before any
    annotation file is opened. Returns the document checked with ``check_c06``; writes nothing."""
    if split not in SEALED_BUILD_SPLITS:
        raise BoxBuildError(f"refusing split {split!r}: the in-run build is for {SEALED_BUILD_SPLITS} only")
    _require_claimed_token(split, token_dir, token)
    boxes, sizes = read_tbx11k_boxes(raw_root, officials_for(c01, (split,)))
    doc = _full_document(split, c01, c04, boxes, sizes)
    check_c06(doc, split=split, c01=c01)
    return doc


def _full_document(split: str, c01: pd.DataFrame, c04: pd.DataFrame, boxes: dict[str, list[dict]],
                   sizes: dict[str, tuple[int, int]]) -> dict:
    rows = c01[(c01.split == split) & c01.tb_label.astype(int).isin([0, 1])].sort_values("image_id")
    decoded = conform(c04).set_index("image_id")
    doc: dict = {"images": [], "annotations": [], "categories": CATEGORIES}
    problems: dict[str, int] = {}

    def problem(kind: str) -> None:
        problems[kind] = problems.get(kind, 0) + 1

    for image_id in rows.image_id.astype(str):
        if image_id not in decoded.index or decoded.at[image_id, "decode_status"] != "ok":
            problem("image not decoded in C04")
            continue
        orig_w, orig_h = int(decoded.at[image_id, "orig_w"]), int(decoded.at[image_id, "orig_h"])
        if image_id in sizes and sizes[image_id] != (orig_w, orig_h):
            problem("annotation image size differs from the decoded image")
            continue
        coco_id = len(doc["images"]) + 1
        doc["images"].append({"id": coco_id, "file_name": image_id, "width": SIZE, "height": SIZE,
                              "crop_box": list(FULL_FRAME)})
        for ann in sorted(boxes.get(image_id, []), key=lambda a: a["id"]):
            if ann["category_id"] not in SUBTYPE:
                problem(f"box category {ann['category_id']} has no subtype (TA-21)")
                continue
            x, y, w, h = ann["bbox"]
            x0, x1 = (min(max(v * SIZE / orig_w, 0.0), SIZE) for v in (x, x + w))
            y0, y1 = (min(max(v * SIZE / orig_h, 0.0), SIZE) for v in (y, y + h))
            if x1 <= x0 or y1 <= y0:
                problem("box has no area after scaling and clipping")
                continue
            box = [x0, y0, x1 - x0, y1 - y0]
            doc["annotations"].append({"id": len(doc["annotations"]) + 1, "image_id": coco_id, "category_id": 1,
                                       "iscrowd": 0, "bbox": box, "area": box[2] * box[3],
                                       "tb_subtype": SUBTYPE[ann["category_id"]], "orig_bbox_512": list(box)})
    if problems:
        raise BoxBuildError(f"C06 {split} full: " + "; ".join(f"{k}: {v}" for k, v in sorted(problems.items())))
    return doc


def cropped_document(full: dict, split: str, c05: pd.DataFrame, margin: float, *,
                     min_box_px: float) -> tuple[dict, list[dict], dict[str, object]]:
    """CCR-001 1.2 cropped document; returns (document, outside rows, counts)."""
    _refuse_sealed(split)
    rows = c05[(c05.margin.astype(float) - margin).abs() <= 1e-6]
    crops = {str(r.image_id): (int(r.crop_x0), int(r.crop_y0), int(r.crop_x1), int(r.crop_y1))
             for r in rows.itertuples(index=False)}
    names = {img["id"]: img["file_name"] for img in full["images"]}
    doc: dict = {"images": [], "annotations": [], "categories": CATEGORIES}
    new_id: dict[int, int] = {}
    missing = 0
    for image in full["images"]:
        crop = crops.get(image["file_name"])
        if crop is None:
            missing += 1
            continue
        new_id[image["id"]] = len(doc["images"]) + 1
        doc["images"].append({"id": new_id[image["id"]], "file_name": image["file_name"],
                              "width": crop[2] - crop[0], "height": crop[3] - crop[1], "crop_box": list(crop)})
    if missing:
        raise BoxBuildError(f"C06 {split} m{margin:.2f}: {missing} image(s) have no C05 row for this margin")
    outside: list[dict] = []
    counts = {"split": split, "margin": margin, "n_boxes_total": 0, "n_fully_outside": 0, "n_clipped": 0,
              "n_too_small": 0, "min_box_px": min_box_px}
    for ann in full["annotations"]:
        name = names[ann["image_id"]]
        orig = ann["orig_bbox_512"]
        counts["n_boxes_total"] += 1
        clipped = _clip(orig, crops[name])
        if clipped is None:
            counts["n_fully_outside"] += 1
            outside.append({"image_id": name, "split": split, "margin": margin, "orig_x": orig[0], "orig_y": orig[1],
                            "orig_w": orig[2], "orig_h": orig[3], "tb_subtype": ann["tb_subtype"]})
            continue
        area = clipped[2] * clipped[3]
        visible = area / (orig[2] * orig[3])
        counts["n_clipped"] += int(visible < 1)
        counts["n_too_small"] += int(min(clipped[2], clipped[3]) < min_box_px)
        doc["annotations"].append({"id": len(doc["annotations"]) + 1, "image_id": new_id[ann["image_id"]],
                                   "category_id": 1, "iscrowd": 0, "bbox": clipped, "area": area,
                                   "tb_subtype": ann["tb_subtype"], "orig_bbox_512": list(orig),
                                   "visible_frac": visible})
    return doc, outside, counts


def build_all(*, raw_root: Path, c01: pd.DataFrame, c04: pd.DataFrame, splits: tuple[str, ...],
              c05: pd.DataFrame | None = None, margins: tuple[float, ...] = (),
              min_box_px: float = 2.0) -> tuple[dict[str, bytes], list[dict], list[dict]]:
    """Build and validate every file; return (path -> bytes, per-file summaries, outside counts).

    Raises ``BoxBuildError`` or ``C06Invalid``; nothing is written here."""
    for split in splits:
        _refuse_sealed(split)
    boxes, sizes = read_tbx11k_boxes(raw_root, officials_for(c01, splits))
    files: dict[str, bytes] = {}
    summaries, counts = [], []
    fulls = {}
    for split in splits:
        doc = full_document(split, c01, c04, boxes, sizes)
        summaries.append({"path": full_path(split), **check_c06(doc, split=split, c01=c01).summary()})
        fulls[split] = doc
        files[full_path(split)] = json_bytes(doc)
    if c05 is not None and margins:
        cropped, outside = {}, []
        for split in splits:
            for margin in margins:
                doc, rows, count = cropped_document(fulls[split], split, c05, margin, min_box_px=min_box_px)
                cropped[(split, margin)] = doc
                outside += rows
                counts.append(count)
        outside_frame = pd.DataFrame(outside, columns=OUTSIDE_COLUMNS)
        for (split, margin), doc in cropped.items():
            report = check_c06(doc, split=split, c01=c01, margin=margin, c05=c05, outside=outside_frame,
                               full=fulls[split])
            summaries.append({"path": crop_path(split, margin), **report.summary()})
            files[crop_path(split, margin)] = json_bytes(doc)
        files[OUTSIDE_PATH] = outside_frame.to_csv(index=False, lineterminator="\n").encode("utf-8")
        files[COUNTS_PATH] = pd.DataFrame(counts, columns=COUNT_COLUMNS).to_csv(
            index=False, lineterminator="\n").encode("utf-8")
    return files, summaries, counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-root", type=Path, required=True, help="TBX11K root (contains annotations/json/)")
    parser.add_argument("--data-root", type=Path, default=Path("."))
    parser.add_argument("--c01", type=Path, default=Path("data/splits/tbx11k_splits_v1.csv"))
    parser.add_argument("--c04", type=Path, default=Path("data/processed/v1/manifest.parquet"))
    parser.add_argument("--splits", nargs="+", default=list(DEFAULT_SPLITS))
    parser.add_argument("--c05", type=Path, help="lung_roi.parquet; adds the cropped files for --margins")
    parser.add_argument("--margins", type=float, nargs="+", default=[0.10])
    parser.add_argument("--min-box-px", type=float, default=2.0,
                        help="'too small after clipping' threshold for the counts file (boxes are kept)")
    parser.add_argument("--report", type=Path, default=Path("artifacts/p1/c06_v1_build.json"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    root = args.data_root.resolve()
    report_path = root / args.report
    inputs = {name: {"path": path.as_posix(), "sha256": file_sha256(root / path)}
              for name, path in (("c01", args.c01), ("c04", args.c04), ("c05", args.c05)) if path is not None}
    report: dict[str, object] = {
        "contract": "C06", "ccr": "CCR-001 (approved 2026-12-05)",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "inputs": inputs,
        "splits": list(args.splits), "margins": list(args.margins) if args.c05 else [],
        "reproducibility": environment(),
    }
    try:
        from p1_data.boxes import _read_c01
        c01 = _read_c01(root / args.c01)
        c04 = pd.read_parquet(root / args.c04)
        c05 = pd.read_parquet(root / args.c05) if args.c05 else None
        files, summaries, counts = build_all(raw_root=args.raw_root, c01=c01, c04=c04, splits=tuple(args.splits),
                                             c05=c05, margins=tuple(args.margins), min_box_px=args.min_box_px)
    except (BoxBuildError, C06Invalid, OSError, ValueError, KeyError) as exc:
        message = str(exc)
        if isinstance(exc, C06Invalid):  # its error list names images: keep the file and the count only
            head, _, errors = message.partition(": ")
            message = f"{head}: {len(errors.split('; '))} validation error(s)"
        report["error"] = f"{type(exc).__name__}: {message}"
        report["publish"] = "not published"
        atomic_write_text(failed_report_path(report_path), json.dumps(report, indent=2, default=str) + "\n")
        say(f"C06 not built: {type(exc).__name__}", stream=sys.stderr)
        return 1
    if not args.force:  # refuse before writing anything
        conflicts = [rel for rel, data in files.items() if (root / rel).exists() and (root / rel).read_bytes() != data]
        if conflicts:
            say(f"{len(conflicts)} C06 file(s) exist with different content; nothing written (pass --force)",
                stream=sys.stderr)
            return 2
    try:
        published = {rel: publish_bytes(root / rel, data, force=args.force) for rel, data in files.items()}
    except ArtifactConflict as exc:
        say(str(exc), stream=sys.stderr)
        return 2
    report.update({"files": [{**s, "sha256": file_sha256(root / s["path"])} for s in summaries],
                   "outside_counts": counts, "publish": published, "all_pass": True})
    atomic_write_text(report_path, json.dumps(report, indent=2, default=str) + "\n")
    for item in summaries:
        say(json.dumps(item))
    return 0


if __name__ == "__main__":
    sys.exit(main())
