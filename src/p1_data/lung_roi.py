"""P1-09 / P1-10: the C05 lung ROI table from the P1-08 lung masks.

    python -m p1_data.lung_roi --masks data/processed/v0/lung_masks.parquet \
        --masks-report artifacts/p1/c05_masks_v0_validation.json \
        --c04 data/processed/v1/manifest.parquet [--mask-c04 data/processed/v0/manifest.parquet] \
        --sanity <thresholds.json> [--margins 0.10] [--splits train development] [--version v1] [--force]

Inputs, all checked before anything is computed:

* the mask manifest and mask PNGs written by ``p1_data.make_masks`` (PSPNet, or a stub in tests),
  and its validation report: it must have passed, must not be a ``--limit`` run, and must name this
  mask manifest's content hash and the content hash of the C04 manifest the masks were made from
  (``--mask-c04``; default: ``--c04`` itself);
* the C04 manifest the ROI table is for (C04 v1). Every image in scope must have the same PNG hash
  in the mask-source C04, so masks made on the v0 store are reused for v1 only where the pixels are
  identical;
* the sanity thresholds (D03). They are not decided, so there are no defaults: ``--sanity`` is a
  JSON object with exactly ``area_min``, ``area_max``, ``min_components``, ``min_box_frac`` and
  ``max_edges``. Its path and SHA-256 are recorded.

Rules. Each failed rule adds a reason (``fail_reasons``, pipe-separated, in this order):
``area`` (lung area fraction outside ``[area_min, area_max]``), ``components`` (fewer than
``min_components`` 8-connected components of at least 2,622 px), ``bbox_size`` (tight lung box
narrower or shorter than ``min_box_frac`` x 512), ``truncated`` (the mask touches more than
``max_edges`` image borders). A failed image falls back to the full frame: every margin row has
``fallback_full = True`` and crop ``[0, 0, 512, 512]``. Otherwise the crop is ``crop_for_margin``.

Outputs (validation-first; existing files with different content are replaced only with
``--force``): ``data/processed/<version>/lung_roi.parquet`` (one row per image and margin, the
work-plan C05 columns), ``seg_failure.csv`` beside it (one row per failed image), and a report with
counts only. Images in scope are the C04 ``ok`` rows of ``--splits``; sealed splits are refused.
Nothing here decodes an X-ray; only the mask PNG bytes are hashed.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from p1_data.artifacts import ArtifactConflict, atomic_write_text, environment, failed_report_path, publish_bytes, say
from p1_data.store import conform, file_sha256, manifest_content_sha256

SIZE = 512
FULL_FRAME = (0, 0, SIZE, SIZE)
OPEN_SPLITS = ("train", "development", "calibration")
DEFAULT_SPLITS = ("train", "development")
DEFAULT_MARGINS = (0.10,)
SANITY_KEYS = ("area_min", "area_max", "min_components", "min_box_frac", "max_edges")
REASONS = ("area", "components", "bbox_size", "truncated")
GEOMETRY = ("crop_for_margin: expand the tight lung box by margin x its width (x) and height (y) on each "
            "side, floor the start, ceil the end, clamp to [0, 512]; half-open (TA-22). Fallback: "
            "[0, 0, 512, 512] for every margin when the sanity check fails")
# The work plan's C05 columns (``mocks.C05_COLUMNS``) and dtypes.
C05_SCHEMA = {
    "image_id": "string", "mask_path": "string", "lung_area_frac": "float32", "n_components": "int8",
    "lung_x0": "int16", "lung_y0": "int16", "lung_x1": "int16", "lung_y1": "int16", "sanity_pass": "bool",
    "fail_reasons": "string", "margin": "float32", "crop_x0": "int16", "crop_y0": "int16",
    "crop_x1": "int16", "crop_y1": "int16", "fallback_full": "bool",
}
C05_COLUMNS = list(C05_SCHEMA)
FAILURE_COLUMNS = ["image_id", "split", "fail_reasons", "lung_area_frac", "n_components", "lung_box_w",
                   "lung_box_h", "edges_touched"]


class RoiInputError(ValueError):
    """An input does not match what the ROI table must be built from."""


def crop_for_margin(lung: tuple[int, int, int, int], margin: float) -> tuple[int, int, int, int]:
    """P1 crop geometry (TA-22 half-open): expand by ``margin`` of the lung box size on each side,
    floor the start, ceil the end, clamp to the frame. The detector margin itself is D24's."""
    x0, y0, x1, y1 = lung
    mx, my = margin * (x1 - x0), margin * (y1 - y0)
    return (max(0, math.floor(x0 - mx)), max(0, math.floor(y0 - my)),
            min(SIZE, math.ceil(x1 + mx)), min(SIZE, math.ceil(y1 + my)))


def read_sanity(path: str | Path) -> dict[str, float]:
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or set(doc) != set(SANITY_KEYS):
        raise RoiInputError(f"--sanity must be a JSON object with exactly {list(SANITY_KEYS)}")
    if not all(isinstance(doc[k], (int, float)) and not isinstance(doc[k], bool) for k in SANITY_KEYS):
        raise RoiInputError("sanity thresholds must be numbers")
    if not (0 <= doc["area_min"] <= doc["area_max"] <= 1 and 0 <= doc["min_box_frac"] <= 1
            and doc["min_components"] >= 0 and 0 <= doc["max_edges"] <= 4):
        raise RoiInputError("sanity thresholds out of range")
    return {k: doc[k] for k in SANITY_KEYS}


def fail_reasons(row, sanity: dict[str, float]) -> list[str]:
    """The failed sanity rules for one mask-manifest row, in ``REASONS`` order."""
    reasons = []
    if not sanity["area_min"] <= float(row.lung_area_frac) <= sanity["area_max"]:
        reasons.append("area")
    if int(row.n_components) < sanity["min_components"]:
        reasons.append("components")
    if (int(row.lung_x1) - int(row.lung_x0) < sanity["min_box_frac"] * SIZE
            or int(row.lung_y1) - int(row.lung_y0) < sanity["min_box_frac"] * SIZE):
        reasons.append("bbox_size")
    if int(row.edges_touched) > sanity["max_edges"]:
        reasons.append("truncated")
    return reasons


def scope(c04: pd.DataFrame, splits: tuple[str, ...]) -> pd.DataFrame:
    sealed = sorted(set(splits) - set(OPEN_SPLITS))
    if sealed:
        raise RoiInputError(f"refusing splits {sealed}: C05 crop rows are built for open splits only")
    c04 = conform(c04)
    return c04[(c04.decode_status == "ok") & c04.split.isin(splits)].sort_values("image_id")


def check_inputs(masks: pd.DataFrame, masks_report: dict, c04_scope: pd.DataFrame, mask_c04: pd.DataFrame,
                 project_root: Path) -> None:
    """Raise ``RoiInputError`` unless the masks are a passed, full P1-08 run over these pixels."""
    from p1_data.make_masks import mask_manifest_content_sha256

    if masks_report.get("all_pass") is not True or "limited_run" in masks_report:
        raise RoiInputError("the mask report did not pass, or is a --limit benchmark run")
    if masks_report.get("mask_manifest_content_sha256") != mask_manifest_content_sha256(masks):
        raise RoiInputError("the mask manifest is not the one its report validated")
    if masks_report.get("c04_manifest_content_sha256") != manifest_content_sha256(mask_c04):
        raise RoiInputError("the masks were not made from the given mask-source C04 manifest")
    source = conform(mask_c04).set_index("image_id")
    by_id = masks.set_index("image_id")
    ids = list(c04_scope.image_id)
    missing = [i for i in ids if i not in by_id.index or i not in source.index]
    if missing:
        raise RoiInputError(f"{len(missing)} image(s) in scope have no mask")
    changed = sum(source.at[i, "sha256_img512"] != h for i, h in zip(ids, c04_scope.sha256_img512))
    if changed:
        raise RoiInputError(f"{changed} image(s) in scope differ in pixels from the mask-source C04")
    bad = 0
    for image_id in ids:
        path = (project_root / str(by_id.at[image_id, "mask_path"])).resolve()
        if not path.is_relative_to(project_root) or not path.is_file() \
                or file_sha256(path) != by_id.at[image_id, "mask_sha256"]:
            bad += 1
    if bad:
        raise RoiInputError(f"{bad} mask file(s) missing or not matching their manifest hash")


def build_roi(masks: pd.DataFrame, c04_scope: pd.DataFrame, sanity: dict[str, float],
              margins: tuple[float, ...]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (C05 rows, failure rows) for the images in ``c04_scope``."""
    by_id = masks.set_index("image_id", drop=False)
    rows, failures = [], []
    for image_id, split in zip(c04_scope.image_id, c04_scope.split):
        m = by_id.loc[image_id]
        reasons = fail_reasons(m, sanity)
        lung = (int(m.lung_x0), int(m.lung_y0), int(m.lung_x1), int(m.lung_y1))
        if reasons:
            failures.append({"image_id": image_id, "split": split, "fail_reasons": "|".join(reasons),
                             "lung_area_frac": float(m.lung_area_frac), "n_components": int(m.n_components),
                             "lung_box_w": lung[2] - lung[0], "lung_box_h": lung[3] - lung[1],
                             "edges_touched": int(m.edges_touched)})
        for margin in margins:
            crop = FULL_FRAME if reasons else crop_for_margin(lung, margin)
            rows.append({"image_id": image_id, "mask_path": m.mask_path, "lung_area_frac": m.lung_area_frac,
                         "n_components": m.n_components, "lung_x0": lung[0], "lung_y0": lung[1],
                         "lung_x1": lung[2], "lung_y1": lung[3], "sanity_pass": not reasons,
                         "fail_reasons": "|".join(reasons), "margin": margin, "crop_x0": crop[0],
                         "crop_y0": crop[1], "crop_x1": crop[2], "crop_y1": crop[3],
                         "fallback_full": bool(reasons)})
    roi = pd.DataFrame(rows, columns=C05_COLUMNS).astype(C05_SCHEMA)
    return roi.reset_index(drop=True), pd.DataFrame(failures, columns=FAILURE_COLUMNS)


def validate_roi(roi: pd.DataFrame, ids: list[str], margins: tuple[float, ...]) -> dict[str, object]:
    checks: list[dict[str, object]] = []

    def check(name: str, ok: bool, detail: object = None) -> None:
        checks.append({"check": name, "pass": bool(ok), **({"detail": detail} if detail else {})})

    check("columns and dtypes are the C05 columns",
          list(roi.columns) == C05_COLUMNS and all(str(roi[c].dtype) == t for c, t in C05_SCHEMA.items()))
    check("no nulls", not roi.isna().any().any())
    keys = {(str(i), round(float(m), 6)) for i, m in zip(roi.image_id, roi.margin)}
    want = {(i, round(float(m), 6)) for i in ids for m in margins}
    check("exactly one row per image in scope and margin", len(roi) == len(want) and keys == want,
          {"rows": int(len(roi)), "expected": len(want)})
    x0, y0, x1, y1 = (roi[c].astype(int) for c in ("crop_x0", "crop_y0", "crop_x1", "crop_y1"))
    check("crops are half-open boxes inside the 512 frame (TA-22)",
          bool(((0 <= x0) & (x0 < x1) & (x1 <= SIZE) & (0 <= y0) & (y0 < y1) & (y1 <= SIZE)).all()))
    fb = roi.fallback_full
    check("fallback rows are exactly the failed sanity rows", bool(fb.eq(~roi.sanity_pass).all()))
    check("fallback rows have the full-frame crop [0, 0, 512, 512]",
          bool(((x0[fb] == 0) & (y0[fb] == 0) & (x1[fb] == SIZE) & (y1[fb] == SIZE)).all()))
    check("fail_reasons empty exactly when the sanity check passed",
          bool(roi.fail_reasons.eq("").eq(roi.sanity_pass).all())
          and all(set(r.split("|")) <= set(REASONS) for r in roi.fail_reasons[~roi.sanity_pass]))
    ok = ~fb
    check("each crop contains its lung box",
          bool(((x0[ok] <= roi.lung_x0[ok]) & (y0[ok] <= roi.lung_y0[ok]) & (x1[ok] >= roi.lung_x1[ok])
                & (y1[ok] >= roi.lung_y1[ok])).all()))
    return {"checks": checks, "all_pass": all(c["pass"] for c in checks)}


def _content_sha256(frame: pd.DataFrame, keys: list[str]) -> str:
    canonical = frame.sort_values(keys, kind="mergesort").to_csv(index=False, lineterminator="\n")
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _publish_parquet(path: Path, frame: pd.DataFrame, keys: list[str], *, force: bool) -> str:
    """Publish a table; an existing file with the same content is left untouched."""
    if path.exists() and _content_sha256(pd.read_parquet(path), keys) == _content_sha256(frame, keys):
        return "unchanged"
    buffer = io.BytesIO()
    frame.to_parquet(buffer, index=False)
    return publish_bytes(path, buffer.getvalue(), force=force)


def summary(roi: pd.DataFrame, failures: pd.DataFrame, c04_scope: pd.DataFrame) -> dict[str, object]:
    """Counts per split: images, fallbacks and reasons. Never image IDs."""
    split_of = dict(zip(c04_scope.image_id, c04_scope.split))
    out = {}
    for split in sorted(set(split_of.values())):
        fails = failures[failures.split == split]
        reasons = pd.Series([r for s in fails.fail_reasons for r in s.split("|")], dtype=str).value_counts()
        out[split] = {"images": sum(1 for s in split_of.values() if s == split), "fallback_full": int(len(fails)),
                      "fail_reasons": {k: int(v) for k, v in reasons.sort_index().items()}}
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--masks", type=Path, required=True, help="lung_masks.parquet from p1_data.make_masks")
    parser.add_argument("--masks-report", type=Path, required=True, help="the make_masks validation report")
    parser.add_argument("--c04", type=Path, required=True, help="the C04 manifest the table is for (v1)")
    parser.add_argument("--mask-c04", type=Path, help="C04 manifest the masks were made from (default: --c04)")
    parser.add_argument("--sanity", type=Path, required=True, help="D03 thresholds JSON (no defaults)")
    parser.add_argument("--margins", type=float, nargs="+", default=list(DEFAULT_MARGINS))
    parser.add_argument("--splits", nargs="+", default=list(DEFAULT_SPLITS))
    parser.add_argument("--version", default="v1", help="names data/processed/<version>/lung_roi.parquet")
    parser.add_argument("--report", type=Path, help="default: artifacts/p1/c05_roi_<version>_validation.json")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    project = args.project_root.resolve()
    out_rel = Path("data") / "processed" / args.version / "lung_roi.parquet"
    failure_rel = out_rel.with_name("seg_failure.csv")
    report_path = project / (args.report or Path(f"artifacts/p1/c05_roi_{args.version}_validation.json"))
    margins = tuple(sorted(set(args.margins)))
    if any(not 0 <= m < 1 for m in margins):
        parser.error("margins must be in [0, 1)")

    try:
        sanity = read_sanity(project / args.sanity)
        masks = pd.read_parquet(project / args.masks)
        masks["image_id"] = masks.image_id.astype(str)
        masks_report = json.loads((project / args.masks_report).read_text(encoding="utf-8"))
        c04 = pd.read_parquet(project / args.c04)
        mask_c04 = pd.read_parquet(project / (args.mask_c04 or args.c04))
        c04_scope = scope(c04, tuple(args.splits))
        check_inputs(masks, masks_report, c04_scope, mask_c04, project)
    except (RoiInputError, OSError, ValueError, KeyError) as exc:
        say(f"C05 not built: {type(exc).__name__}: {exc}", stream=sys.stderr)
        return 3

    roi, failures = build_roi(masks, c04_scope, sanity, margins)
    report = {
        "contract": "C05", "status": "DRAFT: sanity thresholds are D03 (not locked); geometry is P1's TA-22 rule",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "inputs": {
            "masks": {"path": args.masks.as_posix(), "sha256": file_sha256(project / args.masks)},
            "masks_report": {"path": args.masks_report.as_posix(), "sha256": file_sha256(project / args.masks_report)},
            "c04": {"path": args.c04.as_posix(), "sha256": file_sha256(project / args.c04),
                    "content_sha256": manifest_content_sha256(c04)},
            "mask_c04": {"path": (args.mask_c04 or args.c04).as_posix(),
                         "content_sha256": manifest_content_sha256(mask_c04)},
            "sanity": {"path": args.sanity.as_posix(), "sha256": file_sha256(project / args.sanity),
                       "thresholds": sanity},
        },
        "splits": list(args.splits), "margins": list(margins), "geometry": GEOMETRY, "rules": list(REASONS),
        "by_split": summary(roi, failures, c04_scope), "n_rows": int(len(roi)),
        "reproducibility": environment(),
        **validate_roi(roi, list(c04_scope.image_id), margins),
    }
    for item in report["checks"]:
        say(("PASS " if item["pass"] else "FAIL ") + item["check"])
    if not report["all_pass"]:
        report["publish"] = "not published: validation failed"
        atomic_write_text(failed_report_path(report_path), json.dumps(report, indent=2) + "\n")
        say("validation failed; nothing published", stream=sys.stderr)
        return 1
    failure_bytes = failures.to_csv(index=False, lineterminator="\n").encode("utf-8")
    try:
        if not args.force:  # refuse before writing either file
            for path, same in ((project / out_rel, lambda p: _content_sha256(pd.read_parquet(p), ["image_id", "margin"])
                                == _content_sha256(roi, ["image_id", "margin"])),
                               (project / failure_rel, lambda p: p.read_bytes() == failure_bytes)):
                if path.exists() and not same(path):
                    raise ArtifactConflict(f"{path.as_posix()} exists with different content (pass --force)")
        report["publish"] = {"lung_roi": _publish_parquet(project / out_rel, roi, ["image_id", "margin"],
                                                          force=args.force),
                             "seg_failure": publish_bytes(project / failure_rel, failure_bytes, force=args.force)}
    except ArtifactConflict as exc:
        say(str(exc), stream=sys.stderr)
        return 2
    report["outputs"] = {"lung_roi": {"path": out_rel.as_posix(), "sha256": file_sha256(project / out_rel),
                                      "content_sha256": _content_sha256(roi, ["image_id", "margin"])},
                         "seg_failure": {"path": failure_rel.as_posix(), "sha256": file_sha256(project / failure_rel),
                                         "rows": int(len(failures))}}
    atomic_write_text(report_path, json.dumps(report, indent=2) + "\n")
    say(json.dumps({"n_rows": report["n_rows"], "by_split": report["by_split"], "publish": report["publish"]},
                   indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
