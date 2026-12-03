"""C02 external manifest (Shenzhen and Montgomery) and a guarded external-image reader.

Contract (``contracts/specs/README.md``, C02): ``data/splits/external_v1.csv`` with columns
``image_id, rel_path, source, tb_label, split, orig_h, orig_w, manifest_version``.

Source conventions, quoted from Jaeger et al. 2014 (PMC4256233), not yet checked
against the files P1 holds:

* Shenzhen: ``CHNCXR_####_X.png``; Montgomery: ``MCUCXR_####_X.png``;
  ``X`` is 0 for a normal X-ray and 1 for an abnormal X-ray (manifestations of TB).
* Montgomery also ships per-lung masks in ``leftMask``/``rightMask`` folders with the
  same file names; anything under a folder whose name contains ``mask`` is skipped.

Rules enforced here:

* ``image_id`` is ``shenzhen_####`` / ``montgomery_####`` (the label digit is not part
  of the ID); ``rel_path`` is POSIX and relative to the raw root.
* ``tb_label`` comes from the file-name digit; ``split`` is always ``external_test``.
* ``orig_h``/``orig_w`` are read from the image header only; no pixels are decoded.
* Any PNG outside a mask folder that does not follow the naming template, any
  duplicate ID, or an empty source folder fails the build: nothing is written.
* Publishing is validation-first and atomic and never overwrites different content
  without ``--force`` (see ``p1_data.artifacts``).

``external_test`` is a **sealed** split (``tbcore.guard``). Building the manifest reads
file names and headers only. Reading pixels goes through :class:`ExternalReader`,
which checks the P4 gate token once, when it is created.

Usage::

    python -m p1_data.external --raw-root <RAW> [--out data/splits/external_v1.csv]
        [--report artifacts/p1/c02_v1_validation.json] [--force]
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import pandas as pd
from PIL import Image

from p1_data.artifacts import environment, failed_report_path, publish_bytes, say
from p1_data.ingest import standardise
from p1_data.types import StdImage

C02_COLUMNS = ["image_id", "rel_path", "source", "tb_label", "split",
               "orig_h", "orig_w", "manifest_version"]
MANIFEST_VERSION = "v1"
EXTERNAL_SPLIT = "external_test"
SOURCES = {"CHNCXR": "shenzhen", "MCUCXR": "montgomery"}
SOURCE_DIRS = ("shenzhen", "montgomery")
NAME = re.compile(r"^(CHNCXR|MCUCXR)_(\d{4})_([01])\.png$")
# Counts stated in the 2014 paper; reported for comparison, never enforced.
PAPER_COUNTS = {"shenzhen": {"total": 662, "tb_label_0": 326, "tb_label_1": 336},
                "montgomery": {"total": 138, "tb_label_0": 80, "tb_label_1": 58}}


class ExternalManifestError(ValueError):
    """The raw folders do not yield a valid C02 manifest."""


def _in_mask_folder(rel: Path) -> bool:
    return any("mask" in part.lower() for part in rel.parts[:-1])


def scan_external(raw_root: str | Path) -> pd.DataFrame:
    """List every external CXR under ``<raw_root>/shenzhen`` and ``<raw_root>/montgomery``."""
    root = Path(raw_root)
    rows: list[dict[str, object]] = []
    problems: list[str] = []
    for source_dir in SOURCE_DIRS:
        base = root / source_dir
        if not base.is_dir():
            problems.append(f"missing source folder: {source_dir}/")
            continue
        found = 0
        for path in sorted(base.rglob("*")):
            if not path.is_file() or path.suffix.lower() != ".png":
                continue
            rel = path.relative_to(root)
            if _in_mask_folder(rel):
                continue
            match = NAME.match(path.name)
            if match is None:
                problems.append(f"name does not follow the template: {rel.as_posix()}")
                continue
            prefix, number, digit = match.groups()
            source = SOURCES[prefix]
            if source != source_dir:
                problems.append(f"{prefix} file under {source_dir}/: {rel.as_posix()}")
                continue
            with Image.open(path) as image:  # header only; pixels are not decoded
                width, height = image.size
            rows.append({"image_id": f"{source}_{number}", "rel_path": rel.as_posix(),
                         "source": source, "tb_label": int(digit), "split": EXTERNAL_SPLIT,
                         "orig_h": int(height), "orig_w": int(width),
                         "manifest_version": MANIFEST_VERSION})
            found += 1
        if found == 0 and base.is_dir():
            problems.append(f"no CXR images found under {source_dir}/")
    if problems:
        raise ExternalManifestError("; ".join(problems))
    frame = pd.DataFrame(rows, columns=C02_COLUMNS)
    return frame.sort_values("image_id", kind="mergesort").reset_index(drop=True)


def validate_external(frame: pd.DataFrame) -> list[str]:
    """Return a list of problems (empty when the frame is a valid C02 manifest)."""
    errors: list[str] = []
    if list(frame.columns) != C02_COLUMNS:
        return [f"columns must be exactly {C02_COLUMNS}, got {list(frame.columns)}"]
    if frame.empty:
        errors.append("manifest is empty")
    dup = frame["image_id"][frame["image_id"].duplicated()].tolist()
    if dup:
        errors.append(f"duplicate image_id: {dup[:5]}")
    if not frame["source"].isin(set(SOURCES.values())).all():
        errors.append("source must be shenzhen or montgomery")
    if not frame["tb_label"].isin([0, 1]).all():
        errors.append("tb_label must be 0 or 1")
    if not (frame["split"] == EXTERNAL_SPLIT).all():
        errors.append(f"split must be {EXTERNAL_SPLIT}")
    if not (frame["manifest_version"] == MANIFEST_VERSION).all():
        errors.append(f"manifest_version must be {MANIFEST_VERSION}")
    for column in ("orig_h", "orig_w"):
        if not (pd.to_numeric(frame[column], errors="coerce") > 0).all():
            errors.append(f"{column} must be a positive integer")
    bad_paths = [p for p in frame["rel_path"]
                 if "\\" in p or p.startswith("/") or ".." in Path(p).parts]
    if bad_paths:
        errors.append(f"rel_path must be relative POSIX paths: {bad_paths[:3]}")
    if not frame["image_id"].is_monotonic_increasing:
        errors.append("rows must be sorted by image_id")
    return errors


def to_csv_bytes(frame: pd.DataFrame) -> bytes:
    buffer = io.StringIO()
    frame.to_csv(buffer, index=False, lineterminator="\n")
    return buffer.getvalue().encode("utf-8")


def counts(frame: pd.DataFrame) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for source, group in frame.groupby("source"):
        out[str(source)] = {"total": int(len(group)),
                            "tb_label_0": int((group["tb_label"] == 0).sum()),
                            "tb_label_1": int((group["tb_label"] == 1).sum())}
    return out


class ExternalReader:
    """Pixel access to ``external_test`` images, gated by the P4 sealed-split guard.

    The guard is checked once, when the reader is created; by default this consumes the
    single-use ``external_test`` token, so one reader corresponds to one sealed run.
    """

    def __init__(self, raw_root: str | Path, *, token_dir: str | Path | None = None,
                 consume_token: bool = True):
        from tbcore.guard import check_split_access

        check_split_access(EXTERNAL_SPLIT, token_dir=Path(token_dir) if token_dir else None,
                           consume_token=consume_token)
        self.raw_root = Path(raw_root)

    def load(self, rel_path: str) -> StdImage:
        rel = Path(rel_path)
        if rel.is_absolute() or ".." in rel.parts:
            raise ValueError("rel_path must be relative to the raw root")
        return standardise(self.raw_root / rel)

    def iter_manifest(self, manifest: pd.DataFrame) -> Iterable[tuple[str, StdImage]]:
        for image_id, rel_path in zip(manifest["image_id"], manifest["rel_path"]):
            yield str(image_id), self.load(str(rel_path))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the C02 external manifest (P1).")
    parser.add_argument("--raw-root", required=True,
                        help="folder that contains shenzhen/ and montgomery/")
    parser.add_argument("--out", default="data/splits/external_v1.csv")
    parser.add_argument("--report", default="artifacts/p1/c02_v1_validation.json")
    parser.add_argument("--force", action="store_true",
                        help="replace an existing manifest with different content")
    args = parser.parse_args(argv)

    report: dict[str, object] = {"contract": "C02", "file": Path(args.out).as_posix(),
                                 "generated_at": datetime.now(timezone.utc).isoformat(),
                                 "environment": environment()}
    try:
        frame = scan_external(args.raw_root)
        errors = validate_external(frame)
    except ExternalManifestError as exc:
        frame, errors = None, [str(exc)]
    if errors:
        report.update({"all_pass": False, "errors": errors, "publish": "not published"})
        failed = failed_report_path(args.report)
        publish_bytes(failed, (json.dumps(report, indent=2) + "\n").encode("utf-8"), force=True)
        say(f"C02 validation FAILED ({len(errors)} problem(s)); report: {failed.as_posix()}")
        return 1

    data = to_csv_bytes(frame)
    status = publish_bytes(args.out, data, force=args.force)
    report.update({"all_pass": True, "n_rows": int(len(frame)), "counts": counts(frame),
                   "paper_counts_2014": PAPER_COUNTS,
                   "sha256": hashlib.sha256(data).hexdigest(), "publish": status})
    publish_bytes(args.report, (json.dumps(report, indent=2) + "\n").encode("utf-8"), force=True)
    say(f"C02 {status}: {Path(args.out).as_posix()} ({len(frame)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
