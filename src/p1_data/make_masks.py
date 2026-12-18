"""CLI: P1-08 lung masks for every C04 v0 image, validated before publishing (P1-08a code).

    python -m p1_data.make_masks --c04-pixel-digest <hex> [--version v0] [--cache-dir DIR] [--force]
        [--limit N] [--resume]

``--version`` (default ``v0``) names the C04 store the masks are made from and the folder they are
written to (``data/processed/<version>/``). With the default, every path is as before; another
version takes ``--c01`` explicitly and defaults the C04 manifest, the C04 report and the mask report
to that version's names (``data/processed/<version>/manifest.parquet``,
``artifacts/p1/c04_<version>_validation.json``, ``artifacts/p1/c05_masks_<version>_validation.json``).

STATUS: P1-08a delivers this code with offline tests only. A real run needs the
pretrained PSPNet weights already on disk (``load_pspnet`` never downloads them), and
the download, the weights licence, the run itself and the output storage location are
separate approvals (P1-08b). The output fields are a DRAFT, not the C05 contract.

Flow (validation-first and atomic, as for C04):

1. Before any segmentation, the C04 v0 manifest content hash (from the C04 validation
   report) and the C04 raw-pixel digest (``--c04-pixel-digest``) are re-verified.
2. Every C04 ``ok`` image is checked against its ``sha256_img512``, segmented, and its
   mask written (atomically) into a staging directory beside the store. With ``--resume``,
   an image reused from an interrupted run is not re-read; its input is still covered by
   the pixel-digest check in step 1.
3. The staged masks and manifest are validated (coverage, format, hashes, recomputed
   measurements, provenance, determinism on a fixed sample, no orphans).
4. Only then are they promoted: new outputs are moved into place; identical outputs are
   left untouched; different outputs are refused unless ``--force`` is given.

If validation fails, nothing under ``data/processed/<version>/`` and nothing at ``--report`` is
touched; the failing report goes to ``<report>.FAILED.json``. C04 is only ever read, and
its manifest file hash is checked again at the end. Staging is removed, except as
described for ``--resume`` below.

``--limit N`` is a benchmark run: only the first N C04 ``ok`` rows (manifest order) are
segmented and validated in staging, nothing is ever promoted, and the report (with timing)
goes to ``<report>.LIMITED.json`` instead of ``--report``.

``--resume`` stages into a fixed folder (``data/processed/.staging-masks-v0-resume``) that
records a fingerprint of the run and one record per finished image. The fingerprint covers
the segmentation settings, the weights hash, the C04 and C01 hashes, the limit, the ordered
list of selected image IDs, ``--threads``, the installed versions of torch,
torchxrayvision, numpy, scipy and Pillow, and a hash of this module and
``p1_data.segmentation``. The next ``--resume`` run reuses the folder only if the
fingerprint matches exactly (otherwise it is discarded and the run starts over), and reuses
an image only if its record and mask revalidate. Every image is then validated in full as
usual before anything is promoted.

Only one ``--resume`` run may use the folder at a time: an exclusive lock file
(``data/processed/.staging-masks-v0-resume.lock``) is taken first, and a second run exits
with code 4 without touching anything. The folder is kept when a run is interrupted, and
when validation passed but promotion was refused (exit 2, rerun with ``--force``); any other
finished run removes it.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import shutil
import sys
import time
import uuid
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

from p1_data.artifacts import (ArtifactConflict, atomic_write_bytes, atomic_write_text, environment,
                               failed_report_path, replace_path, say)
from p1_data.segmentation import (CONNECTIVITY, MASK_SCHEMA_STATUS, MIN_COMPONENT_PX, SEG_MODEL, SEG_THRESHOLD,
                                  SEG_VERSION, SIZE, XRV_VERSION, combine, configure_determinism, load_pspnet,
                                  lung_masks, mask_measurements, measurements_from_stored)
from p1_data.store import (ALLOWED_PNG_CHUNKS, STORE_VERSION, conform, encode_png, file_sha256,
                           manifest_content_sha256, pixel_digest, pixel_sha256, png_chunk_types, store_label,
                           store_pixel_hashes)

STORE_REL = Path("data") / "processed" / STORE_VERSION  # the default (v0) paths
MASK_MANIFEST_REL = STORE_REL / "lung_masks.parquet"
DETERMINISM_PER_SPLIT = 50  # provisional sample size: 50 per split (200 for four splits)
DICE_REVIEW_THRESHOLD = 0.999  # provisional; reported only if masks are not bit-identical
_HEX64 = re.compile(r"[0-9a-f]{64}")

# field -> (pandas dtype, required/non-null, rule). DRAFT: P1-08 mask part only, not C05.
MASK_DRAFT_SCHEMA: dict[str, tuple[str, bool, str]] = {
    "image_id": ("string", True, "unique; equals a C04 v0 ok image_id"),
    "split": ("string", True, "equals C01 v0 split (reporting only)"),
    "mask_path": ("string", True, "data/processed/v0/<dataset>/masks/<image_id>.png"),
    "mask_sha256": ("string", True, "64 lowercase hex of the mask PNG bytes"),
    "mask_pixel_sha256": ("string", True, "64 lowercase hex; pixel_sha256 of the uint8[512,512] mask"),
    "lung_area_frac": ("float32", True, "foreground pixels / 262,144"),
    "n_components": ("int8", True, f"{CONNECTIVITY}-connected components with >= {MIN_COMPONENT_PX} px"),
    "left_present": ("bool", True, f"Left Lung channel has a component with >= {MIN_COMPONENT_PX} px"),
    "right_present": ("bool", True, f"Right Lung channel has a component with >= {MIN_COMPONENT_PX} px"),
    "lung_x0": ("int16", True, "tight foreground box, half-open; 0 if empty"),
    "lung_y0": ("int16", True, "tight foreground box, half-open; 0 if empty"),
    "lung_x1": ("int16", True, "exclusive; 0 if empty"),
    "lung_y1": ("int16", True, "exclusive; 0 if empty"),
    "edges_touched": ("int8", True, "0-4 image borders touched by the foreground"),
    "seg_model": ("string", True, f"'{SEG_MODEL}'"),
    "seg_weights_sha256": ("string", True, "64 lowercase hex of the weights file"),
    "seg_threshold": ("float32", True, f"{SEG_THRESHOLD}"),
    "seg_version": ("string", True, f"'{SEG_VERSION}'; identical in every row"),
}
MASK_COLUMNS = list(MASK_DRAFT_SCHEMA)
_MEASURED = ("lung_area_frac", "n_components", "lung_x0", "lung_y0", "lung_x1", "lung_y1", "edges_touched")


def mask_rel_path(dataset: str, image_id: str, version: str = STORE_VERSION) -> str:
    return f"data/processed/{version}/{dataset}/masks/{image_id}.png"


def mask_manifest_rel(version: str = STORE_VERSION) -> Path:
    return Path("data") / "processed" / version / "lung_masks.parquet"


def conform_masks(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.astype({name: spec[0] for name, spec in MASK_DRAFT_SCHEMA.items()})[MASK_COLUMNS]


def mask_manifest_content_sha256(frame: pd.DataFrame) -> str:
    """Hash of the mask manifest content (CSV, LF, sorted by image_id); format-independent."""
    canonical = conform_masks(frame).sort_values("image_id").to_csv(index=False, lineterminator="\n")
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _contained(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError("path escapes its root")
    return path


def read_c04_image(project_root: Path, rel_path: str, expected_sha256: str) -> np.ndarray:
    """Read one C04 PNG, refusing it if its bytes no longer match the C04 manifest."""
    data = _contained(project_root, rel_path).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_sha256:
        raise ValueError("a C04 image does not match its manifest sha256_img512")  # no file name: it is the image ID
    with Image.open(io.BytesIO(data)) as image:
        image.load()
        array = np.asarray(image)
    if array.dtype != np.uint8 or array.shape != (SIZE, SIZE):
        raise ValueError("a C04 image is not uint8[512,512]")  # no file name: it is the image ID
    return array


def segment_one(model: Any, img512: np.ndarray) -> tuple[np.ndarray, dict[str, object]]:
    left, right = lung_masks(model, img512, threshold=SEG_THRESHOLD)
    return combine(left, right), mask_measurements(left, right)


def _reuse_staged(record_path: Path, target: Path, expected: dict[str, object]) -> dict[str, object] | None:
    """Return a staged per-image row if it revalidates against its mask file, else ``None``.

    The record must carry this run's identity fields (``expected``); the mask file must
    match the recorded file and pixel hashes, be a metadata-free {0,255} uint8[512,512]
    PNG, and give the recorded measurements when they are recomputed. The presence flags
    cannot be recomputed from the stored union, so they are only checked for consistency.
    """
    try:
        record = json.loads(record_path.read_text(encoding="utf-8"))
        data = target.read_bytes()
        if (not isinstance(record, dict) or set(record) != set(MASK_COLUMNS)
                or any(record[k] != v for k, v in expected.items())
                or hashlib.sha256(data).hexdigest() != record["mask_sha256"]
                or set(png_chunk_types(data)) - ALLOWED_PNG_CHUNKS):
            return None
        with Image.open(io.BytesIO(data)) as image:
            image.load()
            mode, array = image.mode, np.asarray(image)
    except Exception:  # unreadable or malformed staged result: segment the image again
        return None
    if (mode != "L" or array.shape != (SIZE, SIZE) or array.dtype != np.uint8
            or not set(np.unique(array).tolist()) <= {0, 255} or pixel_sha256(array) != record["mask_pixel_sha256"]):
        return None
    recomputed = measurements_from_stored(array)
    flags = (record["left_present"], record["right_present"])
    if any(record[k] != recomputed[k] for k in _MEASURED) or not all(isinstance(f, bool) for f in flags):
        return None
    if any(flags) and recomputed["n_components"] == 0:  # a lung component also counts in the union
        return None
    return record


def build_masks(c04: pd.DataFrame, *, model: Any, weights_sha256: str, c04_root: str | Path,
                out_root: str | Path, resume_dir: str | Path | None = None,
                stats: dict[str, int] | None = None, version: str = STORE_VERSION) -> pd.DataFrame:
    """Segment every C04 ``ok`` image from ``c04_root``; write masks under ``out_root``.

    With ``resume_dir``, each finished image also gets a per-image record there (written
    atomically after its mask), and an image whose staged record and mask revalidate
    (``_reuse_staged``) is reused instead of segmented again. ``stats`` receives the
    ``reused`` and ``segmented`` counts.
    """
    c04_root, out_root = Path(c04_root).resolve(), Path(out_root).resolve()
    resume_dir = Path(resume_dir).resolve() if resume_dir is not None else None
    counts = {"reused": 0, "segmented": 0}
    rows: list[dict[str, object]] = []
    ok = c04[c04.decode_status.astype(str) == "ok"]
    for row in ok.itertuples(index=False):
        rel = mask_rel_path(str(row.dataset), str(row.image_id), version)
        target = _contained(out_root, rel)
        identity = {"image_id": str(row.image_id), "split": str(row.split), "mask_path": rel,
                    "seg_model": SEG_MODEL, "seg_weights_sha256": weights_sha256,
                    "seg_threshold": SEG_THRESHOLD, "seg_version": SEG_VERSION}
        record_path = _contained(resume_dir, f"rows/{row.image_id}.json") if resume_dir else None
        reused = _reuse_staged(record_path, target, identity) if record_path else None
        if reused is not None:
            rows.append(reused)
            counts["reused"] += 1
            continue
        img = read_c04_image(c04_root, str(row.path_img512), str(row.sha256_img512))
        mask, measured = segment_one(model, img)
        data = encode_png(mask)
        atomic_write_bytes(target, data)
        record = {**identity, "mask_sha256": hashlib.sha256(data).hexdigest(),
                  "mask_pixel_sha256": pixel_sha256(mask), **measured}
        rows.append(record)
        counts["segmented"] += 1
        if record_path is not None:
            atomic_write_text(record_path, json.dumps(record, sort_keys=True) + "\n")
    if stats is not None:
        stats.update(counts)
    return conform_masks(pd.DataFrame(rows, columns=MASK_COLUMNS))


def determinism_sample(c04: pd.DataFrame, per_split: int = DETERMINISM_PER_SPLIT) -> list[str]:
    """Fixed, RNG-free stratified sample: per split, the first ``per_split`` ok image_ids
    ordered by SHA-256 of the image_id."""
    ok = c04[c04.decode_status.astype(str) == "ok"]
    chosen: list[str] = []
    for _, group in sorted(ok.groupby(ok.split.astype(str)), key=lambda item: item[0]):
        ids = sorted(group.image_id.astype(str), key=lambda i: hashlib.sha256(i.encode("utf-8")).hexdigest())
        chosen.extend(ids[:per_split])
    return chosen


def _dice(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a == 255, b == 255
    total = int(a.sum()) + int(b.sum())
    return 1.0 if total == 0 else 2.0 * int((a & b).sum()) / total


def validate_masks(manifest: pd.DataFrame, c04: pd.DataFrame, c01: pd.DataFrame, *, out_root: str | Path,
                   c04_root: str | Path, model: Any = None, determinism_ids: list[str] | None = None,
                   version: str = STORE_VERSION) -> dict[str, object]:
    """Check the mask manifest against the draft schema, C04, C01 and the mask files.

    With ``model`` and ``determinism_ids``, those images are re-segmented and must give
    bit-identical masks; if not, the minimum Dice is reported and the check fails.
    """
    out_root, c04_root = Path(out_root).resolve(), Path(c04_root).resolve()
    checks: list[dict[str, object]] = []

    def check(name: str, passed: bool, detail: object = None) -> None:
        checks.append({"check": name, "pass": bool(passed), **({"detail": detail} if detail else {})})

    check("columns match draft schema exactly", list(manifest.columns) == MASK_COLUMNS,
          sorted(set(manifest.columns) ^ set(MASK_COLUMNS)) or None)
    check("dtypes match draft schema",
          all(str(manifest[c].dtype) == MASK_DRAFT_SCHEMA[c][0] for c in MASK_COLUMNS if c in manifest))
    check("no nulls in required fields",
          not manifest[[c for c, s in MASK_DRAFT_SCHEMA.items() if s[1] and c in manifest]].isna().any().any())
    check("image_id unique", manifest.image_id.is_unique)

    ok = c04[c04.decode_status.astype(str) == "ok"]
    c04_ids, m_ids = set(ok.image_id.astype(str)), set(manifest.image_id.astype(str))
    check("exactly one mask per C04 ok image",
          len(manifest) == len(ok) and c04_ids == m_ids,
          {"missing": len(c04_ids - m_ids), "extra": len(m_ids - c04_ids)})
    joined = manifest.merge(c01[["image_id", "split"]].astype(str), on="image_id", how="left")
    check("split equals C01 split", joined.split_x.astype(str).eq(joined.split_y).all())

    datasets = dict(zip(ok.image_id.astype(str), ok.dataset.astype(str)))
    check("mask_path pattern", all(p == mask_rel_path(datasets.get(i, "?"), i, version)
                                   for p, i in zip(manifest.mask_path.astype(str), manifest.image_id.astype(str))))
    check("hashes are 64 lowercase hex",
          all(manifest[c].astype(str).str.fullmatch(_HEX64.pattern).all()
              for c in ("mask_sha256", "mask_pixel_sha256", "seg_weights_sha256")))
    check("provenance: model, threshold and version identical in every row",
          manifest.seg_model.eq(SEG_MODEL).all() and manifest.seg_version.eq(SEG_VERSION).all()
          and np.allclose(manifest.seg_threshold.astype(float), SEG_THRESHOLD)
          and manifest.seg_weights_sha256.nunique() == 1)
    check("value ranges: area in [0,1], components >= 0, edges 0-4, box ordered",
          manifest.lung_area_frac.between(0, 1).all() and (manifest.n_components >= 0).all()
          and manifest.edges_touched.between(0, 4).all()
          and (manifest.lung_x0 <= manifest.lung_x1).all() and (manifest.lung_y0 <= manifest.lung_y1).all()
          and manifest.lung_x1.between(0, SIZE).all() and manifest.lung_y1.between(0, SIZE).all())

    file_problems, chunk_problems, value_problems, measure_problems = [], [], [], []
    stored: dict[str, np.ndarray] = {}
    for row in manifest.itertuples(index=False):
        target = _contained(out_root, str(row.mask_path))
        if not target.is_file():
            file_problems.append(row.image_id)
            continue
        data = target.read_bytes()
        if hashlib.sha256(data).hexdigest() != row.mask_sha256:
            file_problems.append(row.image_id)
            continue
        if set(png_chunk_types(data)) - ALLOWED_PNG_CHUNKS:
            chunk_problems.append(row.image_id)
        with Image.open(io.BytesIO(data)) as image:
            image.load()
            mode, size = image.mode, image.size
            array = np.asarray(image)
        if mode != "L" or size != (SIZE, SIZE) or array.dtype != np.uint8 or array.shape != (SIZE, SIZE):
            file_problems.append(row.image_id)
            continue
        if not set(np.unique(array).tolist()) <= {0, 255} or pixel_sha256(array) != row.mask_pixel_sha256:
            value_problems.append(row.image_id)
            continue
        stored[str(row.image_id)] = array
        recomputed = measurements_from_stored(array)
        listed = {k: getattr(row, k) for k in _MEASURED}
        if any((not np.isclose(float(listed[k]), float(recomputed[k]))) if k == "lung_area_frac"
               else int(listed[k]) != int(recomputed[k]) for k in _MEASURED):
            measure_problems.append(row.image_id)
    check("mask files exist, hash matches, uint8[512,512] mode L", not file_problems, {"count": len(file_problems)} if file_problems else None)
    check("mask PNGs carry no metadata chunks (IHDR/IDAT/IEND only)", not chunk_problems, {"count": len(chunk_problems)} if chunk_problems else None)
    check("mask values in {0,255} and pixel hash matches", not value_problems, {"count": len(value_problems)} if value_problems else None)
    check("measurements recompute from the stored mask", not measure_problems, {"count": len(measure_problems)} if measure_problems else None)

    mask_dirs = {out_root / f"data/processed/{version}/{d}/masks" for d in set(datasets.values())}
    on_disk = {p.relative_to(out_root).as_posix() for d in mask_dirs if d.is_dir() for p in d.glob("*")}
    orphans = sorted(on_disk - set(manifest.mask_path.astype(str)))
    check("no orphan files in the mask directory", not orphans, {"count": len(orphans)} if orphans else None)

    determinism = None
    if model is not None and determinism_ids is not None:
        by_id = {str(r.image_id): r for r in ok.itertuples(index=False)}
        mismatched, dices = [], []
        for image_id in determinism_ids:
            row = by_id[image_id]
            again, _ = segment_one(model, read_c04_image(c04_root, str(row.path_img512), str(row.sha256_img512)))
            first = stored.get(image_id)
            if first is None or not np.array_equal(again, first):
                mismatched.append(image_id)
                dices.append(0.0 if first is None else _dice(again, first))
        determinism = {"sample_size": len(determinism_ids), "bit_identical": len(determinism_ids) - len(mismatched),
                       "min_dice_if_not_identical": min(dices) if dices else None,
                       "dice_review_threshold": DICE_REVIEW_THRESHOLD}
        check("determinism: re-segmented sample is bit-identical", not mismatched, {"count": len(mismatched)} if mismatched else None)

    return {
        "schema_status": MASK_SCHEMA_STATUS, "seg_version": SEG_VERSION, "n_rows": int(len(manifest)),
        "rows_by_split": {k: int(v) for k, v in manifest.split.value_counts().items()},
        **({"determinism": determinism} if determinism else {}),
        "checks": checks, "all_pass": all(c["pass"] for c in checks),
    }


def describe(manifest: pd.DataFrame) -> dict[str, object]:
    """Descriptive plausibility statistics per split. Reported only; never thresholded."""
    out: dict[str, object] = {}
    for split, group in sorted(manifest.groupby(manifest.split.astype(str)), key=lambda item: item[0]):
        area = group.lung_area_frac.astype(float)
        n = len(group)
        out[split] = {
            "n": n,
            "lung_area_frac": {"p1": float(area.quantile(0.01)), "q1": float(area.quantile(0.25)),
                               "median": float(area.median()), "q3": float(area.quantile(0.75)),
                               "p99": float(area.quantile(0.99))},
            "n_components": {str(k): int(v) for k, v in group.n_components.value_counts().sort_index().items()},
            "pct_exactly_two_components": 100.0 * float((group.n_components == 2).mean()),
            "pct_empty": 100.0 * float((area == 0).mean()),
            "pct_missing_left": 100.0 * float((~group.left_present.astype(bool)).mean()),
            "pct_missing_right": 100.0 * float((~group.right_present.astype(bool)).mean()),
            "pct_edges_touched_ge3": 100.0 * float((group.edges_touched >= 3).mean()),
        }
    return out


def _same_masks(staged_dir: Path, staged_manifest: Path, final_dir: Path, final_manifest: Path) -> bool:
    if not final_dir.is_dir() or not final_manifest.is_file():
        return False
    new = {p.name: p for p in staged_dir.iterdir() if p.is_file()}
    old = {p.name: p for p in final_dir.iterdir() if p.is_file()}
    if set(new) != set(old) or any(file_sha256(p) != file_sha256(old[n]) for n, p in new.items()):
        return False
    return (mask_manifest_content_sha256(pd.read_parquet(staged_manifest))
            == mask_manifest_content_sha256(pd.read_parquet(final_manifest)))


def promote(staged_dir: Path, staged_manifest: Path, final_dir: Path, final_manifest: Path, *,
            force: bool = False) -> str:
    """Move validated masks and their manifest into place; return created/unchanged/replaced.

    The decision is made before anything moves; a failure while replacing rolls back.
    """
    exists = final_dir.exists() or final_manifest.exists()
    if exists and _same_masks(staged_dir, staged_manifest, final_dir, final_manifest):
        return "unchanged"
    if exists and not force:
        raise ArtifactConflict(f"{final_dir.as_posix()} or {final_manifest.as_posix()} already exists with "
                               "different content; refusing to overwrite (pass --force to replace it)")
    tag = uuid.uuid4().hex[:8]
    backup_dir = final_dir.with_name(f".replaced-{final_dir.name}-{tag}")
    backup_manifest = final_manifest.with_name(f".replaced-{final_manifest.name}-{tag}")
    moved: list[tuple[Path, Path]] = []  # (backup, original location)
    placed_dir = placed_manifest = False
    try:
        for current, backup in ((final_dir, backup_dir), (final_manifest, backup_manifest)):
            if current.exists():
                replace_path(current, backup)
                moved.append((backup, current))
        final_dir.parent.mkdir(parents=True, exist_ok=True)
        replace_path(staged_dir, final_dir)
        placed_dir = True
        atomic_write_bytes(final_manifest, staged_manifest.read_bytes())
        placed_manifest = True
    except BaseException:
        if placed_dir:
            shutil.rmtree(final_dir, ignore_errors=True)
        if placed_manifest:
            final_manifest.unlink(missing_ok=True)
        for backup, current in moved:
            replace_path(backup, current)
        raise
    shutil.rmtree(backup_dir, ignore_errors=True)
    backup_manifest.unlink(missing_ok=True)
    return "replaced" if moved else "created"


def _package_versions() -> dict[str, str | None]:
    out = {}
    for name in ("torch", "torchxrayvision", "numpy", "scipy", "Pillow"):
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def _code_sha256() -> str:
    """Hash of the code that produces masks (this module and ``p1_data.segmentation``),
    with line endings normalised so a CRLF checkout gives the same value."""
    from p1_data import segmentation

    digest = hashlib.sha256()
    for module_file in (Path(__file__), Path(segmentation.__file__)):
        digest.update(module_file.name.encode("utf-8") + b"\0")
        digest.update(module_file.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return digest.hexdigest()


def _ids_sha256(frame: pd.DataFrame) -> str:
    """Hash of the ordered ``image_id`` list a run selects (``--limit`` takes the first N)."""
    ok = frame[frame.decode_status.astype(str) == "ok"]
    return hashlib.sha256("\n".join(ok.image_id.astype(str)).encode("utf-8")).hexdigest()


class ResumeLocked(RuntimeError):
    pass


class _ResumeLock:
    """Exclusive lock for the fixed ``--resume`` staging folder (one run at a time)."""

    def __init__(self, path: Path):
        self.path = path
        self.held = False

    def __enter__(self) -> "_ResumeLock":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            raise ResumeLocked(
                f"{self.path.as_posix()} exists: another --resume run is using the staging folder. If no run "
                "is active (for example after a crash), delete the lock file and start again") from None
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(json.dumps({"pid": os.getpid(),
                                     "started": datetime.now(timezone.utc).isoformat(timespec="seconds")}) + "\n")
        self.held = True
        return self

    def __exit__(self, *exc: object) -> None:
        if self.held:
            self.path.unlink(missing_ok=True)


def _positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid int value: {text!r}") from None
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be a positive integer, got {value}")
    return value


def main(argv: list[str] | None = None, *, segmenter: Any = None, weights_sha256: str | None = None) -> int:
    """Run P1-08. ``segmenter``/``weights_sha256`` are for offline tests (a stub model);
    without them the pretrained PSPNet is loaded from an existing local weights file."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--version", default=STORE_VERSION,
                        help="C04 store version the masks are made from and written beside (default v0)")
    parser.add_argument("--c01", type=Path, help="default data/splits/tbx11k_splits_v0.csv (v0 only)")
    parser.add_argument("--c04-manifest", type=Path, help="default data/processed/<version>/manifest.parquet")
    parser.add_argument("--c04-report", type=Path,
                        help="C04 validation report holding the expected manifest_content_sha256 "
                             "(default artifacts/p1/c04_<version>_validation.json)")
    parser.add_argument("--c04-pixel-digest", required=True,
                        help="expected C04 raw-pixel digest (docs/p1_c04_v0_pixel_digest_note.md)")
    parser.add_argument("--report", type=Path, help="default artifacts/p1/c05_masks_<version>_validation.json")
    parser.add_argument("--cache-dir", type=Path, default=None,
                        help="directory that already holds the PSPNet weights (never downloaded)")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--force", action="store_true",
                        help="replace existing masks whose content differs (never needed for a rerun)")
    parser.add_argument("--limit", type=_positive_int, default=None, metavar="N",
                        help="benchmark: segment and validate at most N C04 ok images (first N in manifest "
                             "order), publish nothing, and write the report to <report>.LIMITED.json")
    parser.add_argument("--resume", action="store_true",
                        help="keep per-image results in a fixed staging folder if the run is interrupted, and "
                             "reuse the ones that revalidate when the same run (same inputs and settings) is "
                             "started again; promotion still needs the full validation")
    args = parser.parse_args(argv)
    if args.limit is not None and args.force:
        parser.error("--force cannot be used with --limit: a limited run never publishes")
    try:
        store_label(args.version)
    except ValueError as exc:
        parser.error(str(exc))
    if args.c01 is None:
        if args.version != STORE_VERSION:
            parser.error(f"--version {args.version} needs --c01 (the C01 file that store was built from)")
        args.c01 = Path("data/splits/tbx11k_splits_v0.csv")
    args.c04_manifest = args.c04_manifest or Path("data") / "processed" / args.version / "manifest.parquet"
    args.c04_report = args.c04_report or Path(f"artifacts/p1/c04_{args.version}_validation.json")
    args.report = args.report or Path(f"artifacts/p1/c05_masks_{args.version}_validation.json")

    project = args.project_root.resolve()
    c04_path = project / args.c04_manifest
    c04 = conform(pd.read_parquet(c04_path))
    c01 = pd.read_csv(project / args.c01, dtype={"image_id": str, "split": str})
    c04_file_hash_before = file_sha256(c04_path)
    dataset_dirs = sorted(set(c04.dataset.astype(str)))
    if len(dataset_dirs) != 1:
        parser.error("one dataset per run is supported")

    # 1. Re-verify the C04 input before any segmentation.
    expected_content = json.loads((project / args.c04_report).read_text(encoding="utf-8"))["manifest_content_sha256"]
    observed_content = manifest_content_sha256(c04)
    observed_pixels = pixel_digest(store_pixel_hashes(c04, project))
    if observed_content != expected_content or observed_pixels != args.c04_pixel_digest:
        say(f"C04 {args.version} does not match its recorded hashes "
            f"(content {'ok' if observed_content == expected_content else 'MISMATCH'}, "
            f"pixels {'ok' if observed_pixels == args.c04_pixel_digest else 'MISMATCH'}); nothing was segmented",
            stream=sys.stderr)
        return 3

    if segmenter is None:
        segmenter, weights_sha256 = load_pspnet(args.cache_dir)
    elif not weights_sha256:
        parser.error("an injected segmenter needs weights_sha256")
    ok_rows = c04[c04.decode_status.astype(str) == "ok"]
    run_c04 = c04 if args.limit is None else ok_rows.head(args.limit)
    with configure_determinism(args.threads):  # torch settings restored when the build ends
        if not args.resume:
            return _run(args, project, c04_path, c04, c01, c04_file_hash_before, dataset_dirs, observed_content,
                        observed_pixels, segmenter, weights_sha256, ok_rows, run_c04)
        try:
            with _ResumeLock(project / "data" / "processed" / f".staging-masks-{SEG_VERSION}-resume.lock"):
                return _run(args, project, c04_path, c04, c01, c04_file_hash_before, dataset_dirs,
                            observed_content, observed_pixels, segmenter, weights_sha256, ok_rows, run_c04)
        except ResumeLocked as exc:
            say(str(exc), stream=sys.stderr)
            return 4


def _run(args: argparse.Namespace, project: Path, c04_path: Path, c04: pd.DataFrame, c01: pd.DataFrame,
         c04_file_hash_before: str, dataset_dirs: list[str], observed_content: str, observed_pixels: str,
         segmenter: Any, weights_sha256: str, ok_rows: pd.DataFrame, run_c04: pd.DataFrame) -> int:
    resume_dir, resume_info, build_stats = None, None, {}
    if args.resume:
        # Everything that determines the staged results. Staging is reused only if this matches exactly.
        fingerprint = {"seg_version": SEG_VERSION, "seg_model": SEG_MODEL, "torchxrayvision_pinned": XRV_VERSION,
                       "seg_threshold": SEG_THRESHOLD, "min_component_px": MIN_COMPONENT_PX,
                       "connectivity": CONNECTIVITY, "seg_weights_sha256": weights_sha256,
                       "c04_manifest_content_sha256": observed_content, "c04_pixel_digest": observed_pixels,
                       "c01_sha256": file_sha256(project / args.c01), "limit": args.limit,
                       "selected_ids_sha256": _ids_sha256(run_c04), "threads": args.threads,
                       "packages": _package_versions(), "code_sha256": _code_sha256()}
        staging = project / "data" / "processed" / f".staging-masks-{SEG_VERSION}-resume"
        resume_dir = staging / ".resume"
        try:
            matches = json.loads((resume_dir / "run.json").read_text(encoding="utf-8")) == fingerprint
        except (OSError, ValueError):
            matches = False
        state = "matched" if matches else "none"
        if not matches:
            if staging.exists():
                state = "discarded"
                say(f"{staging.name}: staged results are from a different run or unreadable; discarding them "
                    "and starting over", stream=sys.stderr)
                try:
                    shutil.rmtree(staging)
                except OSError as exc:
                    say(f"could not remove {staging.as_posix()} ({exc.__class__.__name__}); close any program "
                        "using it and start again. Nothing was segmented", stream=sys.stderr)
                    return 4
            atomic_write_text(resume_dir / "run.json", json.dumps(fingerprint, indent=2, sort_keys=True) + "\n")
        resume_info = {"staging_matched_this_run": matches, "staging_state": state}
    else:
        staging = project / "data" / "processed" / f".staging-masks-{SEG_VERSION}-{uuid.uuid4().hex[:8]}"
    keep_staging = False
    try:
        started = time.perf_counter()
        manifest = build_masks(run_c04, model=segmenter, weights_sha256=weights_sha256, c04_root=project,
                               out_root=staging, resume_dir=resume_dir, stats=build_stats, version=args.version)
        segment_seconds = time.perf_counter() - started
        if resume_info is not None:
            resume_info.update(build_stats)
        manifest_rel = mask_manifest_rel(args.version)
        staged_manifest = staging / manifest_rel
        staged_manifest.parent.mkdir(parents=True, exist_ok=True)
        conform_masks(manifest).to_parquet(staged_manifest, index=False)
        report = validate_masks(manifest, run_c04, c01, out_root=staging, c04_root=project, model=segmenter,
                                determinism_ids=determinism_sample(run_c04), version=args.version)
        persisted_ok = (mask_manifest_content_sha256(pd.read_parquet(staged_manifest))
                        == mask_manifest_content_sha256(manifest))
        report["checks"].append({"check": "persisted manifest re-reads with identical content", "pass": persisted_ok})
        report["all_pass"] = bool(report["all_pass"] and persisted_ok)
        report = {
            "task": "P1-08", "output": "lung masks (C05 mask part only; draft fields, not the C05 contract)",
            "settings": {"seg_model": SEG_MODEL, "torchxrayvision_pinned": XRV_VERSION,
                         "seg_threshold": SEG_THRESHOLD, "rule": "sigmoid(logit) > threshold on Left Lung or Right Lung",
                         "min_component_px": MIN_COMPONENT_PX, "connectivity": CONNECTIVITY,
                         "seg_weights_sha256": weights_sha256, "threads": args.threads},
            "c04_manifest_file": args.c04_manifest.as_posix(),
            "c04_manifest_content_sha256": observed_content, "c04_pixel_digest": observed_pixels,
            "c01_file": args.c01.as_posix(), "c01_sha256": file_sha256(project / args.c01),
            "mask_manifest_file": manifest_rel.as_posix(),
            "mask_manifest_content_sha256": mask_manifest_content_sha256(manifest),
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "coverage_note": (f"Covers the C04 {args.version} images only "
                              "(8,400 TBX11K train+val in the real store); "
                              "the 2,800 official test images are missing and are not represented."),
            "reproducibility": {**environment(), "packages_segmentation": _package_versions()},
            "descriptive": describe(manifest),
            **({"limited_run": {
                "limit": args.limit, "eligible_ok_images": int(len(ok_rows)), "processed": int(len(manifest)),
                "selection": "first N C04 ok rows in manifest order",
                "segmentation_seconds": round(segment_seconds, 3),
                "segmented": int(build_stats.get("segmented", 0)), "reused": int(build_stats.get("reused", 0)),
                "seconds_per_image": (round(segment_seconds / build_stats["segmented"], 3)
                                      if build_stats.get("segmented") else None),
                "timing_note": "seconds_per_image divides by newly segmented images only (reused ones excluded)",
                "note": ("benchmark only: coverage and determinism checks cover the processed images only; "
                         "masks were validated in staging and discarded, and nothing was published"),
            }} if args.limit is not None else {}),
            **({"resume": resume_info} if resume_info is not None else {}),
            **report,
        }
        for item in report["checks"]:
            say(("PASS " if item["pass"] else "FAIL ") + item["check"])
        report_path = project / args.report
        if args.limit is not None:
            report_path = report_path.with_name(f"{report_path.stem}.LIMITED{report_path.suffix}")
        if not report["all_pass"]:
            report["publish"] = "not published: validation failed"
            failed = failed_report_path(report_path)
            atomic_write_text(failed, json.dumps(report, indent=2, ensure_ascii=False) + "\n")
            say(f"validation failed; masks and {args.report.as_posix()} were not touched; "
                f"see {failed.as_posix()}", stream=sys.stderr)
            return 1
        if args.limit is not None:
            report["publish"] = f"not published: limited run (--limit {args.limit})"
        else:
            rel_dir = Path(mask_rel_path(dataset_dirs[0], "x", args.version)).parent
            try:
                report["publish"] = promote(staging / rel_dir, staged_manifest, project / rel_dir,
                                            project / manifest_rel, force=args.force)
            except ArtifactConflict as exc:
                say(str(exc), stream=sys.stderr)
                if args.resume:  # validated masks: keep them so a rerun with --force needs no segmentation
                    keep_staging = True
                    say("staged masks kept; rerun with --resume --force to publish them", stream=sys.stderr)
                return 2
            report["mask_manifest_file_sha256"] = file_sha256(project / manifest_rel)
    except BaseException:
        keep_staging = args.resume  # interrupted: keep per-image results for a later --resume
        raise
    finally:
        if not keep_staging:
            shutil.rmtree(staging, ignore_errors=True)

    c04_unchanged = file_sha256(c04_path) == c04_file_hash_before
    report["checks"].append({"check": "C04 manifest file unchanged by the run", "pass": c04_unchanged})
    report["all_pass"] = bool(report["all_pass"] and c04_unchanged)
    atomic_write_text(report_path, json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    say(json.dumps({k: report[k] for k in ("n_rows", "rows_by_split", "mask_manifest_content_sha256",
                                             "publish", "all_pass", "limited_run", "resume") if k in report},
                    indent=2))
    return 0 if c04_unchanged else 1


if __name__ == "__main__":
    sys.exit(main())
