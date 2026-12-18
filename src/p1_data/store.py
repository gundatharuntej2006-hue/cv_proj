"""P1-06a: C04 image store writer and validator (``img512``; optional CLAHE store).

C04 SCHEMA STATUS: DRAFT / PENDING ALL-TEAM APPROVAL. ``C04_DRAFT_SCHEMA`` below is a
P1 proposal (see ``docs/p1_c04_schema_draft.md``); it is not an approved contract and
is deliberately *not* placed under ``contracts/`` or ``src/tbcore/``.

Scope decisions for this version:
* No ``path_img512_clahe`` column (D08 is not locked by P2). On request, a CLAHE-on image
  set is built as a *separate store* with the same schema, its own manifest and its own
  pixel digest, under ``data/processed/<version>-clahe/`` (``CLAHE_PARAMS``).
* The store version (``v0`` by default, ``v1`` after C01 v1) is an argument; it names the
  output directory and the ``store_version`` value.
* One manifest row per C01 row, except ``excluded_duplicate`` rows (C01 v1), which have no
  image in C04; ``split`` is copied from C01 for joinability.
* Images are written with PIL from a bare ``uint8`` array, so PNGs carry no
  ancillary/metadata chunks; DICOM sources are stripped by ``standardise``.
* Output (images + manifest) lives under git-ignored ``data/processed/<version>/``.
"""

from __future__ import annotations

import hashlib
import io
import re
import struct
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from PIL import Image

from p1_data.ingest import SIZE, apply_clahe, standardise
# TA-36: the canonical hashing rules live in tbcore.hashing; re-exported for existing callers.
from tbcore.hashing import file_sha256, pixel_digest, pixel_sha256  # noqa: F401

STORE_VERSION = "v0"  # default; C04 v1 passes version="v1"
EXCLUDED = "excluded_duplicate"  # C01 v1 rows with no C04 image
CLAHE_SUFFIX = "-clahe"
# The settings of p1_data.ingest.apply_clahe (P2 preregistration); recorded in every CLAHE report.
CLAHE_PARAMS = {"function": "p1_data.ingest.apply_clahe", "library": "opencv createCLAHE",
                "clip_limit": 2.0, "tile_grid_size": [8, 8],
                "order": "after standardise (decode, greyscale, 512x512 resize); before any lung crop"}
_VERSION = re.compile(r"v\d+(?:\.\d+)?")
SCHEMA_STATUS = "DRAFT / PENDING ALL-TEAM APPROVAL"
DATASETS = ("tbx11k", "shenzhen", "montgomery", "fallback")
# external_test: Shenzhen/Montgomery rows (C02), written only by p1_data.external_store under the P4 token.
SPLITS = ("train", "development", "calibration", "internal_test", "challenge_test", "external_test")
SRC_FORMATS = ("png", "jpg", "dicom", "unknown")
DECODE_STATUSES = ("ok", "unreadable")
_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")
_HEX64 = re.compile(r"[0-9a-f]{64}")
# Only these PNG chunks may appear: no tEXt/iTXt/zTXt/eXIf/tIME etc. can carry PHI.
ALLOWED_PNG_CHUNKS = frozenset({b"IHDR", b"IDAT", b"IEND"})

# field -> (pandas dtype, required/non-null, rule). Mirrors docs/p1_c04_schema_draft.md.
C04_DRAFT_SCHEMA: dict[str, tuple[str, bool, str]] = {
    "image_id": ("string", True, "unique; [A-Za-z0-9_-]{1,64}; equals C01 image_id"),
    "dataset": ("string", True, f"one of {DATASETS}"),
    "split": ("string", True, f"one of {SPLITS}; equals C01 split for image_id"),
    "src_rel_path": ("string", True, "POSIX path relative to the raw root; equals C01 rel_path"),
    "src_sha256": ("string", True, "64 lowercase hex; SHA-256 of the raw source file bytes"),
    "src_format": ("string", True, f"one of {SRC_FORMATS}"),
    "orig_h": ("int32", True, ">0 if decode_status=ok else 0"),
    "orig_w": ("int32", True, ">0 if decode_status=ok else 0"),
    "decode_status": ("string", True, f"one of {DECODE_STATUSES}"),
    "error_msg": ("string", True, "'' if ok; ingest error code if unreadable (no paths/PHI)"),
    "phi_tags_removed": ("int32", True, ">=0; DICOM identity elements deleted on ingest"),
    "path_img512": ("string", True,
                    "if ok: data/processed/<store_version>/<dataset>/img512/<image_id>.png; '' if unreadable"),
    "sha256_img512": ("string", True, "if ok: 64 lowercase hex of the PNG bytes; '' if unreadable"),
    # Pipeline provenance (which store/preprocessing build wrote the pixels), NOT the
    # schema version: the C04 draft schema itself carries no version field yet.
    "store_version": ("string", True, "the store built (e.g. 'v0', 'v1', 'v1-clahe'); identical in every row"),
}
COLUMNS = list(C04_DRAFT_SCHEMA)


def store_pixel_hashes(manifest: pd.DataFrame, project_root: str | Path) -> dict[str, str]:
    """Read-only: per-image pixel hashes of an existing store's decoded PNGs."""
    project_root = Path(project_root).resolve()
    hashes = {}
    for image_id, status, rel in zip(manifest.image_id, manifest.decode_status, manifest.path_img512):
        if status == "ok":
            with Image.open(_contained(project_root, str(rel))) as image:
                hashes[str(image_id)] = pixel_sha256(np.asarray(image))
    return hashes


def encode_png(img512: np.ndarray) -> bytes:
    """Deterministic, metadata-free PNG encoding of a ``uint8[512,512]`` array."""
    if img512.shape != (SIZE, SIZE) or img512.dtype != np.uint8:
        raise ValueError("img512 must be uint8[512,512]")
    buffer = io.BytesIO()
    Image.fromarray(img512, mode="L").save(buffer, format="PNG", optimize=False)
    return buffer.getvalue()


def png_chunk_types(data: bytes) -> list[bytes]:
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not a PNG")
    types, pos = [], 8
    while pos < len(data):
        length, kind = struct.unpack(">I4s", data[pos:pos + 8])
        types.append(kind)
        pos += 12 + length
    return types


def _contained(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError("path escapes its root")
    return path


def store_label(version: str = STORE_VERSION, clahe: bool = False) -> str:
    """Directory and ``store_version`` value: ``v1``, or ``v1-clahe`` for the CLAHE store."""
    if not isinstance(version, str) or not _VERSION.fullmatch(version):
        raise ValueError(f"store version must look like v0, v1 or v1.1: {version!r}")
    return version + (CLAHE_SUFFIX if clahe else "")


def img512_rel_path(dataset: str, image_id: str, label: str = STORE_VERSION) -> str:
    return f"data/processed/{label}/{dataset}/img512/{image_id}.png"


def stored_rows(c01: pd.DataFrame) -> pd.DataFrame:
    """The C01 rows that C04 holds: every row except ``excluded_duplicate``."""
    return c01[c01.split.astype(str) != EXCLUDED]


def build_store(c01: pd.DataFrame, *, raw_root: str | Path, project_root: str | Path,
                dataset: str = "tbx11k", pixel_hashes: dict[str, str] | None = None,
                version: str = STORE_VERSION, clahe: bool = False) -> pd.DataFrame:
    """Standardise every stored C01 row and write its PNG; return the C04 draft manifest.

    If ``pixel_hashes`` is given, it is filled with ``image_id -> pixel_sha256`` for
    every decoded image (not stored in the manifest; the draft schema is unchanged).
    With ``clahe``, ``ingest.apply_clahe`` is applied after standardising and the store
    is labelled ``<version>-clahe``; pixel hashes are then of the CLAHE pixels.
    """
    if dataset not in DATASETS:
        raise ValueError(f"unsupported dataset key: {dataset}")
    label = store_label(version, clahe)
    raw_root, project_root = Path(raw_root).resolve(), Path(project_root).resolve()
    rows: list[dict[str, object]] = []
    kept = stored_rows(c01)
    for image_id, rel_path, split in zip(kept.image_id.astype(str), kept.rel_path.astype(str),
                                         kept.split.astype(str)):
        if not _ID.fullmatch(image_id):
            raise ValueError("image_id must be a safe 1-64 character identifier")
        source = _contained(raw_root, rel_path)
        decoded = standardise(source)
        ok = decoded.status == "OK"
        out_rel, digest = "", ""
        if ok:
            pixels = apply_clahe(decoded.img512) if clahe else decoded.img512
            data = encode_png(pixels)
            out_rel = img512_rel_path(dataset, image_id, label)
            target = _contained(project_root, out_rel)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            digest = hashlib.sha256(data).hexdigest()
            if pixel_hashes is not None:
                pixel_hashes[image_id] = pixel_sha256(pixels)
        rows.append({
            "image_id": image_id, "dataset": dataset, "split": split,
            "src_rel_path": Path(rel_path).as_posix(),
            "src_sha256": file_sha256(source) if source.is_file() else "",
            "src_format": decoded.src_format,
            "orig_h": (decoded.orig_h or 0) if ok else 0, "orig_w": (decoded.orig_w or 0) if ok else 0,
            "decode_status": "ok" if ok else "unreadable", "error_msg": decoded.error or "",
            "phi_tags_removed": decoded.phi_tags_removed,
            "path_img512": out_rel, "sha256_img512": digest, "store_version": label,
        })
    return conform(pd.DataFrame(rows, columns=COLUMNS))


def conform(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.astype({name: spec[0] for name, spec in C04_DRAFT_SCHEMA.items()})[COLUMNS]


def write_manifest(frame: pd.DataFrame, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    conform(frame).to_parquet(path, index=False)


def manifest_content_sha256(frame: pd.DataFrame) -> str:
    """Hash of the manifest *content* (CSV, LF, sorted by image_id); format-independent."""
    canonical = conform(frame).sort_values("image_id").to_csv(index=False, lineterminator="\n")
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def validate_store(manifest: pd.DataFrame, c01: pd.DataFrame, *, raw_root: str | Path,
                   project_root: str | Path, rerun: bool = False,
                   expected_pixel_digest: str | None = None, version: str = STORE_VERSION,
                   clahe: bool = False) -> dict[str, object]:
    """Check the manifest against the draft schema, C01 and the files on disk.

    With ``expected_pixel_digest``, the decoded PNG pixels are also hashed and their
    aggregate must equal it (adds one check and a ``pixel_digest`` report field).
    ``version`` and ``clahe`` name the store being checked (see ``build_store``).
    """
    label = store_label(version, clahe)
    c01 = stored_rows(c01)
    raw_root, project_root = Path(raw_root).resolve(), Path(project_root).resolve()
    checks: list[dict[str, object]] = []

    def check(name: str, passed: bool, detail: object = None) -> None:
        checks.append({"check": name, "pass": bool(passed), **({"detail": detail} if detail else {})})

    check("columns match draft schema exactly", list(manifest.columns) == COLUMNS,
          sorted(set(manifest.columns) ^ set(COLUMNS)) or None)
    check("dtypes match draft schema",
          all(str(manifest[c].dtype) == C04_DRAFT_SCHEMA[c][0] for c in COLUMNS if c in manifest))
    check("no nulls in required fields",
          not manifest[[c for c, s in C04_DRAFT_SCHEMA.items() if s[1] and c in manifest]].isna().any().any())
    check("image_id unique", manifest.image_id.is_unique)

    c01_ids, m_ids = set(c01.image_id.astype(str)), set(manifest.image_id.astype(str))
    check("exactly one manifest row per C01 row",
          len(manifest) == len(c01) and c01_ids == m_ids,
          {"missing": len(c01_ids - m_ids), "extra": len(m_ids - c01_ids)})
    joined = manifest.merge(c01[["image_id", "rel_path", "split"]].astype(str), on="image_id", how="left")
    check("split equals C01 split", joined.split_x.astype(str).eq(joined.split_y).all())
    check("src_rel_path equals C01 rel_path", joined.src_rel_path.astype(str).eq(joined.rel_path).all())
    check("enumerations valid",
          manifest.dataset.isin(DATASETS).all() and manifest.split.isin(SPLITS).all()
          and manifest.src_format.isin(SRC_FORMATS).all() and manifest.decode_status.isin(DECODE_STATUSES).all()
          and manifest.store_version.eq(label).all())

    versions = sorted(manifest.store_version.astype(str).unique())
    check("store_version identical across all rows", len(versions) == 1, versions if len(versions) > 1 else None)

    ok = manifest.decode_status.eq("ok")
    bad = manifest[~ok]
    check("all images decoded", bool(ok.all()), {"count": int(len(bad))} if len(bad) else None)
    check("ok rows: path pattern, hex hash, dims > 0",
          all(p == img512_rel_path(d, i, label) for p, d, i in zip(manifest.path_img512[ok], manifest.dataset[ok],
                                                                   manifest.image_id[ok]))
          and manifest.sha256_img512[ok].str.fullmatch(_HEX64.pattern).all()
          and (manifest.orig_h[ok] > 0).all() and (manifest.orig_w[ok] > 0).all()
          and manifest.error_msg[ok].eq("").all())
    check("unreadable rows: empty path/hash, zero dims, error code",
          bad.path_img512.eq("").all() and bad.sha256_img512.eq("").all()
          and bad.orig_h.eq(0).all() and bad.orig_w.eq(0).all() and bad.error_msg.ne("").all())
    check("phi_tags_removed >= 0", (manifest.phi_tags_removed >= 0).all())

    src_mismatch, out_problems, chunk_problems, rerun_mismatch = [], [], [], []
    decoded_pixels: dict[str, str] = {}
    for row in manifest.itertuples(index=False):
        source = _contained(raw_root, row.src_rel_path)
        if not source.is_file() or file_sha256(source) != row.src_sha256:
            src_mismatch.append(row.image_id)
        if row.decode_status != "ok":
            continue
        target = _contained(project_root, row.path_img512)
        if not target.is_file():
            out_problems.append(row.image_id)
            continue
        data = target.read_bytes()
        if hashlib.sha256(data).hexdigest() != row.sha256_img512:
            out_problems.append(row.image_id)
            continue
        with Image.open(io.BytesIO(data)) as image:
            image.load()
            if image.mode != "L" or image.size != (SIZE, SIZE) or image.info:
                out_problems.append(row.image_id)
            array = np.asarray(image)
        if array.dtype != np.uint8 or array.shape != (SIZE, SIZE):
            out_problems.append(row.image_id)
        elif expected_pixel_digest is not None:
            decoded_pixels[str(row.image_id)] = pixel_sha256(array)
        if set(png_chunk_types(data)) - ALLOWED_PNG_CHUNKS:
            chunk_problems.append(row.image_id)
        if rerun:
            again = standardise(source)
            if again.status != "OK" or hashlib.sha256(encode_png(
                    apply_clahe(again.img512) if clahe else again.img512)).hexdigest() != row.sha256_img512:
                rerun_mismatch.append(row.image_id)
    check("source files present and src_sha256 matches", not src_mismatch, {"count": len(src_mismatch)} if src_mismatch else None)
    check("outputs exist, hash matches, uint8[512,512] mode L", not out_problems, {"count": len(out_problems)} if out_problems else None)
    check("PNG outputs carry no metadata chunks (IHDR/IDAT/IEND only)", not chunk_problems,
          {"count": len(chunk_problems)} if chunk_problems else None)
    if rerun:
        check("deterministic rerun: re-standardised bytes hash identically", not rerun_mismatch,
              {"count": len(rerun_mismatch)} if rerun_mismatch else None)
    observed_pixel_digest = None
    if expected_pixel_digest is not None:
        observed_pixel_digest = pixel_digest(decoded_pixels)
        check("decoded PNG pixels match standardised pixels (pixel digest)",
              observed_pixel_digest == expected_pixel_digest and len(decoded_pixels) == int(ok.sum()))

    store_dirs = {project_root / f"data/processed/{label}/{d}/img512" for d in manifest.dataset.unique()}
    on_disk = {p.relative_to(project_root).as_posix() for d in store_dirs if d.is_dir() for p in d.glob("*.png")}
    orphans = sorted(on_disk - set(manifest.path_img512[ok]))
    check("no orphan PNGs in the store directory", not orphans, {"count": len(orphans)} if orphans else None)

    extra = {} if observed_pixel_digest is None else {
        "pixel_digest": observed_pixel_digest, "pixel_hashed_images": len(decoded_pixels)}
    return {
        **extra,
        "schema_status": SCHEMA_STATUS, "store_version": label, "n_rows": int(len(manifest)),
        "rows_by_split": {k: int(v) for k, v in manifest.split.value_counts().items()},
        "decode_status": {k: int(v) for k, v in manifest.decode_status.value_counts().items()},
        "src_format": {k: int(v) for k, v in manifest.src_format.value_counts().items()},
        "phi_tags_removed_total": int(manifest.phi_tags_removed.sum()),
        "checks": checks, "all_pass": all(c["pass"] for c in checks),
    }


def compare_to_previous(manifest: pd.DataFrame, previous: pd.DataFrame) -> dict[str, object]:
    """C04 refresh check: the new store has the previous store's pixels, only splits may change.

    Every new row must exist in ``previous`` with the same source hash, decode result,
    dimensions and PNG hash; rows of the previous store that are missing from the new one
    (C01 v1 ``excluded_duplicate`` images) are counted. Counts only, never image IDs.
    """
    same = ["src_sha256", "src_format", "orig_h", "orig_w", "decode_status", "sha256_img512"]
    old = conform(previous).set_index("image_id")
    new = conform(manifest).set_index("image_id")
    missing = new.index.difference(old.index)
    shared = new.index.intersection(old.index)
    differs = int((new.loc[shared, same] != old.loc[shared, same]).any(axis=1).sum())
    moved = int((new.loc[shared, "split"] != old.loc[shared, "split"]).sum())
    checks = [
        {"check": "refresh: every image is in the previous store", "pass": len(missing) == 0,
         **({"detail": {"not_in_previous": int(len(missing))}} if len(missing) else {})},
        {"check": "refresh: source and pixels identical to the previous store (only split may change)",
         "pass": differs == 0, **({"detail": {"rows_differing": differs}} if differs else {})},
    ]
    return {"n_split_changed": moved, "n_dropped": int(len(old.index.difference(new.index))),
            "checks": checks}
