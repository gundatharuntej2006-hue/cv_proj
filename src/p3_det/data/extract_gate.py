"""P3-06: data gate for a private Kaggle extract, run at the start of every training session.

The extract may hold only C01 train/development images: C04, the CLAHE store (``c04.clahe``, which
must list exactly the C04 images and agree with C04's CLAHE columns), C05 and every C06 file in the
release index must list only those IDs. Every file under the data root must be the index, a file it
lists, a C04 image or a declared ``other_files`` entry (NOTICE, hash manifest), with no symlink or
junction anywhere under it; each image file must
match its C04 SHA-256; and the C04 pixel digest over the ``decode_status == "ok"`` rows (as P1
computes it) must equal the 64-hex ``pixel_digest`` the index carries on ``c04``. Reports and errors
give counts only, never IDs.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import stat
from pathlib import Path

import numpy as np

from .config import DataPaths

OPEN_IDS_SPLITS = ("train", "development")
IMAGE_COLUMNS = {"path_img512": "sha256_img512", "path_img512_clahe": "sha256_img512_clahe"}


def _file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


_MOUNT_POINT = getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", 0xA0000003)    # a Windows junction


def _is_link(path: Path) -> bool:
    if path.is_symlink():
        return True
    isjunction = getattr(os.path, "isjunction", None)           # Python 3.12+; junctions are Windows only
    if isjunction is not None:
        return isjunction(path)
    try:                                                         # Python 3.11: read the reparse tag directly
        return getattr(os.lstat(path), "st_reparse_tag", 0) == _MOUNT_POINT
    except OSError:
        return False


def walk_files(root: Path) -> set[Path]:
    """Every file under ``root``, without following links; refuses any symlink or junction below it."""
    files, links = set(), 0
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        linked = {name for name in (*dirnames, *filenames) if _is_link(Path(dirpath) / name)}
        links += len(linked)
        dirnames[:] = [name for name in dirnames if name not in linked]   # never walk into a link
        files.update((Path(dirpath) / name).resolve() for name in filenames)
    if links:
        raise ValueError(f"the data root holds {links} symlinks or junctions; upload real files only")
    return files


def pixel_digest(paths_by_id: dict) -> str:
    """P1's C04 pixel digest (src/p1_data/store.py): sorted ``image_id,pixel_sha256`` lines."""
    from PIL import Image

    lines = []
    for image_id in sorted(paths_by_id):
        with Image.open(paths_by_id[image_id]) as im:
            array = np.ascontiguousarray(np.asarray(im))
        if array.shape != (512, 512) or array.dtype != np.uint8:
            raise ValueError("C04 images must be uint8[512,512]")
        lines.append(f"{image_id},{hashlib.sha256(b'uint8[512,512]:' + array.tobytes()).hexdigest()}\n")
    return hashlib.sha256("".join(lines).encode("utf-8")).hexdigest()


def verify_extract(paths: DataPaths, *, clahe: bool) -> dict:
    """Refuse an extract that is not exactly C01 train/development; return counts and the pixel digest."""
    from .dataset import _read_parquet

    if paths.release is None:
        raise ValueError("The Kaggle data gate needs a P1 release index")
    with paths.open_splits() as split_csv:
        rows = list(csv.DictReader(split_csv))
    allowed = {row["image_id"] for row in rows if row.get("split") in OPEN_IDS_SPLITS}
    if len(allowed) != len(rows):
        raise ValueError("C01 extract has rows outside train/development or duplicate image IDs")
    counts = {"c01_train_development": len(allowed)}

    def outside(name: str, ids: list[str]) -> None:
        bad = sum(1 for image_id in ids if image_id not in allowed)
        if bad:
            raise ValueError(f"{name} lists {bad} images outside C01 train/development")

    manifest = _read_parquet(paths.manifest_source())
    ids = [row["image_id"] for row in manifest]
    if len(set(ids)) != len(ids):
        raise ValueError("C04 lists an image more than once")
    outside("C04", ids)
    counts["c04_rows"] = len(ids)
    clahe_store = None
    for key in sorted(paths.release.files):
        if key == "c04.clahe":
            clahe_store = _read_parquet(paths.parquet_source(key, paths.release.entry(paths.root, key)[0]))
            clahe_ids = [row["image_id"] for row in clahe_store]
            outside("C04 CLAHE", clahe_ids)
            if len(set(clahe_ids)) != len(clahe_ids) or set(clahe_ids) != set(ids):
                raise ValueError("the CLAHE store does not list the same images as C04")
            counts["c04_clahe_rows"] = len(clahe_ids)
        elif key == "c05":
            roi_ids = [row["image_id"] for row in _read_parquet(paths.parquet_source("c05", paths.lung_roi))]
            outside("C05", roi_ids)
            counts["c05_rows"] = len(roi_ids)
        elif key.startswith("c06."):
            doc = json.loads(paths.source_bytes(key, paths.release.entry(paths.root, key)[0]))
            outside(f"C06 {key[4:]}", [image["file_name"] for image in doc["images"]])
            counts[f"{key}_images"] = len(doc["images"])

    expected = {}
    for column, hash_column in IMAGE_COLUMNS.items():
        needed = column == ("path_img512_clahe" if clahe else "path_img512")
        for row in manifest:
            if not row.get(column):
                if needed and row.get("decode_status") == "ok":
                    raise ValueError(f"C04 has readable rows without {column}")
                continue
            digest = row.get(hash_column)
            if needed and not (isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest)):
                raise ValueError(f"C04 has no per-image {hash_column} for the images this run uses")
            expected[(paths.root / row[column]).resolve()] = (row["image_id"], column, digest)
    if clahe_store is not None:
        by_path = {}
        for row in clahe_store:
            if row.get("decode_status") == "ok":
                by_path[(paths.root / row["path_img512"]).resolve()] = (row["image_id"], "c04.clahe",
                                                                       row.get("sha256_img512"))
        listed = {path: value for path, value in expected.items() if value[1] == "path_img512_clahe"}
        if listed and (listed.keys() != by_path.keys() or any(
                iid != by_path[path][0] or (digest and digest != by_path[path][2])
                for path, (iid, _, digest) in listed.items())):
            raise ValueError("the CLAHE store and the C04 CLAHE columns differ")
        for path, value in by_path.items():               # the store's hashes cover every CLAHE file
            if not (expected.get(path) or (None, None, None))[2]:
                expected[path] = value

    root = paths.root.resolve()
    allowed = set(expected) | {paths.release.path.resolve()}
    allowed |= {paths.release.entry(paths.root, key)[0] for key in paths.release.files}
    for rel in paths.release.other_files:
        target = (root / rel).resolve()
        if Path(rel).anchor or not target.is_relative_to(root):
            raise ValueError("other_files must be relative paths under the data root")
        allowed.add(target)
    present = walk_files(root)
    unlisted = present - allowed
    if unlisted:
        raise ValueError(f"the data root holds {len(unlisted)} files that the release index does not list")
    missing = expected.keys() - present
    if missing:
        raise ValueError(f"{len(missing)} C04 images are missing from the extract")
    mismatched = sum(1 for path, (_, _, digest) in expected.items()
                     if digest and _file_sha256(path) != digest)
    if mismatched:
        raise ValueError(f"{mismatched} image files differ from their C04 SHA-256")
    counts["image_files"] = len(expected)
    counts["image_files_hash_checked"] = sum(1 for _, _, digest in expected.values() if digest)

    recorded = paths.release.files["c04"].get("pixel_digest")
    recorded = recorded.get("value") if isinstance(recorded, dict) else recorded
    if not (isinstance(recorded, str) and re.fullmatch(r"[0-9a-f]{64}", recorded)):
        raise ValueError("the release index has no 64-hex C04 pixel digest on c04")
    ok = {row["image_id"] for row in manifest if row.get("decode_status") == "ok"}
    digest = pixel_digest({image_id: path for path, (image_id, column, _) in expected.items()
                           if column == "path_img512" and image_id in ok})
    if recorded != digest:
        raise ValueError("C04 pixel digest differs from the release index")
    return {"counts": counts, "c04_pixel_digest": digest, "pixel_digest_matches_index": True}
