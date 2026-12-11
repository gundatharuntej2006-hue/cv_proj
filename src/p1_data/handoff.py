"""P1 handoff extract: the train+development folder each part uploads to Kaggle as its private dataset.

    python -m p1_data.handoff --index data/releases/<id>.json --data-root . --out <new folder> \
        [--extract-id <id>-handoff] [--include-calibration]

From a built and verified release (``p1_data.release_v1``) this writes a new folder that is itself a
data root (same relative paths), holding only the C01 train and development rows (TA-17 item 2.13):

* C01: the kept rows, each byte-identical to its row in the release's C01, plus a C01 extract
  report (``artifacts/p1/<extract id>_c01_extract_report.json``) naming the source C01 and its SHA-256;
* C04: the kept rows and their PNGs (each re-hashed against ``sha256_img512`` while copied), with its
  own pixel digest computed on the extract. When the release has the CLAHE store, its kept PNGs, its
  kept manifest rows (``c04.clahe``, own pixel digest) and two extra C04 columns, ``path_img512_clahe``
  and ``sha256_img512_clahe``, which are how the P2 and P3 readers find the CLAHE-on images;
* C05 rows and the train/development C06 files, filtered to the kept images (copied unchanged when
  nothing is dropped);
* the P1 index and NOTICE (attribution and licences), and the detector index
  ``data/releases/tbx11k.json`` in the P3 ``tbx11k_release_v1`` format (see ``p1_data.release``;
  TA-34/35 still has to settle the canonical format);
* ``extract_sha256.json``: the SHA-256 of every other file in the folder. Its own SHA-256 is printed;
  all three parts compare it, so their uploads are byte-identical. A rebuild from the same release
  with the same library versions gives the same value (dates and commit come from the release index).

    python -m p1_data.handoff verify <folder>

re-hashes an uploaded or attached extract file by file against its ``extract_sha256.json`` and
prints counts and that file's SHA-256 only (exit 1 on any missing, changed or unlisted file). A
symlink or junction anywhere in the folder is refused, both here and when the manifest is written.

``internal_test``, ``challenge_test`` and ``excluded_duplicate`` rows are never written. Calibration
is left out too: the detector trains on train and development only. ``--include-calibration`` keeps
calibration rows; such a folder is not a TA-17 item 2.13 recipient handoff, so it is verified without
``--handoff`` and gets no detector index (the P3 data gate would refuse it).

Before anything is written, the source index must verify. The extract is built in a staging folder
beside ``--out``, verified with ``release verify --deep`` (plus ``--handoff`` for a train+development
extract), and only then renamed to ``--out``, which must not exist or be empty. Output gives counts
and hashes only, never image IDs.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import shutil
import stat
import sys
import uuid
from pathlib import Path

import pandas as pd

from p1_data import make_boxes, release, store
from p1_data.artifacts import atomic_write_bytes, replace_path, say
from p1_data.c01_v1 import c01_csv_bytes, read_c01

HANDOFF_SPLITS = release.HANDOFF_SPLITS
FOLDER_MANIFEST = release.EXTRACT_MANIFEST
FOLDER_MANIFEST_FORMAT = "P1 handoff extract file hashes v1"
CLAHE_COLUMNS = ("path_img512_clahe", "sha256_img512_clahe")


class HandoffError(ValueError):
    """The release cannot be turned into a handoff extract."""


def _parquet_bytes(frame: pd.DataFrame) -> bytes:
    buffer = io.BytesIO()
    frame.to_parquet(buffer, index=False)
    return buffer.getvalue()


def _copy_images(rows: pd.DataFrame, root: Path, out: Path) -> int:
    """Copy each ``ok`` row's PNG, refusing any that is missing, unreadable or differs from ``sha256_img512``.
    Failures are counted, never named (the file name is the image ID)."""
    copied = mismatched = unreadable = 0
    for status, rel, digest in zip(rows.decode_status, rows.path_img512, rows.sha256_img512):
        if str(status) != "ok":
            continue
        try:
            data = release.contained(root, str(rel)).read_bytes()
        except (OSError, release.ReleaseError):  # a bad path's message names the file, i.e. the image ID
            unreadable += 1
            continue
        if hashlib.sha256(data).hexdigest() != digest:
            mismatched += 1
            continue
        atomic_write_bytes(release.contained(out, str(rel)), data)
        copied += 1
    if unreadable:
        raise HandoffError(f"{unreadable} C04 image files are missing or unreadable; nothing was published")
    if mismatched:
        raise HandoffError(f"{mismatched} C04 image files differ from their sha256_img512; nothing was published")
    return copied


def _built_from(entry: dict) -> list:
    """Spec ``built_from`` for an extract entry: in-release contracts by name, outside inputs by hash."""
    refs = []
    for ref in entry.get("built_from") or []:
        if ref.get("path") or ref.get("contract") not in release.SINGLE_CONTRACTS:
            refs.append({"contract": ref["contract"], "sha256": ref["sha256"]})
        else:
            refs.append(ref["contract"])
    return refs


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


def folder_files(folder: Path) -> dict[str, Path]:
    """Every file under ``folder`` except its ``extract_sha256.json``, by relative path, without
    following links; refuses any symlink or junction below ``folder``."""
    files, links = {}, 0
    for dirpath, dirnames, filenames in os.walk(folder, followlinks=False):
        linked = {name for name in (*dirnames, *filenames) if _is_link(Path(dirpath) / name)}
        links += len(linked)
        dirnames[:] = [name for name in dirnames if name not in linked]   # never walk into a link
        for name in filenames:
            rel = (Path(dirpath) / name).relative_to(folder).as_posix()
            if rel != FOLDER_MANIFEST:
                files[rel] = Path(dirpath) / name
    if links:
        raise HandoffError(f"the folder holds {links} symlinks or junctions; only real files are allowed")
    return dict(sorted(files.items()))


def folder_manifest(folder: Path, document: dict) -> bytes:
    """``extract_sha256.json``: ``document`` plus the SHA-256 of every file under ``folder``."""
    files = {rel: store.file_sha256(path) for rel, path in folder_files(folder).items()}
    return (json.dumps({**document, "files": files}, indent=1, sort_keys=True) + "\n").encode("utf-8")


def verify_folder(folder: Path) -> dict:
    """Re-hash ``folder`` file by file against its ``extract_sha256.json``. Counts only, never names."""
    manifest_path = folder / FOLDER_MANIFEST
    doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (not isinstance(doc, dict) or doc.get("format") != FOLDER_MANIFEST_FORMAT
            or not isinstance(doc.get("files"), dict)):
        raise HandoffError(f"{FOLDER_MANIFEST} is not a {FOLDER_MANIFEST_FORMAT!r} manifest")
    if not doc["files"]:                         # an extract always holds files; an empty list proves nothing
        raise HandoffError(f"{FOLDER_MANIFEST} lists no files")
    present = folder_files(folder)
    listed = doc["files"]
    changed = sum(1 for rel, digest in listed.items() if rel in present and store.file_sha256(present[rel]) != digest)
    counts = {"listed": len(listed), "missing": len(listed.keys() - present.keys()),
              "not_listed": len(present.keys() - listed.keys()), "changed": changed}
    counts["match"] = counts["listed"] - counts["missing"] - changed
    return {"folder_manifest_sha256": store.file_sha256(manifest_path), "counts": counts,
            "all_pass": counts["match"] == counts["listed"] and counts["not_listed"] == 0}


def verify_main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="python -m p1_data.handoff verify",
                                     description="Check an uploaded or attached extract against its "
                                                 f"{FOLDER_MANIFEST}, file by file (counts only).")
    parser.add_argument("folder", type=Path, help="the extract folder (holds extract_sha256.json)")
    args = parser.parse_args(argv)
    try:
        result = verify_folder(args.folder)
    except HandoffError as exc:
        say(f"not verified: {exc}", stream=sys.stderr)
        return 1
    except (OSError, ValueError) as exc:
        say(f"not verified: {type(exc).__name__}", stream=sys.stderr)
        return 1
    c = result["counts"]
    say(f"{FOLDER_MANIFEST} SHA-256 (compare on all three parts): {result['folder_manifest_sha256']}")
    say(f"{c['match']} files match of {c['listed']} listed; {c['missing']} missing, {c['changed']} changed, "
        f"{c['not_listed']} not listed", stream=sys.stdout if result["all_pass"] else sys.stderr)
    say("extract verified" if result["all_pass"] else "extract does NOT match its manifest",
        stream=sys.stdout if result["all_pass"] else sys.stderr)
    return 0 if result["all_pass"] else 1


def build_extract(index_path: Path, root: Path, out: Path, *, extract_id: str | None = None,
                  include_calibration: bool = False) -> dict:
    """Write the extract into ``out`` (an empty or new folder); return counts and hashes (no IDs)."""
    root = root.resolve()
    source = json.loads(index_path.read_text(encoding="utf-8"))
    checked = release.verify_index(source, root)
    if not checked["all_pass"]:
        failed = sum(1 for c in checked["checks"] if not c["pass"])
        raise HandoffError(f"the source release does not verify ({failed} failed checks); run release verify")
    source_sha = store.file_sha256(index_path)
    extract_id = extract_id or f"{source['release_id']}-handoff"
    if not release.RELEASE_ID.match(extract_id) or extract_id == Path(release.DETECTOR_INDEX).stem:
        raise HandoffError(f"extract id must match {release.RELEASE_ID.pattern} and not be "
                           f"{Path(release.DETECTOR_INDEX).stem!r}: {extract_id!r}")
    keep = (*HANDOFF_SPLITS, "calibration") if include_calibration else HANDOFF_SPLITS
    entries = source["entries"]
    c01_entry = next(e for e in entries if e["contract"] == "C01")
    c04_entry = next((e for e in entries if e["contract"] == "C04" and e.get("variant") is None), None)
    if c04_entry is None:
        raise HandoffError("the release has no C04 entry")
    clahe_entry = next((e for e in entries if e["contract"] == "C04" and e.get("variant") == "clahe"), None)

    stage = out.with_name(f".{out.name}.staging-{uuid.uuid4().hex[:8]}")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out.as_posix()} is not empty; write the extract to a new folder")
    stage.mkdir(parents=True)
    try:
        counts: dict[str, object] = {}
        # C01: the kept rows, each byte-identical to the release's row.
        c01_path = release.contained(root, c01_entry["path"])
        c01_raw = c01_path.read_bytes()
        c01 = read_c01(c01_path)
        kept_c01 = c01[c01.split.isin(keep)]
        c01_bytes = c01_csv_bytes(kept_c01.reset_index(drop=True))
        source_lines = set(c01_raw.replace(b"\r\n", b"\n").split(b"\n"))
        lines = c01_bytes.split(b"\n")
        ids = set(kept_c01.image_id.astype(str))
        checks = [
            {"check": "source release index verifies", "pass": True},
            {"check": "header identical to the source C01", "pass": c01_raw.replace(b"\r\n", b"\n")
             .split(b"\n", 1)[0] == lines[0]},
            {"check": "every extract row is byte-identical to a source C01 row",
             "pass": all(line in source_lines for line in lines)},
            {"check": "only the kept splits", "pass": set(kept_c01.split) <= set(keep)},
            {"check": "image_id unique", "pass": kept_c01.image_id.is_unique},
        ]
        if not all(c["pass"] for c in checks):
            raise HandoffError("the C01 extract is not a row subset of the release's C01")
        atomic_write_bytes(release.contained(stage, c01_entry["path"]), c01_bytes)
        measured = release.measure("C01", release.contained(stage, c01_entry["path"]))
        report_rel = f"artifacts/p1/{extract_id}_c01_extract_report.json"
        report = {
            "task": "P1 handoff extract: C01 rows of the kept splits", "all_pass": True, "checks": checks,
            "splits": list(keep), "sha256": measured["sha256"],
            "frozen_rows_sha256": measured["frozen_rows_sha256"], "rows": measured["rows"],
            "rows_by_split": measured["rows_by_split"],
            "source": {"release_id": source["release_id"], "index_sha256": source_sha,
                       "c01_path": c01_entry["path"], "c01_sha256": c01_entry["sha256"],
                       "c01_frozen_rows_sha256": c01_entry.get("frozen_rows_sha256"),
                       "c01_build_report_sha256": (c01_entry.get("validation_report") or {}).get("sha256")},
        }
        atomic_write_bytes(stage / report_rel, (json.dumps(report, indent=2, sort_keys=True) + "\n").encode("utf-8"))
        counts["c01_rows_by_split"] = measured["rows_by_split"]

        # C04 (and the CLAHE store): kept rows and their PNGs, copied with a hash check.
        def kept_manifest(entry: dict) -> pd.DataFrame:
            frame = pd.read_parquet(release.contained(root, entry["path"]))
            frame = frame[frame.image_id.astype(str).isin(ids)].reset_index(drop=True)
            if (frame.split.astype(str) != frame.image_id.astype(str).map(dict(zip(kept_c01.image_id,
                                                                                kept_c01.split)))).any():
                raise HandoffError(f"{entry['path']}: C04 split differs from C01 for some rows")
            return frame

        c04 = kept_manifest(c04_entry)
        counts["c04_images"] = _copy_images(c04, root, stage)
        if clahe_entry is not None:
            clahe = kept_manifest(clahe_entry)
            counts["c04_clahe_images"] = _copy_images(clahe, root, stage)
            joined = c04[["image_id", "decode_status"]].merge(
                clahe[["image_id", "decode_status", "path_img512", "sha256_img512"]], on="image_id", how="left",
                suffixes=("", "_clahe"), validate="one_to_one")
            if len(clahe) != len(c04) or (joined.decode_status != joined.decode_status_clahe).any():
                raise HandoffError("the CLAHE store does not hold the same images as C04")
            c04 = store.conform(c04).assign(path_img512_clahe=joined.path_img512.astype("string").values,
                                            sha256_img512_clahe=joined.sha256_img512.astype("string").values)
            atomic_write_bytes(release.contained(stage, clahe_entry["path"]), _parquet_bytes(store.conform(clahe)))
            atomic_write_bytes(release.contained(stage, c04_entry["path"]), _parquet_bytes(c04))
        else:
            atomic_write_bytes(release.contained(stage, c04_entry["path"]), _parquet_bytes(store.conform(c04)))

        # C05 and C06: filtered to the kept images; unchanged files are copied byte for byte.
        kept_entries = [c01_entry, c04_entry, *([clahe_entry] if clahe_entry else [])]
        for entry in entries:
            if entry["contract"] == "C05":
                source_path = release.contained(root, entry["path"])
                frame = pd.read_parquet(source_path)
                kept = frame[frame.image_id.astype(str).isin(ids)].reset_index(drop=True)
                data = source_path.read_bytes() if len(kept) == len(frame) else _parquet_bytes(kept)
                counts["c05_rows"] = int(len(kept))
            elif entry["contract"] == "C06" and entry.get("split") in keep:
                source_path = release.contained(root, entry["path"])
                doc = json.loads(source_path.read_text(encoding="utf-8"))
                images = [im for im in doc["images"] if str(im["file_name"]) in ids]
                if len(images) == len(doc["images"]):
                    data = source_path.read_bytes()
                else:
                    kept_ids = {im["id"] for im in images}
                    data = make_boxes.json_bytes({**doc, "images": images, "annotations": [
                        a for a in doc["annotations"] if a["image_id"] in kept_ids]})
                counts[f"c06_{release.file_key(entry)[4:]}_images"] = len(images)
            else:
                continue
            atomic_write_bytes(release.contained(stage, entry["path"]), data)
            kept_entries.append(entry)

        spec_entries = []
        for entry in kept_entries:
            item = {key: entry[key] for key in ("contract", "path", "version", "split", "margin", "variant",
                                                "decisions") if entry.get(key) is not None}
            item["built_from"] = _built_from(entry)
            if entry["contract"] == "C04":
                item["pixel_digest"] = "compute"
            if entry["contract"] == "C01":
                item["validation_report"] = report_rel
            spec_entries.append(item)
        limitations = [*source.get("limitations", []),
                       f"Handoff extract of release {source['release_id']} (index SHA-256 {source_sha}): "
                       f"{', '.join(keep)} rows only"]
        index, notice = release.build_index({"release_id": extract_id, "limitations": limitations,
                                             "entries": spec_entries}, stage,
                                            created_at=source.get("created_at"), git_sha=source.get("git_sha"))
        index["extract_of"] = {"release_id": source["release_id"], "index_sha256": source_sha}
        detector_bytes = None
        if not include_calibration:
            detector_bytes = release.detector_index_bytes(index)
            index["detector_index"] = {"path": release.DETECTOR_INDEX,
                                       "sha256": hashlib.sha256(detector_bytes).hexdigest()}
            atomic_write_bytes(stage / release.DETECTOR_INDEX, detector_bytes)
        index_rel = f"{release.RELEASE_DIR}/{extract_id}.json"
        atomic_write_bytes(stage / index["notice"]["path"], notice.encode("utf-8"))
        atomic_write_bytes(stage / index_rel, release._json_bytes(index))

        result = release.verify_index(index, stage, deep=True, handoff=not include_calibration)
        failed = [c["check"] for c in result["checks"] if not c["pass"]]
        if failed:
            raise HandoffError(f"the extract does not verify ({len(failed)} failed checks): {failed[:5]}")

        manifest_doc = {"format": FOLDER_MANIFEST_FORMAT, "release_id": extract_id,
                        "source_release": {"release_id": source["release_id"], "index_sha256": source_sha},
                        "splits": list(keep)}
        manifest_bytes = folder_manifest(stage, manifest_doc)
        atomic_write_bytes(stage / FOLDER_MANIFEST, manifest_bytes)
        if out.exists():
            out.rmdir()
        replace_path(stage, out)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    return {"release_id": extract_id, "index": index_rel,
            "index_sha256": store.file_sha256(out / index_rel),
            "detector_index": release.DETECTOR_INDEX if detector_bytes else None,
            "detector_index_sha256": hashlib.sha256(detector_bytes).hexdigest() if detector_bytes else None,
            "folder_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(), "counts": counts}


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["verify"]:
        return verify_main(argv[1:])
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--index", type=Path, required=True, help="the built release index (data/releases/<id>.json)")
    parser.add_argument("--data-root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, required=True, help="new or empty folder for the extract")
    parser.add_argument("--extract-id", help="release id of the extract (default <release id>-handoff)")
    parser.add_argument("--include-calibration", action="store_true",
                        help="also keep calibration rows (not a TA-17 handoff; no detector index)")
    args = parser.parse_args(argv)
    try:
        result = build_extract(args.index, args.data_root, args.out.resolve(), extract_id=args.extract_id,
                               include_calibration=args.include_calibration)
    except FileExistsError as exc:
        say(f"not written: {exc}", stream=sys.stderr)
        return 2
    except OSError as exc:                       # its message can hold a path ending in <image_id>.png
        say(f"not written: {type(exc).__name__}", stream=sys.stderr)
        return 1
    except (HandoffError, release.ReleaseError, ValueError, KeyError) as exc:
        say(f"not written: {type(exc).__name__}: {exc}", stream=sys.stderr)
        return 1
    say(json.dumps({k: v for k, v in result.items() if k != "folder_manifest_sha256"}, indent=2))
    say(f"P1 index SHA-256: {result['index_sha256']}")
    if result["detector_index_sha256"]:
        say(f"detector index SHA-256 (the notebook's P1_RELEASE_INDEX_SHA256): {result['detector_index_sha256']}")
    say(f"extract folder manifest {FOLDER_MANIFEST} SHA-256 (compare on all three parts): "
        f"{result['folder_manifest_sha256']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
