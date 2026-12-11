"""CLI: build a C04 image store from C01 and validate it (P1-06a; v0 by default).

    python -m p1_data.make_store --raw-root <TBX11K dir> [--rerun-check] [--force]
    python -m p1_data.make_store --raw-root <TBX11K dir> --version v1 \
        --c01 data/splits/tbx11k_splits_v1.csv --c01-sha256 <published SHA-256> \
        [--previous-manifest data/processed/v0/manifest.parquet] [--clahe]

``--version`` (default ``v0``) names the store: ``data/processed/<version>/``, the
``store_version`` value and the default C01, manifest and report paths, so the v0 command is
unchanged. ``--c01-sha256`` refuses to build from any other C01 file. ``excluded_duplicate``
rows of C01 v1 get no image. ``--previous-manifest`` adds the refresh check: every image has
exactly the previous store's source and pixels, only its split may change. ``--clahe`` builds
the CLAHE-on store (``store.CLAHE_PARAMS``: clip 2.0, 8x8 tiles) as a separate store under
``data/processed/<version>-clahe/`` with its own manifest and pixel digest; it is built only
on request because D08 is not locked.

Validation-first and atomic. The complete ``data/processed/<version>/`` tree (images and
manifest) is built in a git-ignored staging directory beside it, then validated there,
including a re-read of the persisted manifest and a raw-pixel digest. Only then is it
promoted:

* no existing store: the staged tree is moved into place with one directory rename;
* existing store with identical content: left untouched, staging discarded;
* existing store with different content: refused unless ``--force`` is given.

If validation fails, nothing under ``data/processed/<version>/`` and nothing at ``--report``
is touched; the failing report goes to ``<report>.FAILED.json``. Staging is always
removed. The report is written after the store swap and records ``manifest_file_sha256``; a
kill in between leaves the old report, which ``release_v1`` refuses because that SHA no longer
matches (a rerun rewrites it). A ``.replaced-*`` backup left by a killed ``--force`` swap is
restored or removed at the start of the next run (``recover_interrupted_swap``).

C04 schema status: DRAFT / PENDING ALL-TEAM APPROVAL. CLAHE stays out of the standard store
until D08 is locked by P2. Images and manifest go to git-ignored data/processed/; only the
validation report (no pixels, no labels) is intended for version control.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from p1_data.artifacts import (ArtifactConflict, atomic_write_text, environment, failed_report_path,
                               replace_path, say)
from p1_data.store import (CLAHE_PARAMS, SCHEMA_STATUS, STORE_VERSION, build_store, compare_to_previous,
                           conform, file_sha256, manifest_content_sha256, pixel_digest, store_label,
                           validate_store, write_manifest)

STORE_REL = Path("data") / "processed" / STORE_VERSION


def _tree_files(root: Path) -> dict[str, Path]:
    return {p.relative_to(root).as_posix(): p for p in root.rglob("*") if p.is_file()}


def _foreign_files(staged: Path, final: Path) -> list[str]:
    """Files in the existing store directory that the store does not own.

    The store owns its manifest and every ``<dataset>/img512/`` file. Later steps put their own
    outputs beside it (``make_masks``: ``lung_masks.parquet`` and ``<dataset>/masks/``; ``lung_roi``:
    ``lung_roi.parquet`` and ``seg_failure.csv``); those are neither compared nor replaced."""
    new = set(_tree_files(staged))
    return sorted(rel for rel in _tree_files(final)
                  if rel not in new and Path(rel).parts[1:2] != ("img512",))


def _same_store(staged: Path, final: Path) -> bool:
    """Same file set; PNGs byte-identical; Parquet compared by content (not by bytes).

    Files the store does not own (``_foreign_files``) are left out of the comparison."""
    foreign = set(_foreign_files(staged, final))
    new = _tree_files(staged)
    old = {rel: path for rel, path in _tree_files(final).items() if rel not in foreign}
    if set(new) != set(old):
        return False
    for rel, path in new.items():
        if path.suffix == ".parquet":
            if manifest_content_sha256(pd.read_parquet(path)) != manifest_content_sha256(pd.read_parquet(old[rel])):
                return False
        elif file_sha256(path) != file_sha256(old[rel]):
            return False
    return True


def recover_interrupted_swap(final: Path) -> None:
    """Deal with ``.replaced-<store>-*`` backups that a killed ``--force`` swap left behind.

    ``promote`` renames the old store to the backup, then the staged store to ``final``. A kill
    after both renames leaves a stale backup beside a complete store (``final`` only ever appears
    by an atomic rename): it is deleted. A kill between the renames leaves no store and one
    backup, which is the previous validated store: it is moved back, so the run continues as a
    normal rerun (and its report still belongs to it). Anything else is refused, never guessed."""
    backups = sorted(final.parent.glob(f".replaced-{final.name}-*")) if final.parent.is_dir() else []
    if not backups:
        return
    if final.exists():
        for backup in backups:
            shutil.rmtree(backup)
        say(f"removed {len(backups)} leftover backup(s) of {final.name}/ from an interrupted --force replace")
        return
    if len(backups) > 1:
        raise ArtifactConflict(f"{final.as_posix()} is missing and {len(backups)} backups "
                               f"({', '.join(b.name for b in backups)}) exist; restore the right one by hand")
    replace_path(backups[0], final)
    say(f"restored {final.name}/ from {backups[0].name} (a --force replace was interrupted)")


def promote(staged: Path, final: Path, *, force: bool = False) -> str:
    """Move a validated staged store into place; return created/unchanged/replaced."""
    if not final.exists():
        final.parent.mkdir(parents=True, exist_ok=True)
        replace_path(staged, final)
        return "created"
    if _same_store(staged, final):
        return "unchanged"
    if not force:
        raise ArtifactConflict(f"{final.as_posix()} already exists with different content; "
                               "refusing to overwrite (pass --force to replace it)")
    foreign = _foreign_files(staged, final)
    if foreign:  # replacing the directory would delete them, and they were built from the old pixels
        raise ArtifactConflict(f"{final.as_posix()} also holds {len(foreign)} file(s) that are not part of "
                               "the store (masks or C05 outputs); move them away before replacing the store")
    backup = final.with_name(f".replaced-{final.name}-{uuid.uuid4().hex[:8]}")
    replace_path(final, backup)
    try:
        replace_path(staged, final)
    except BaseException:
        replace_path(backup, final)  # roll back
        raise
    shutil.rmtree(backup, ignore_errors=True)
    return "replaced"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-root", required=True, type=Path, help="TBX11K root (contains imgs/)")
    parser.add_argument("--version", default=STORE_VERSION,
                        help="store version: v0 (default) or v1 after C01 v1; names data/processed/<version>/")
    parser.add_argument("--clahe", action="store_true",
                        help="build the separate CLAHE-on store <version>-clahe (clip 2.0, 8x8); D08 not locked")
    parser.add_argument("--c01", type=Path, help="default: data/splits/tbx11k_splits_<version>.csv under --project-root")
    parser.add_argument("--c01-sha256", help="refuse to build unless the C01 file has this SHA-256")
    parser.add_argument("--previous-manifest", type=Path,
                        help="previous store's manifest (e.g. v0 for v1): pixels must be identical")
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--manifest", type=Path,
                        help="default <store>/manifest.parquet; must be inside the store (relative to --project-root)")
    parser.add_argument("--report", type=Path, help="default: artifacts/p1/c04_<store>_validation.json under --project-root")
    parser.add_argument("--rerun-check", action="store_true",
                        help="re-standardise every image and compare hashes (determinism)")
    parser.add_argument("--force", action="store_true",
                        help="replace an existing store whose content differs (never needed for a rerun)")
    args = parser.parse_args(argv)

    try:
        label = store_label(args.version, args.clahe)
    except ValueError as exc:
        parser.error(str(exc))
    store_rel = Path("data") / "processed" / label
    project = args.project_root.resolve()
    c01_path = args.c01  # a given path is read as given; the defaults live under --project-root
    args.c01 = args.c01 or Path(f"data/splits/tbx11k_splits_{args.version}.csv")
    c01_path = c01_path or project / args.c01
    args.manifest = args.manifest or store_rel / "manifest.parquet"
    args.report = args.report or project / f"artifacts/p1/c04_{label}_validation.json"
    if args.clahe and args.previous_manifest:
        parser.error("--previous-manifest compares standard pixels; it cannot be used with --clahe")
    try:
        manifest_in_store = Path(args.manifest).relative_to(store_rel)
    except ValueError:
        manifest_in_store = None
    if manifest_in_store is None or ".." in manifest_in_store.parts or Path(args.manifest).is_absolute():
        parser.error(f"--manifest must be inside {store_rel.as_posix()}/ so it is promoted with the images")
    c01_sha256 = file_sha256(c01_path)
    if args.c01_sha256 and c01_sha256 != args.c01_sha256.lower():
        say(f"{args.c01.as_posix()} does not have the expected SHA-256 (got {c01_sha256}); nothing built",
            stream=sys.stderr)
        return 3

    final_dir = project / store_rel
    try:
        recover_interrupted_swap(final_dir)
    except ArtifactConflict as exc:
        say(str(exc), stream=sys.stderr)
        return 2
    staging_root = project / "data" / "processed" / f".staging-{label}-{uuid.uuid4().hex[:8]}"
    staged_dir = staging_root / store_rel
    c01 = pd.read_csv(c01_path, dtype={"image_id": str, "rel_path": str, "split": str})
    try:
        pixel_hashes: dict[str, str] = {}
        manifest = build_store(c01, raw_root=args.raw_root, project_root=staging_root,
                               pixel_hashes=pixel_hashes, version=args.version, clahe=args.clahe)
        staged_manifest = staged_dir / manifest_in_store
        write_manifest(manifest, staged_manifest)
        expected_digest = pixel_digest(pixel_hashes)
        report = validate_store(manifest, c01, raw_root=args.raw_root, project_root=staging_root,
                                rerun=args.rerun_check, expected_pixel_digest=expected_digest,
                                version=args.version, clahe=args.clahe)
        persisted = conform(pd.read_parquet(staged_manifest))
        persisted_ok = manifest_content_sha256(persisted) == manifest_content_sha256(manifest)
        report["checks"].append({"check": "persisted manifest re-reads with identical content",
                                 "pass": persisted_ok})
        report["all_pass"] = bool(report["all_pass"] and persisted_ok)
        refresh = {}
        if args.previous_manifest:
            refresh = compare_to_previous(manifest, pd.read_parquet(project / args.previous_manifest))
            report["checks"].extend(refresh.pop("checks"))
            report["all_pass"] = bool(report["all_pass"] and all(c["pass"] for c in report["checks"]))
            refresh = {"refresh": {"previous_manifest": Path(args.previous_manifest).as_posix(),
                                   "previous_manifest_sha256": file_sha256(project / args.previous_manifest),
                                   **refresh}}
        report = {
            "contract": "C04", "schema_status": SCHEMA_STATUS,
            "schema_doc": "docs/p1_c04_schema_draft.md",
            **({"variants": ["img512 (CLAHE on)"], "clahe": {**CLAHE_PARAMS, "status": (
                "built on request; D08 not locked by P2. Separate store, same schema, own pixel digest")}}
               if args.clahe else {"variants": ["img512"], "clahe": "omitted: pending D08 lock by P2"}),
            "c01_file": args.c01.as_posix(), "c01_sha256": c01_sha256, **refresh,
            "manifest_file": Path(args.manifest).as_posix(),
            "manifest_content_sha256": manifest_content_sha256(manifest),
            "pixel_digest_note": ("SHA-256 over sorted 'image_id,pixel_sha256' lines; pixel_sha256 hashes "
                                  "the raw uint8[512,512] array, so it is independent of PNG/zlib versions"),
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "coverage_note": ("Covers the 8,400 available TBX11K train+val images in C01 v0 only; "
                              "the 2,800 official test images are missing and are not represented."
                              if args.version == "v0" else
                              f"Covers the TBX11K train+val images of C01 {args.version} except its "
                              "excluded_duplicate rows; the 2,800 official test images are missing."),
            "reproducibility": environment(),
            **report,
        }
        for item in report["checks"]:
            say(("PASS " if item["pass"] else "FAIL ") + item["check"])
        if not report["all_pass"]:
            report["publish"] = "not published: validation failed"
            failed = failed_report_path(args.report)
            atomic_write_text(failed, json.dumps(report, indent=2, ensure_ascii=False) + "\n")
            say(f"validation failed; {store_rel.as_posix()}/ and {args.report.as_posix()} were not "
                f"touched; see {failed.as_posix()}", stream=sys.stderr)
            return 1
        try:
            report["publish"] = promote(staged_dir, final_dir, force=args.force)
        except ArtifactConflict as exc:
            say(str(exc), stream=sys.stderr)
            return 2
        report["manifest_file_sha256"] = file_sha256(project / args.manifest)
    finally:
        shutil.rmtree(staging_root, ignore_errors=True)

    atomic_write_text(args.report, json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    say(json.dumps({k: report[k] for k in ("n_rows", "rows_by_split", "decode_status",
                                             "manifest_content_sha256", "pixel_digest", "publish",
                                             "all_pass")}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
