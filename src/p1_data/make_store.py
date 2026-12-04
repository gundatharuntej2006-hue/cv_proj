"""CLI: build the C04 v0 image store (img512 only) from C01 v0 and validate it (P1-06a).

    python -m p1_data.make_store --raw-root <TBX11K dir> [--rerun-check] [--force]

Validation-first and atomic. The complete ``data/processed/v0/`` tree (images and
manifest) is built in a git-ignored staging directory beside it, then validated there,
including a re-read of the persisted manifest and a raw-pixel digest. Only then is it
promoted:

* no existing store: the staged tree is moved into place with one directory rename;
* existing store with identical content: left untouched, staging discarded;
* existing store with different content: refused unless ``--force`` is given.

If validation fails, nothing under ``data/processed/v0/`` and nothing at ``--report``
is touched; the failing report goes to ``<report>.FAILED.json``. Staging is always
removed.

C04 schema status: DRAFT / PENDING ALL-TEAM APPROVAL. CLAHE is omitted until D08 is
locked by P2. Images and manifest go to git-ignored data/processed/v0/; only the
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

from p1_data.artifacts import ArtifactConflict, atomic_write_text, environment, failed_report_path, say
from p1_data.store import (SCHEMA_STATUS, STORE_VERSION, build_store, conform, file_sha256,
                           manifest_content_sha256, pixel_digest, validate_store, write_manifest)

STORE_REL = Path("data") / "processed" / STORE_VERSION


def _tree_files(root: Path) -> dict[str, Path]:
    return {p.relative_to(root).as_posix(): p for p in root.rglob("*") if p.is_file()}


def _same_store(staged: Path, final: Path) -> bool:
    """Same file set; PNGs byte-identical; Parquet compared by content (not by bytes)."""
    new, old = _tree_files(staged), _tree_files(final)
    if set(new) != set(old):
        return False
    for rel, path in new.items():
        if path.suffix == ".parquet":
            if manifest_content_sha256(pd.read_parquet(path)) != manifest_content_sha256(pd.read_parquet(old[rel])):
                return False
        elif file_sha256(path) != file_sha256(old[rel]):
            return False
    return True


def promote(staged: Path, final: Path, *, force: bool = False) -> str:
    """Move a validated staged store into place; return created/unchanged/replaced."""
    if not final.exists():
        final.parent.mkdir(parents=True, exist_ok=True)
        os.replace(staged, final)
        return "created"
    if _same_store(staged, final):
        return "unchanged"
    if not force:
        raise ArtifactConflict(f"{final.as_posix()} already exists with different content; "
                               "refusing to overwrite (pass --force to replace it)")
    backup = final.with_name(f".replaced-{final.name}-{uuid.uuid4().hex[:8]}")
    os.replace(final, backup)
    try:
        os.replace(staged, final)
    except BaseException:
        os.replace(backup, final)  # roll back
        raise
    shutil.rmtree(backup, ignore_errors=True)
    return "replaced"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-root", required=True, type=Path, help="TBX11K root (contains imgs/)")
    parser.add_argument("--c01", type=Path, default=Path("data/splits/tbx11k_splits_v0.csv"))
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--manifest", type=Path, default=STORE_REL / "manifest.parquet",
                        help=f"must be inside {STORE_REL.as_posix()}/ (relative to --project-root)")
    parser.add_argument("--report", type=Path, default=Path("artifacts/p1/c04_v0_validation.json"))
    parser.add_argument("--rerun-check", action="store_true",
                        help="re-standardise every image and compare hashes (determinism)")
    parser.add_argument("--force", action="store_true",
                        help="replace an existing store whose content differs (never needed for a rerun)")
    args = parser.parse_args(argv)

    try:
        manifest_in_store = Path(args.manifest).relative_to(STORE_REL)
    except ValueError:
        manifest_in_store = None
    if manifest_in_store is None or ".." in manifest_in_store.parts or Path(args.manifest).is_absolute():
        parser.error(f"--manifest must be inside {STORE_REL.as_posix()}/ so it is promoted with the images")

    project = args.project_root.resolve()
    final_dir = project / STORE_REL
    staging_root = project / "data" / "processed" / f".staging-{STORE_VERSION}-{uuid.uuid4().hex[:8]}"
    staged_dir = staging_root / STORE_REL
    c01 = pd.read_csv(args.c01, dtype={"image_id": str, "rel_path": str, "split": str})
    try:
        pixel_hashes: dict[str, str] = {}
        manifest = build_store(c01, raw_root=args.raw_root, project_root=staging_root,
                               pixel_hashes=pixel_hashes)
        staged_manifest = staged_dir / manifest_in_store
        write_manifest(manifest, staged_manifest)
        expected_digest = pixel_digest(pixel_hashes)
        report = validate_store(manifest, c01, raw_root=args.raw_root, project_root=staging_root,
                                rerun=args.rerun_check, expected_pixel_digest=expected_digest)
        persisted = conform(pd.read_parquet(staged_manifest))
        persisted_ok = manifest_content_sha256(persisted) == manifest_content_sha256(manifest)
        report["checks"].append({"check": "persisted manifest re-reads with identical content",
                                 "pass": persisted_ok})
        report["all_pass"] = bool(report["all_pass"] and persisted_ok)
        report = {
            "contract": "C04", "schema_status": SCHEMA_STATUS,
            "schema_doc": "docs/p1_c04_schema_draft.md",
            "variants": ["img512"], "clahe": "omitted: pending D08 lock by P2",
            "c01_file": args.c01.as_posix(), "c01_sha256": file_sha256(args.c01),
            "manifest_file": Path(args.manifest).as_posix(),
            "manifest_content_sha256": manifest_content_sha256(manifest),
            "pixel_digest_note": ("SHA-256 over sorted 'image_id,pixel_sha256' lines; pixel_sha256 hashes "
                                  "the raw uint8[512,512] array, so it is independent of PNG/zlib versions"),
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "coverage_note": ("Covers the 8,400 available TBX11K train+val images in C01 v0 only; "
                              "the 2,800 official test images are missing and are not represented."),
            "reproducibility": environment(),
            **report,
        }
        for item in report["checks"]:
            say(("PASS " if item["pass"] else "FAIL ") + item["check"])
        if not report["all_pass"]:
            report["publish"] = "not published: validation failed"
            failed = failed_report_path(args.report)
            atomic_write_text(failed, json.dumps(report, indent=2, ensure_ascii=False) + "\n")
            say(f"validation failed; {STORE_REL.as_posix()}/ and {args.report.as_posix()} were not "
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
