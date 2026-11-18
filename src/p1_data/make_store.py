"""CLI: build the C04 v0 image store (img512 only) from C01 v0 and validate it (P1-06a).

    python -m p1_data.make_store --raw-root <TBX11K dir> [--rerun-check]

C04 schema status: DRAFT / PENDING ALL-TEAM APPROVAL. CLAHE is omitted until D08 is
locked by P2. Images and manifest go to git-ignored data/processed/v0/; only the
validation report (no pixels, no labels) is intended for version control.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from p1_data.store import (SCHEMA_STATUS, build_store, file_sha256, manifest_content_sha256,
                           validate_store, write_manifest)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-root", required=True, type=Path, help="TBX11K root (contains imgs/)")
    parser.add_argument("--c01", type=Path, default=Path("data/splits/tbx11k_splits_v0.csv"))
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--manifest", type=Path, default=Path("data/processed/v0/manifest.parquet"))
    parser.add_argument("--report", type=Path, default=Path("artifacts/p1/c04_v0_validation.json"))
    parser.add_argument("--rerun-check", action="store_true",
                        help="re-standardise every image and compare hashes (determinism)")
    args = parser.parse_args(argv)

    c01 = pd.read_csv(args.c01, dtype={"image_id": str, "rel_path": str, "split": str})
    manifest = build_store(c01, raw_root=args.raw_root, project_root=args.project_root)
    write_manifest(manifest, args.project_root / args.manifest)
    report = validate_store(manifest, c01, raw_root=args.raw_root, project_root=args.project_root,
                            rerun=args.rerun_check)
    report = {
        "contract": "C04", "schema_status": SCHEMA_STATUS,
        "schema_doc": "docs/p1_c04_schema_draft.md",
        "variants": ["img512"], "clahe": "omitted: pending D08 lock by P2",
        "c01_file": args.c01.as_posix(), "c01_sha256": file_sha256(args.c01),
        "manifest_file": args.manifest.as_posix(),
        "manifest_content_sha256": manifest_content_sha256(manifest),
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "coverage_note": ("Covers the 8,400 available TBX11K train+val images in C01 v0 only; "
                          "the 2,800 official test images are missing and are not represented."),
        **report,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("n_rows", "rows_by_split", "decode_status",
                                             "manifest_content_sha256", "all_pass")}, indent=2))
    for item in report["checks"]:
        print(("PASS " if item["pass"] else "FAIL ") + item["check"])
    return 0 if report["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
