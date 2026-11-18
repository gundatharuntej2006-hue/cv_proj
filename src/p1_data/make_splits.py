"""CLI: generate C01 v0 and its validation report (P1-04).

    python -m p1_data.make_splits --raw-root <TBX11K dir> --seed <int> \
        --unboxed-tb-policy {uncertain_withheld,tb_subtype_unknown,exclude}

The seed and the unboxed-TB policy are recorded in the report as *proposed*; this
command never writes or locks a decision file (D01).
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from p1_data.splits import (UNBOXED_TB_POLICIES, apply_unboxed_tb_policy, build_split_manifest,
                            category_summary, load_tbx11k_metadata, validate_split_manifest,
                            write_manifest)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-root", required=True, type=Path, help="TBX11K root (contains lists/, annotations/)")
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--unboxed-tb-policy", required=True, choices=sorted(UNBOXED_TB_POLICIES))
    parser.add_argument("--out", type=Path, default=Path("data/splits/tbx11k_splits_v0.csv"))
    parser.add_argument("--report", type=Path, default=Path("artifacts/p1/c01_v0_validation.json"))
    args = parser.parse_args(argv)

    metadata = load_tbx11k_metadata(args.raw_root)
    resolved, excluded = apply_unboxed_tb_policy(metadata, args.unboxed_tb_policy)
    manifest = build_split_manifest(resolved, seed=args.seed, split_version="v0")
    sha = write_manifest(manifest, args.out)
    report = validate_split_manifest(manifest, metadata, excluded_ids=excluded)
    report.update({
        "contract": "C01", "file": args.out.as_posix(), "sha256": sha,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed_status": "proposed (not approved, not locked; D01 not written)",
        "unboxed_tb_policy": args.unboxed_tb_policy,
        "unboxed_tb_images": sorted(metadata.loc[metadata.category.isna(), "image_id"]),
        "excluded_ids": excluded,
        "source_categories": category_summary(metadata),
        "official_test_present": bool(metadata.official_split.eq("test").any()),
    })
    n_test = int(metadata.official_split.eq("test").sum())
    n_challenge = int(manifest.split.eq("challenge_test").sum())
    report["coverage"] = {
        "tbx11k_full_size": 11200,
        "tbx11k_official_test_size": 2800,
        "images_available": int(len(metadata)),
        "official_test_images_available": n_test,
        "challenge_test_rows": n_challenge,
        "complete": n_test == 2800 and len(metadata) == 11200,
        "limitation": None if n_test else (
            f"Only {len(metadata)} TBX11K train+val images are available; the 2,800 official test "
            "images are missing, so C01 v0 contains no challenge_test rows and does not cover the "
            "full 11,200-image dataset. No challenge_test rows were fabricated."),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("split_sizes", "split_tb", "all_pass", "sha256")}, indent=2))
    for item in report["checks"]:
        print(("PASS " if item["pass"] else "FAIL ") + item["check"])
    return 0 if report["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
