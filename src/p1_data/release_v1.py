"""One command from a built C01 v1 to a verified P1 release (C04 v1, C06, optional CLAHE and C05).

    python -m p1_data.release_v1 --raw-root <TBX11K dir> --data-root . --release-id tbx11k-r1 \
        --c01-sha256 <C01 v1 SHA-256> --c01-report artifacts/p1/c01_v1_report.json \
        [--c01-changes artifacts/p1/c01_v1_changes.csv] [--v0 data/splits/tbx11k_splits_v0.csv] \
        [--previous-manifest data/processed/v0/manifest.parquet] [--clahe] \
        [--masks data/processed/v0/lung_masks.parquet --masks-report artifacts/p1/c05_masks_v0_validation.json \
         --mask-c04 data/processed/v0/manifest.parquet --sanity <D03 thresholds.json> [--margin 0.10]] \
        [--exposure <private declarations.csv>] [--force]

Steps, each stopping the run on failure (every step is itself validation-first and atomic, and
a rerun over unchanged inputs leaves every file untouched):

1. ``make_store --version v1`` from ``--c01`` (default ``data/splits/tbx11k_splits_v1.csv``),
   refused unless its SHA-256 is ``--c01-sha256``; with ``--previous-manifest``, the refresh
   check (v1 = v0 pixels, only splits change).
2. ``--clahe``: ``make_store --version v1 --clahe`` (separate ``v1-clahe`` store; D08 not locked).
3. ``--masks``: ``lung_roi`` (C05 crop rows at ``--margin`` plus ``seg_failure.csv``). The masks
   come from ``make_masks`` (PSPNet; needs the P1-08b approvals), made on v0 or v1 pixels.
4. ``make_boxes``: ``coco_{train,development}_full.json`` and, with C05, the cropped files at
   ``--margin``, ``outside_crop_v1.csv`` and its counts.
5. ``release build``: writes ``artifacts/p1/<release_id>_spec.json``, then the index (with the
   detector's ``files`` keys) and NOTICE under ``data/releases/``.
6. ``release notes`` (with the change list and, given ``--exposure``, the exposure table) to
   ``artifacts/p1/<release_id>_notes_generated.md``.
7. ``release verify --deep --expect C01=<sha>``, report at ``artifacts/p1/<release_id>_verify.json``.

All paths are relative to ``--data-root`` (the project checkout). The C04 manifest in this
release lists every stored split, so it is a P1-side release; a recipient handoff under TA-17
item 2.13 needs a train+development manifest (see ``docs/p1_c01_v1_build.md`` section 5).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from p1_data import lung_roi, make_boxes, make_store, release
from p1_data.artifacts import atomic_write_text, say
from p1_data.store import file_sha256

SPLITS = ("train", "development")
LIMITATIONS = [
    "TBX11K official test (2,800 images) not held",
    "C04 schema DRAFT (pending all-team approval); index format TA-34/35 draft v3 (not approved)",
    "C05 sanity thresholds are D03 values supplied for this build; D24 detector margin not locked",
]


def _report(root: Path, rel: str) -> dict:
    return json.loads((root / rel).read_text(encoding="utf-8"))


def c04_pixel_digest(root: Path, report_rel: str, manifest: str | Path) -> str:
    """The pixel digest of a ``make_store`` report, only if the report belongs to the store on disk.

    ``make_store`` swaps the store in before it writes the report, so a kill between the two
    leaves the new store beside the old report. The report records the SHA-256 of the manifest
    it validated; a report whose SHA differs from the manifest file is refused."""
    report = _report(root, report_rel)
    if report.get("manifest_file_sha256") != file_sha256(root / manifest):
        raise release.ReleaseError(f"{report_rel} does not match {Path(manifest).as_posix()} (manifest SHA-256 "
                                   "differs; was make_store interrupted?): rerun make_store for this store")
    return report["pixel_digest"]


def build_spec(args: argparse.Namespace, root: Path, c04_report: str, clahe_report: str | None) -> dict:
    margin = round(args.margin, 2)
    entries = [
        {"contract": "C01", "path": args.c01, "version": "v1", "validation_report": args.c01_report},
        {"contract": "C04", "path": "data/processed/v1/manifest.parquet", "version": "v1", "built_from": ["C01"],
         "pixel_digest": c04_pixel_digest(root, c04_report, "data/processed/v1/manifest.parquet")},
    ]
    if clahe_report:
        entries.append({"contract": "C04", "variant": "clahe", "path": "data/processed/v1-clahe/manifest.parquet",
                        "version": "v1", "built_from": ["C01"],
                        "pixel_digest": c04_pixel_digest(root, clahe_report,
                                                         "data/processed/v1-clahe/manifest.parquet")})
    if args.masks:
        entries.append({"contract": "C05", "path": "data/processed/v1/lung_roi.parquet", "version": "v1",
                        "built_from": ["C04", {"contract": "P1-08 lung masks", "path": args.masks}]})
    for split in SPLITS:
        entries.append({"contract": "C06", "path": make_boxes.full_path(split), "version": "v1", "split": split,
                        "margin": "full", "built_from": ["C01", "C04"]})
        if args.masks:
            entries.append({"contract": "C06", "path": make_boxes.crop_path(split, margin), "version": "v1",
                            "split": split, "margin": margin, "built_from": ["C01", "C05"]})
    return {"release_id": args.release_id, "limitations": LIMITATIONS, "entries": entries}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("."))
    parser.add_argument("--release-id", required=True)
    parser.add_argument("--c01", default="data/splits/tbx11k_splits_v1.csv")
    parser.add_argument("--c01-sha256", required=True, help="the published C01 v1 SHA-256")
    parser.add_argument("--c01-report", required=True, help="the p1_data.c01_v1 build report")
    parser.add_argument("--c01-changes", help="the C01 v1 change list (adds it to the notes)")
    parser.add_argument("--v0", help="C01 v0, for the notes' 'before' split sizes")
    parser.add_argument("--previous-manifest", help="C04 v0 manifest: v1 must keep its pixels")
    parser.add_argument("--clahe", action="store_true", help="also build the CLAHE-on store (D08 not locked)")
    parser.add_argument("--masks", help="lung_masks.parquet from make_masks; enables C05 and cropped C06")
    parser.add_argument("--masks-report")
    parser.add_argument("--mask-c04", help="C04 manifest the masks were made from (default: C04 v1)")
    parser.add_argument("--sanity", help="D03 sanity thresholds JSON (required with --masks)")
    parser.add_argument("--margin", type=float, default=0.10, help="crop margin (D24 study arm: 0.10)")
    parser.add_argument("--exposure", help="private CSV of member,image_id[,kind] declarations for the notes")
    parser.add_argument("--force", action="store_true", help="passed to the C04, C05 and C06 builders")
    args = parser.parse_args(argv)
    if args.masks and not (args.masks_report and args.sanity):
        parser.error("--masks needs --masks-report and --sanity")
    root = args.data_root.resolve()
    force = ["--force"] if args.force else []
    rid = args.release_id
    c04_report = "artifacts/p1/c04_v1_validation.json"
    clahe_report = "artifacts/p1/c04_v1-clahe_validation.json" if args.clahe else None
    index = f"{release.RELEASE_DIR}/{rid}.json"

    steps = [("C04 v1 store", make_store.main, [
        "--raw-root", str(args.raw_root), "--version", "v1", "--c01", str(root / args.c01),
        "--c01-sha256", args.c01_sha256, "--project-root", str(root), "--report", str(root / c04_report),
        *(["--previous-manifest", args.previous_manifest] if args.previous_manifest else []), *force])]
    if args.clahe:
        steps.append(("C04 v1 CLAHE store", make_store.main, [
            "--raw-root", str(args.raw_root), "--version", "v1", "--clahe", "--c01", str(root / args.c01),
            "--c01-sha256", args.c01_sha256, "--project-root", str(root), "--report", str(root / clahe_report),
            *force]))
    if args.masks:
        steps.append(("C05 lung ROI", lung_roi.main, [
            "--project-root", str(root), "--masks", args.masks, "--masks-report", args.masks_report,
            "--c04", "data/processed/v1/manifest.parquet", "--sanity", args.sanity, "--margins", str(args.margin),
            "--splits", *SPLITS, *(["--mask-c04", args.mask_c04] if args.mask_c04 else []), *force]))
    steps.append(("C06 boxes", make_boxes.main, [
        "--raw-root", str(args.raw_root), "--data-root", str(root), "--c01", args.c01, "--splits", *SPLITS,
        *(["--c05", "data/processed/v1/lung_roi.parquet", "--margins", str(args.margin)] if args.masks else []),
        *force]))

    for name, run, step_args in steps:
        say(f"== {name}")
        code = run(step_args)
        if code != 0:
            say(f"stopped: {name} exited {code}; later steps were not run", stream=sys.stderr)
            return code

    say("== release index")
    spec_path = root / f"artifacts/p1/{rid}_spec.json"
    try:
        spec = build_spec(args, root, c04_report, clahe_report)
    except release.ReleaseError as exc:
        say(f"stopped: {exc}", stream=sys.stderr)
        return 2
    atomic_write_text(spec_path, json.dumps(spec, indent=2) + "\n")
    tail = [
        ("release build", ["build", "--spec", str(spec_path), "--data-root", str(root)]),
        ("release notes", ["notes", "--index", str(root / index), "--c01-report", str(root / args.c01_report),
                           "--data-root", str(root), "--out", str(root / f"artifacts/p1/{rid}_notes_generated.md"),
                           *(["--v0", str(root / args.v0)] if args.v0 else []),
                           *(["--changes", str(root / args.c01_changes)] if args.c01_changes else []),
                           *(["--exposure", str(Path(args.exposure).resolve())] if args.exposure else [])]),
        ("release verify", ["verify", "--index", str(root / index), "--data-root", str(root), "--deep",
                            "--expect", f"C01={args.c01_sha256}",
                            "--report", str(root / f"artifacts/p1/{rid}_verify.json")]),
    ]
    for name, step_args in tail:
        say(f"== {name}")
        code = release.main(step_args)
        if code != 0:
            say(f"stopped: {name} exited {code}", stream=sys.stderr)
            return code
    say(f"release {rid} built and verified: {index}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
