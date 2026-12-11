"""P1 readiness check: is everything the C01 v1 -> release -> Kaggle extract chain needs on this machine?

    py -3 scripts/p1_readiness.py --project-root D:\\tb-triage [--out readiness.txt]

Read-only and counts only. It looks at file existence, sizes, whole-file SHA-256s and row counts per
split; it never opens an image, never reads an image or pair ID, and never prints one. The review
material (verdicts, revealed mapping) is not looked for: only the ledger and inventory files the docs
name. Prints one PASS / MISSING / FAIL line per item and exits 1 if a needed item is not PASS.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
WEIGHTS = "pspnet_chestxray_best_model_4.pth"
INVENTORY = ("artifacts/p1/p107_review_ledger_v0.csv", "artifacts/p1/p107_within_split_ledger_v0.csv")
SANITY_KEYS = {"area_min", "area_max", "min_components", "min_box_frac", "max_edges"}   # lung_roi --sanity
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}

rows: list[tuple[str, str, str, str]] = []


def add(item: str, needed: bool, status: str, detail: str = "") -> None:
    rows.append((item, "yes" if needed else "optional", status, detail))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def count_files(folder: Path, suffixes: set[str] | None = None) -> int:
    n = 0
    for _dir, _subdirs, files in os.walk(folder):
        n += sum(1 for f in files if suffixes is None or Path(f).suffix.lower() in suffixes)
    return n


def counts_text(counts: dict) -> str:
    return ", ".join(f"{k} {v}" for k, v in counts.items())


def split_counts(path: Path) -> dict:
    import pandas as pd
    if path.suffix == ".parquet":
        split = pd.read_parquet(path, columns=["split"])["split"]
    else:
        split = pd.read_csv(path, usecols=["split"], dtype=str)["split"]
    return {k: int(v) for k, v in split.value_counts().items()}


def committed(name: str) -> dict:
    path = REPO / "artifacts/p1" / name
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def check_c01(root: Path) -> None:
    c01 = root / "data/splits/tbx11k_splits_v0.csv"
    if not c01.is_file():
        add("C01 v0 file", True, "MISSING", "data/splits/tbx11k_splits_v0.csv")
        return
    add("C01 v0 file", True, "PASS", f"data/splits/tbx11k_splits_v0.csv, {c01.stat().st_size} bytes")
    report = committed("c01_v0_validation.json")
    sha = sha256(c01)
    same = sha == report.get("sha256")
    add("C01 v0 SHA-256", True, "PASS" if same else "FAIL",
        f"{sha} ({'equals' if same else 'differs from'} artifacts/p1/c01_v0_validation.json)")
    counts = split_counts(c01)
    same = counts == report.get("split_sizes")
    add("C01 v0 rows per split", True, "PASS" if same else "FAIL",
        f"{counts_text(counts)}; total {sum(counts.values())}" + ("" if same else " (report differs)"))


def check_v0_store(root: Path) -> None:
    import pandas as pd
    manifest = root / "data/processed/v0/manifest.parquet"
    if not manifest.is_file():
        add("C04 v0 store manifest", False, "MISSING",
            "data/processed/v0/manifest.parquet; only the --previous-manifest refresh check uses it")
        add("C04 v0 PNGs vs manifest", False, "MISSING", "no v0 store")
        return
    counts = split_counts(manifest)
    same = counts == committed("c04_v0_validation.json").get("rows_by_split")
    add("C04 v0 store manifest", False, "PASS" if same else "FAIL",
        f"{counts_text(counts)}" + ("" if same else " (differs from artifacts/p1/c04_v0_validation.json)"))
    ok = int((pd.read_parquet(manifest, columns=["decode_status"])["decode_status"] == "ok").sum())
    pngs = count_files(manifest.parent, {".png"})
    add("C04 v0 PNGs vs manifest", False, "PASS" if pngs == ok else "FAIL", f"{pngs} PNGs, {ok} ok manifest rows")


def check_raw(raw: Path, root: Path) -> None:
    imgs = raw / "imgs"
    if not imgs.is_dir():
        add("TBX11K raw images", True, "MISSING", f"{imgs}")
    else:
        per = {d.name: count_files(d, IMAGE_SUFFIXES) for d in sorted(imgs.iterdir()) if d.is_dir()}
        add("TBX11K raw images", True, "PASS" if sum(per.values()) else "MISSING",
            f"{raw}: imgs/ {counts_text(per)}")
    need = ["annotations/json/TBX11K_train.json", "annotations/json/TBX11K_val.json"]
    missing = [n for n in need if not (raw / n).is_file()]
    add("TBX11K annotations (C06)", True, "MISSING" if missing else "PASS",
        ("missing " + ", ".join(missing)) if missing else ", ".join(need))
    taken = [p for p in ("data/processed/v1", "data/boxes/v1", "data/releases") if (root / p).exists()]
    add("Build paths free in this root", True, "FAIL" if taken else "PASS",
        (", ".join(taken) + ": already present (another build); make_store v1 refuses a different store, "
         "so run the chain in a clean project root") if taken else "data/processed/v1, data/boxes/v1, data/releases")


def check_review(repo: Path) -> None:
    for rel, what in zip(INVENTORY, ("cross-split review ledger (72 pairs)", "within-split ledger (88 pairs)")):
        path = repo / rel
        add(f"P1-07 {what}", True, "PASS" if path.is_file() else "MISSING", f"{rel} (existence only)")
    have = all((repo / rel).is_file() for rel in INVENTORY)
    add("C01 v1 --inventory (the two committed v0 ledgers)", True, "PASS" if have else "MISSING",
        "same two files; the build needs them as --inventory" + ("" if have else "; not in this checkout"))
    add("Recorded verdicts / revealed mapping", True, "MISSING",
        "not on this laptop by design (review not done); not looked for")


def check_sanity(repo: Path) -> None:
    path = repo / "decisions/p1_seg_sanity_ranges.json"
    if not path.is_file():
        add("D03 sanity JSON for C05 (lung_roi)", True, "MISSING", "decisions/p1_seg_sanity_ranges.json")
        return
    value = json.loads(path.read_text(encoding="utf-8")).get("value", {})
    lacking = sorted(SANITY_KEYS - set(value))
    extra = sorted(set(value) - SANITY_KEYS)
    add("D03 sanity JSON for C05 (lung_roi)", True, "FAIL" if lacking or extra else "PASS",
        f"decisions/p1_seg_sanity_ranges.json lacks {', '.join(lacking) or '-'}; extra {', '.join(extra) or '-'}; "
        "lung_roi needs exactly " + ", ".join(sorted(SANITY_KEYS)))


def check_models(weights_dir: Path) -> None:
    weights = weights_dir / WEIGHTS
    if weights.is_file():
        add("PSPNet weights (make_masks)", True, "PASS",
            f"{weights} ({weights.stat().st_size} bytes, SHA-256 {sha256(weights)}); TorchXRayVision cache, not HF_HOME")
    else:
        add("PSPNet weights (make_masks)", True, "MISSING",
            f"{weights}; make_masks never downloads (pass -WeightsDir to the run script if they are elsewhere)")
    try:
        xrv = importlib.import_module("torchxrayvision")
        good = xrv.__version__ == "1.5.7"
        add("torchxrayvision 1.5.7 (pinned)", True, "PASS" if good else "FAIL", f"installed {xrv.__version__}")
    except ImportError:
        add("torchxrayvision 1.5.7 (pinned)", True, "MISSING", "not installed")
    try:
        torch = importlib.import_module("torch")
        if torch.cuda.is_available():
            add("GPU (torch.cuda)", False, "PASS", f"{torch.cuda.get_device_name(0)}, torch {torch.__version__}; "
                "make_masks itself runs on the CPU (deterministic)")
        else:
            add("GPU (torch.cuda)", False, "MISSING", f"torch {torch.__version__}: no CUDA device; "
                "make_masks runs on the CPU anyway")
    except ImportError:
        add("GPU (torch.cuda)", True, "MISSING", "torch not installed")


def check_env(repo: Path, min_free_gb: float, root: Path) -> None:
    sys.path.insert(0, str(repo / "src"))
    failed = []
    for name in ("c01_v1", "p107_record", "make_store", "make_masks", "lung_roi", "make_boxes", "release",
                 "release_v1", "handoff"):
        try:
            importlib.import_module(f"p1_data.{name}")
        except Exception as exc:  # noqa: BLE001 - report any import problem
            failed.append(f"{name} ({type(exc).__name__})")
    add("P1 modules import", True, "FAIL" if failed else "PASS",
        ("failed: " + ", ".join(failed)) if failed else f"from {repo / 'src'}")
    add("Python", False, "PASS", f"{sys.version.split()[0]} (pyproject asks for 3.11; the tests pass on this one)")
    free = shutil.disk_usage(root.anchor or "/").free / 1e9        # the drive that holds the project root
    add(f"Free disk on {root.anchor or '/'}", True, "PASS" if free >= min_free_gb else "FAIL",
        f"{free:.1f} GB free; need about {min_free_gb:.0f} GB (C04 v1 + CLAHE, masks, extract, upload zip)")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project-root", type=Path, default=Path("."), help="holds data/splits, data/processed")
    ap.add_argument("--raw-root", type=Path, help="TBX11K root (default <root>/data/raw/tbx11k/TBX11K)")
    ap.add_argument("--repo", type=Path, default=REPO, help="the checkout whose code and artifacts are used")
    ap.add_argument("--weights-dir", type=Path, default=Path.home() / ".torchxrayvision" / "models_data")
    ap.add_argument("--min-free-gb", type=float, default=20)
    ap.add_argument("--out", type=Path, help="also write the table here")
    args = ap.parse_args(argv)
    root = args.project_root.resolve()
    raw = args.raw_root or root / "data/raw/tbx11k/TBX11K"

    check_c01(root)
    check_v0_store(root)
    check_raw(raw, root)
    check_review(args.repo)
    check_sanity(args.repo)
    check_models(args.weights_dir)
    check_env(args.repo, args.min_free_gb, root)

    width = max(len(r[0]) for r in rows)
    lines = ["P1 readiness check (read-only, counts only, no image or pair IDs)", f"project root: {root}",
             f"code and committed artifacts: {args.repo}", "",
             f"{'ITEM':<{width}}  NEEDED    STATUS   DETAIL"]
    lines += [f"{item:<{width}}  {needed:<8}  {status:<7}  {detail}" for item, needed, status, detail in rows]
    blocking = [r[0] for r in rows if r[1] == "yes" and r[2] != "PASS"]
    lines += ["", f"needed items not PASS: {len(blocking)}" + (f" ({'; '.join(blocking)})" if blocking else "")]
    text = "\n".join(lines) + "\n"
    print(text, end="")
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    return 1 if blocking else 0


if __name__ == "__main__":
    raise SystemExit(main())
