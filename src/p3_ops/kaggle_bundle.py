"""Zip the current P3 code and configuration snapshots for a PRIVATE Kaggle dataset.

    python -m p3_ops.kaggle_bundle            # -> artifacts/p3/kaggle/p3_code_bundle.zip

Contains code only: src/p3_det, src/p3_ops, src/p3_xai, src/tbcore (seeding identical to a full checkout),
notebooks/p3 (*.py, *.ipynb), requirements/p3.txt, the pinned requirements/p3-kaggle-lock.txt and the Kaggle plan.
No images, checkpoints, credentials or third_party. Includes D08/D09 and P3
decision snapshots so training cannot silently switch to missing preprocessing.
The hash manifest identifies the exact local sources, including uncommitted fixes.
"""
from __future__ import annotations

import argparse
import sys
import hashlib
import json
import os
import subprocess
import tempfile
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "artifacts" / "p3" / "kaggle" / "p3_code_bundle.zip"
INCLUDE = [("src/p3_det", "*.py"), ("src/p3_det", "*.yaml"), ("src/p3_ops", "*.py"), ("src/p3_xai", "*.py"),
           ("src/tbcore", "*.py"), ("notebooks/p3", "*.py"), ("notebooks/p3", "*.ipynb")]
FILES = ["requirements/p3.txt", "requirements/p3-kaggle-lock.txt", "src/p3_det/configs/kaggle_plan.json",
         "decisions/p2_clahe.json", "decisions/p2_crop_margin.json"]
ALLOWED_SUFFIXES = {".py", ".yaml", ".ipynb", ".txt", ".json"}


def bundle_files(repo: Path = REPO) -> list[Path]:
    out = [repo / f for f in FILES]
    for folder, pattern in INCLUDE:
        out += [p for p in (repo / folder).rglob(pattern) if "__pycache__" not in p.parts]
    out += list((repo / "decisions").glob("p3_*.json"))
    plan = repo / "decisions/p4_analysis_plan.json"
    if plan.is_file():
        out.append(plan)
    return sorted(set(out))


def build(out: Path = OUT, repo: Path = REPO) -> Path:
    files = bundle_files(repo)
    bad = [p for p in files if p.suffix not in ALLOWED_SUFFIXES]
    if bad:
        raise RuntimeError(f"unexpected file types in the bundle: {bad}")
    out.parent.mkdir(parents=True, exist_ok=True)
    contents = {p.relative_to(repo).as_posix(): p.read_bytes() for p in files}
    manifest = {"format": "p3_code_snapshot_v1", "files": {
        name: hashlib.sha256(raw).hexdigest() for name, raw in contents.items()},
        "note": "Configuration snapshot; does not establish decision approval or pre-registration"}
    try:
        manifest["git_sha"] = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
        manifest["working_tree_dirty"] = bool(subprocess.check_output(
            ["git", "-C", str(repo), "status", "--porcelain"], text=True).strip())
    except (OSError, subprocess.CalledProcessError):
        manifest["git_sha"], manifest["working_tree_dirty"] = None, None
    with tempfile.NamedTemporaryFile(dir=out.parent, suffix=".zip", delete=False) as f:
        temporary = Path(f.name)
    try:
        with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as archive:
            for name, raw in contents.items():
                archive.writestr(name, raw)
            archive.writestr("p3_bundle_manifest.json", json.dumps(manifest, indent=2))
        os.replace(temporary, out)
    finally:
        temporary.unlink(missing_ok=True)
    return out


def verify(repo: Path) -> dict:
    """Verify the extracted files before a notebook uses a bundled snapshot."""
    manifest = json.loads((repo / "p3_bundle_manifest.json").read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("format") != "p3_code_snapshot_v1":
        raise ValueError("Unsupported P3 code snapshot")
    expected = manifest.get("files")
    paths = {p.relative_to(repo).as_posix(): p for p in bundle_files(repo) if p.is_file()}
    if not isinstance(expected, dict) or paths.keys() != expected.keys():
        raise ValueError("P3 code snapshot files differ from the manifest")
    # src/ is on sys.path, so any unlisted file there (a stray module, .pth or package) could change the run.
    extra = [p for p in (repo / "src").rglob("*")
             if p.is_file() and "__pycache__" not in p.parts and p.relative_to(repo).as_posix() not in expected]
    if extra:
        raise ValueError(f"P3 code snapshot has {len(extra)} unlisted file(s) under src/")
    for name, path in paths.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected[name]:
            raise ValueError(f"P3 code snapshot hash mismatch: {name}")
    return manifest


def main(argv=None) -> int:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args(argv)
    p = build()
    n = len(zipfile.ZipFile(p).namelist())
    print(f"wrote {p} ({n} files, {p.stat().st_size / 1e6:.2f} MB). Upload it as a PRIVATE Kaggle dataset.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
