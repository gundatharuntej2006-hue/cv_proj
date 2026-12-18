"""Build and use the offline dependency dataset for P3 Kaggle training (one private Kaggle dataset).

    python -m p3_ops.kaggle_deps build --python-version 3.11 [--weights dfine_s_coco.pth] [--wheels-from DIR]
        -> artifacts/p3/kaggle/deps/  (upload it yourself as a PRIVATE Kaggle dataset; this tool never uploads)

The folder holds the pinned wheels of requirements/p3-kaggle-lock.txt for the Kaggle Python (no torch,
torchvision, CUDA or triton wheels: the Kaggle image provides those and they are kept as constraints),
the pinned D-FINE commit as a git bundle, the COCO initial weights, and a hash manifest. The notebook
verifies the manifest SHA-256, installs with ``pip --no-index`` and restores D-FINE from the bundle,
so every part installs byte-identical packages and no session depends on the network.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import subprocess
import sys
import tempfile
from importlib import metadata
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "artifacts" / "p3" / "kaggle" / "deps"
LOCK = REPO / "requirements" / "p3-kaggle-lock.txt"
DFINE_DIR = REPO / "third_party" / "D-FINE"
MANIFEST = "p3_kaggle_deps_manifest.json"
DFINE_BUNDLE = "dfine/dfine.bundle"
PROVIDED_BY_IMAGE = ("torch", "torchvision", "triton", "nvidia")
KAGGLE_PLATFORMS = ("manylinux2014_x86_64", "manylinux_2_17_x86_64", "manylinux_2_28_x86_64")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _provided_by_image(wheel: Path) -> bool:
    name = wheel.name.split("-", 1)[0].lower().replace("_", "-")
    return any(name == p or name.startswith(p + "-") for p in PROVIDED_BY_IMAGE)


def build(out: Path = OUT, *, python_version: str, weights: Path | None = None, wheels_from: Path | None = None,
          init_url: str | None = None, lock: Path = LOCK, dfine: Path = DFINE_DIR) -> Path:
    from p3_det.setup import setup

    out = Path(out)
    if out.exists():
        raise FileExistsError(f"{out} exists; build the deps dataset into a new folder")
    commit = setup(dfine)                                     # pinned, clean checkout only
    wheels = out / "wheels"
    wheels.mkdir(parents=True)
    shutil.copyfile(lock, out / "p3-kaggle-lock.txt")
    if wheels_from is not None:
        for wheel in sorted(Path(wheels_from).glob("*.whl")):
            shutil.copyfile(wheel, wheels / wheel.name)
    else:
        cmd = [sys.executable, "-m", "pip", "download", "-q", "-r", str(lock), "-d", str(wheels),
               "--only-binary=:all:", "--implementation", "cp", "--python-version", python_version]
        for tag in KAGGLE_PLATFORMS:
            cmd += ["--platform", tag]
        subprocess.run(cmd, check=True)
    for wheel in wheels.glob("*.whl"):
        if _provided_by_image(wheel):
            wheel.unlink()
    (out / "dfine").mkdir()
    subprocess.run(["git", "-C", str(dfine), "bundle", "create", str(out / DFINE_BUNDLE), "HEAD"], check=True,
                   capture_output=True)
    if weights is None:
        if init_url is None:
            from p3_det.train.config import load_run_config

            init_url = load_run_config("dfine_512.yaml").model["init_url"]
        import urllib.request

        (out / "weights").mkdir()
        urllib.request.urlretrieve(init_url, out / "weights" / init_url.rsplit("/", 1)[-1])
    else:
        (out / "weights").mkdir()
        shutil.copyfile(weights, out / "weights" / Path(weights).name)
    files = {p.relative_to(out).as_posix(): _sha256(p) for p in sorted(out.rglob("*")) if p.is_file()}
    manifest = {"format": "p3_kaggle_deps_v1", "python_version": python_version, "platforms": list(KAGGLE_PLATFORMS),
                "dfine_commit": commit, "lock_sha256": _sha256(lock), "files": files,
                "note": "torch, torchvision and CUDA come from the Kaggle image and are never reinstalled"}
    (out / MANIFEST).write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return out / MANIFEST


def find(root: Path) -> Path:
    """The one deps dataset folder under ``root`` (e.g. /kaggle/input)."""
    found = sorted(Path(root).glob(f"**/{MANIFEST}"))
    if len(found) != 1:
        raise RuntimeError(f"Attach exactly one P3 deps dataset (found {len(found)})")
    return found[0].parent


def verify(deps_dir: Path, expected_sha256: str) -> dict:
    """Check the manifest SHA-256 and every listed file; refuse unlisted files."""
    deps_dir = Path(deps_dir)
    manifest_path = deps_dir / MANIFEST
    if _sha256(manifest_path) != expected_sha256.lower():
        raise ValueError("P3 deps manifest SHA-256 differs from the approved value")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    present = {p.relative_to(deps_dir).as_posix() for p in deps_dir.rglob("*") if p.is_file()} - {MANIFEST}
    if manifest.get("format") != "p3_kaggle_deps_v1" or present != set(manifest["files"]):
        raise ValueError("P3 deps dataset files differ from its manifest")
    for name, digest in manifest["files"].items():
        if _sha256(deps_dir / name) != digest:
            raise ValueError(f"P3 deps file SHA-256 mismatch: {name}")
    return manifest


def install_command(deps_dir: Path, constraints: Path) -> list[str]:
    return [sys.executable, "-m", "pip", "install", "-q", "--no-index", "--find-links", str(Path(deps_dir) / "wheels"),
            "-r", str(Path(deps_dir) / "p3-kaggle-lock.txt"), "-c", str(constraints)]


def install(deps_dir: Path, manifest: dict, bundle_lock: Path) -> None:
    """Offline pip install of the pinned lock; torch/torchvision stay as the image provides them."""
    if _sha256(Path(deps_dir) / "p3-kaggle-lock.txt") != _sha256(bundle_lock):
        raise ValueError("The deps dataset was built from a different requirements lock than the code bundle")
    if manifest["python_version"] != ".".join(platform.python_version_tuple()[:2]):
        raise ValueError(f"The deps dataset targets Python {manifest['python_version']}, "
                         f"this session runs {platform.python_version()}")
    pins = []
    for name in ("torch", "torchvision"):
        try:
            pins.append(f"{name}=={metadata.version(name)}\n")
        except metadata.PackageNotFoundError:
            pass
    with tempfile.TemporaryDirectory() as work:
        constraints = Path(work) / "image_constraints.txt"
        constraints.write_text("".join(pins), encoding="utf-8")
        subprocess.run(install_command(deps_dir, constraints), check=True)


def restore_dfine(deps_dir: Path, dest: Path) -> str:
    """Clone the bundled D-FINE commit to ``dest`` and verify the pin (p3_det.setup)."""
    from p3_det.setup import PIN, setup

    dest = Path(dest)
    if not dest.exists():
        subprocess.run(["git", "clone", "-q", str(Path(deps_dir) / DFINE_BUNDLE), str(dest)], check=True)
        subprocess.run(["git", "-C", str(dest), "checkout", "-q", "--detach", PIN], check=True)
    return setup(dest)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="build the deps folder locally (needs network unless --wheels-from/--weights)")
    b.add_argument("--python-version", required=True, help="Kaggle image Python, e.g. 3.11 (print it in a CPU session)")
    b.add_argument("--out", type=Path, default=OUT)
    b.add_argument("--weights", type=Path, help="Already downloaded COCO weights (dfine_s_coco.pth)")
    b.add_argument("--wheels-from", type=Path, help="Folder of already downloaded wheels for that Python")
    a = ap.parse_args(argv)
    manifest = build(a.out, python_version=a.python_version, weights=a.weights, wheels_from=a.wheels_from)
    n = len(json.loads(manifest.read_text())["files"])
    print(f"wrote {manifest.parent} ({n} files). Manifest SHA-256 (DEPS_MANIFEST_SHA256 in the notebook): "
          f"{_sha256(manifest)}\nUpload the folder as a PRIVATE Kaggle dataset, unchanged, from each account.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
