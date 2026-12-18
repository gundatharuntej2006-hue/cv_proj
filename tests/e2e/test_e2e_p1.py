"""P1: the documented build order on a synthetic tree, through the real CLIs, and what the next role is told."""
from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from conftest import RELEASE, sha256  # noqa: E402
from e2e_helpers import cli, ok  # noqa: E402
from p1_synthetic_tree import IMAGES  # noqa: E402


def _ids_in(text: str) -> list[str]:
    return [i for i in IMAGES if re.search(rf"(?<![A-Za-z0-9_-]){i}(?![A-Za-z0-9_-])", text)]


def _index(world) -> Path:
    return world["extract"] / f"data/releases/{RELEASE}-handoff.json"


def test_handoff_prints_the_three_values_and_no_image_ids(p1_world):
    out = p1_world["handoff_out"] + p1_world["release_out"]
    extract = p1_world["extract"]
    assert sha256(extract / "data/releases/tbx11k.json") in out
    assert sha256(extract / "extract_sha256.json") in out
    assert not _ids_in(out)


def test_handoff_verify_and_release_verify_handoff_deep(p1_world):
    extract = p1_world["extract"]
    out = ok(cli("-m", "p1_data.handoff", "verify", str(extract)))
    assert sha256(extract / "extract_sha256.json") in out and not _ids_in(out)
    out = ok(cli("-m", "p1_data.release", "verify", "--index", str(_index(p1_world)), "--data-root", str(extract),
                 "--handoff", "--deep"))
    assert not _ids_in(out)


def test_extract_holds_only_train_and_development(p1_world):
    import pandas as pd
    index = json.loads(_index(p1_world).read_text("utf-8"))
    c01 = pd.read_csv(p1_world["extract"] / index["files"]["c01"]["path"], dtype=str)
    assert set(c01["split"]) == {"train", "development"}
    assert index["files"]["c01"]["sha256"] != p1_world["c01_sha"]        # fewer rows, so a different file hash
    assert len(c01) == 7                                                 # 12 images, minus 1 duplicate, minus 4 sealed/calibration


def test_release_verify_handoff_on_the_full_release_is_refused(p1_world):
    """The full release holds calibration and sealed rows: a recipient's --handoff scope check must fail."""
    root = p1_world["root"]
    proc = cli("-m", "p1_data.release", "verify", "--index", str(root / f"data/releases/{RELEASE}.json"),
               "--data-root", str(root), "--expect", f"C01={p1_world['c01_sha']}", "--handoff", "--deep")
    assert proc.returncode == 1
    assert not _ids_in(proc.stdout + proc.stderr)


def test_wrong_expected_c01_sha_is_refused_and_the_right_one_passes(p1_world):
    root = p1_world["root"]
    index = str(root / f"data/releases/{RELEASE}.json")
    bad = cli("-m", "p1_data.release", "verify", "--index", index, "--data-root", str(root),
              "--expect", "C01=" + "0" * 64)
    assert bad.returncode == 1
    ok(cli("-m", "p1_data.release", "verify", "--index", index, "--data-root", str(root),
           "--expect", f"C01={p1_world['c01_sha']}", "--deep"))


def test_make_store_refuses_a_stale_c01_file(p1_world, tmp_path):
    """The v0 CSV with the published v1 hash, or the v1 CSV with another hash: nothing is built."""
    for csv, sha in ((p1_world["v0"], p1_world["c01_sha"]), (p1_world["v1"], "f" * 64)):
        proc = cli("-m", "p1_data.make_store", "--raw-root", str(p1_world["raw"]), "--version", "v9",
                   "--c01", str(csv), "--c01-sha256", sha, "--project-root", str(tmp_path), cwd=tmp_path)
        assert proc.returncode != 0
        assert not (tmp_path / "data/processed/v9").exists()


def test_release_is_immutable_and_a_rerun_over_the_same_inputs_changes_nothing(p1_world):
    root, raw = p1_world["root"], p1_world["raw"]
    index = root / f"data/releases/{RELEASE}.json"
    before = sha256(index)
    args = ["-m", "p1_data.release_v1", "--raw-root", str(raw), "--data-root", str(root), "--release-id", RELEASE,
            "--c01-sha256", p1_world["c01_sha"], "--c01-report", "artifacts/p1/c01_v1_report.json", "--clahe",
            "--masks", "data/processed/v1/lung_masks.parquet",
            "--masks-report", "artifacts/p1/c05_masks_v1_validation.json", "--sanity", "sanity.json"]
    ok(cli(*args, cwd=root))
    assert sha256(index) == before
    at = args.index("--c01-sha256") + 1
    stale = cli(*args[:at], "e" * 64, *args[at + 1:], cwd=root)
    assert stale.returncode != 0
    assert sha256(index) == before


def test_handoff_out_must_be_new_and_a_changed_or_extra_file_is_caught(p1_world):
    extract = p1_world["extract"]
    again = cli("-m", "p1_data.handoff", "--index", str(p1_world["root"] / f"data/releases/{RELEASE}.json"),
                "--data-root", str(p1_world["root"]), "--out", str(extract))
    assert again.returncode != 0
    copy = p1_world["base"] / "tampered"
    shutil.copytree(extract, copy)
    victim = sorted(copy.rglob("*.png"))[0]
    original = victim.read_bytes()
    victim.write_bytes(original + b"x")
    proc = cli("-m", "p1_data.handoff", "verify", str(copy))
    assert proc.returncode == 1 and not _ids_in(proc.stdout + proc.stderr)
    victim.write_bytes(original)
    (copy / "stray.txt").write_text("x")
    assert cli("-m", "p1_data.handoff", "verify", str(copy)).returncode == 1       # an unlisted file
    (copy / "stray.txt").unlink()
    ok(cli("-m", "p1_data.handoff", "verify", str(copy)))


def test_a_resaved_manifest_changes_the_folder_sha_every_part_compares(p1_world):
    extract = p1_world["extract"]
    copy = p1_world["base"] / "resaved"
    shutil.copytree(extract, copy)
    manifest = copy / "extract_sha256.json"
    manifest.write_text(json.dumps(json.loads(manifest.read_text("utf-8")), indent=1), encoding="utf-8")
    out = ok(cli("-m", "p1_data.handoff", "verify", str(copy)))
    assert sha256(manifest) in out and sha256(extract / "extract_sha256.json") not in out
