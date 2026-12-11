"""End-to-end: p1_data.release_v1 on a synthetic TBX11K-like tree (generated images, stub segmenter)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from p1_data import make_masks, make_store, release, release_v1
from p1_data.store import file_sha256

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p1_synthetic_tree import SANITY, write_tree  # noqa: E402
from test_p1_segmentation import FAKE_WEIGHTS, StubSegmenter  # noqa: E402

DETECTOR_KEYS = {"c01", "c04", "c04.clahe", "c05", "c06.train.full", "c06.development.full",
                 "c06.train.m0.10", "c06.development.m0.10"}


@pytest.fixture
def tree(tmp_path):
    """C01 v0 and v1 built, the v0 store, and stub masks on v0 (the expected real order of work)."""
    root = tmp_path / "proj"
    raw, v0, v1, _changes, _report = write_tree(root)
    assert make_store.main(["--raw-root", str(raw), "--c01", str(v0), "--project-root", str(root),
                            "--report", str(root / "artifacts/p1/c04_v0_validation.json")]) == 0
    digest = json.loads((root / "artifacts/p1/c04_v0_validation.json").read_text(encoding="utf-8"))["pixel_digest"]
    assert make_masks.main(["--project-root", str(root), "--c04-pixel-digest", digest],
                           segmenter=StubSegmenter(), weights_sha256=FAKE_WEIGHTS) == 0
    (root / "sanity.json").write_text(json.dumps(SANITY), encoding="utf-8")
    exposure = tmp_path / "private_exposure.csv"  # outside the data root, as for real declarations
    exposure.write_text("member,image_id,kind\nP2,h4,scored_with_labels\nP3,tb3,viewed\n", encoding="utf-8")
    return root, raw, file_sha256(v1), exposure


def _args(root, raw, sha, *extra):
    return ["--raw-root", str(raw), "--data-root", str(root), "--release-id", "tbx11k-r1", "--c01-sha256", sha,
            "--c01-report", "artifacts/p1/c01_v1_report.json", "--c01-changes", "artifacts/p1/c01_v1_changes.csv",
            "--v0", "data/splits/tbx11k_splits_v0.csv", "--previous-manifest", "data/processed/v0/manifest.parquet",
            *extra]


def _full(root, raw, sha, exposure, *extra):
    return _args(root, raw, sha, "--clahe", "--masks", "data/processed/v0/lung_masks.parquet",
                 "--masks-report", "artifacts/p1/c05_masks_v0_validation.json",
                 "--mask-c04", "data/processed/v0/manifest.parquet", "--sanity", "sanity.json",
                 "--exposure", str(exposure), *extra)


def test_end_to_end_release_with_every_detector_key(tree, capsys):
    root, raw, sha, exposure = tree
    assert release_v1.main(_full(root, raw, sha, exposure)) == 0
    index = json.loads((root / "data/releases/tbx11k-r1.json").read_text(encoding="utf-8"))
    assert set(index["files"]) == DETECTOR_KEYS and index["status"] == "provisional"
    for key, item in index["files"].items():
        assert item["sha256"] == file_sha256(root / item["path"]), key
    assert index["files"]["c01"]["sha256"] == sha
    verify = json.loads((root / "artifacts/p1/tbx11k-r1_verify.json").read_text(encoding="utf-8"))
    assert verify["all_pass"]
    assert any(c["check"].endswith("pixel digest recomputed from the PNGs") for c in verify["checks"])
    c04 = json.loads((root / "artifacts/p1/c04_v1_validation.json").read_text(encoding="utf-8"))
    assert c04["refresh"]["n_dropped"] == 1 and c04["refresh"]["n_split_changed"] == 1
    clahe = next(e for e in index["entries"] if e.get("variant") == "clahe")
    standard = next(e for e in index["entries"] if e["contract"] == "C04" and "variant" not in e)
    assert clahe["pixel_digest"]["value"] != standard["pixel_digest"]["value"]
    notes = (root / "artifacts/p1/tbx11k-r1_notes_generated.md").read_text(encoding="utf-8")
    assert "## 3. Change list" in notes and "## 4. Exposure" in notes
    assert "| confirmed P1-07 duplicate | train | excluded_duplicate | 1 |" in notes
    out = capsys.readouterr().out
    from p1_synthetic_tree import IMAGES
    for text in (notes, out, json.dumps(index), (root / "data/releases/tbx11k-r1.NOTICE.md").read_text("utf-8")):
        assert not any(f" {i} " in text or f"`{i}`" in text or f'"{i}"' in text for i in IMAGES)
    # the detector's reader accepts the files map (only the format string is P1's TA-34/35 draft)
    from p3_det.data.config import ReleaseIndex
    files = ReleaseIndex(root / "data/releases/tbx11k-r1.json", "x", index["files"])
    for key in DETECTOR_KEYS - {"c04.clahe"}:
        path, digest = files.entry(root, key)
        assert file_sha256(path) == digest


def test_rerun_is_unchanged_and_verify_catches_later_edits(tree):
    root, raw, sha, exposure = tree
    assert release_v1.main(_full(root, raw, sha, exposure)) == 0
    before = (root / "data/releases/tbx11k-r1.json").read_bytes()
    assert release_v1.main(_full(root, raw, sha, exposure)) == 0
    assert (root / "data/releases/tbx11k-r1.json").read_bytes() == before
    crop = root / "data/boxes/v1/coco_development_m0.10.json"
    crop.write_bytes(crop.read_bytes().replace(b'"width"', b'"width" ', 1))
    assert release.main(["verify", "--index", str(root / "data/releases/tbx11k-r1.json"),
                         "--data-root", str(root)]) == 1


def test_full_image_only_release_without_masks_or_clahe(tree):
    root, raw, sha, _exposure = tree
    assert release_v1.main(_args(root, raw, sha)) == 0
    index = json.loads((root / "data/releases/tbx11k-r1.json").read_text(encoding="utf-8"))
    assert set(index["files"]) == {"c01", "c04", "c06.train.full", "c06.development.full"}
    assert not (root / "data/processed/v1-clahe").exists() and not (root / "data/processed/v1/lung_roi.parquet").exists()


def test_stops_on_wrong_c01_sha_before_building(tree):
    root, raw, _sha, _exposure = tree
    assert release_v1.main(_args(root, raw, "0" * 64)) == 3
    assert not (root / "data/processed/v1").exists() and not (root / "data/releases").exists()


def test_masks_need_report_and_sanity(tree):
    root, raw, sha, _exposure = tree
    with pytest.raises(SystemExit):
        release_v1.main(_args(root, raw, sha, "--masks", "data/processed/v0/lung_masks.parquet"))
