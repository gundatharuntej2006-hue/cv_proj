"""C06 writer (p1_data.make_boxes) and C05 ROI table (p1_data.lung_roi) on a synthetic TBX11K tree."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

from p1_data import boxes, lung_roi, make_boxes, make_masks, make_store
from p1_data.store import file_sha256

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p1_synthetic_tree import IMAGES, SANITY, write_tree  # noqa: E402
from test_p1_segmentation import FAKE_WEIGHTS, StubSegmenter  # noqa: E402


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """C01 v1, the v0 and v1 stores, and stub-segmenter masks made on the v0 store."""
    root = tmp_path_factory.mktemp("p1tree")
    raw, v0, v1, _changes, _report = write_tree(root)
    assert make_store.main(["--raw-root", str(raw), "--c01", str(v0), "--project-root", str(root),
                            "--report", str(root / "artifacts/p1/c04_v0_validation.json")]) == 0
    assert make_store.main(["--raw-root", str(raw), "--version", "v1", "--c01", str(v1), "--project-root",
                            str(root), "--previous-manifest", "data/processed/v0/manifest.parquet",
                            "--report", str(root / "artifacts/p1/c04_v1_validation.json")]) == 0
    digest = json.loads((root / "artifacts/p1/c04_v0_validation.json").read_text(encoding="utf-8"))["pixel_digest"]
    assert make_masks.main(["--project-root", str(root), "--c04-pixel-digest", digest],
                           segmenter=StubSegmenter(), weights_sha256=FAKE_WEIGHTS) == 0
    (root / "sanity.json").write_text(json.dumps(SANITY), encoding="utf-8")
    return root, raw


def _roi_args(root, *extra):
    return ["--project-root", str(root), "--masks", "data/processed/v0/lung_masks.parquet",
            "--masks-report", "artifacts/p1/c05_masks_v0_validation.json",
            "--c04", "data/processed/v1/manifest.parquet", "--mask-c04", "data/processed/v0/manifest.parquet",
            "--sanity", "sanity.json", *extra]


def _c01(root):
    return boxes._read_c01(root / "data/splits/tbx11k_splits_v1.csv")


# --------------------------------------------------------------------------- C05


def test_c05_rows_fallback_and_failures(built):
    root, _raw = built
    assert lung_roi.main(_roi_args(root)) == 0
    roi = pd.read_parquet(root / "data/processed/v1/lung_roi.parquet")
    assert list(roi.columns) == lung_roi.C05_COLUMNS == make_boxes_c05_columns()
    assert set(roi.image_id) == {i for i, v in IMAGES.items() if v[2] in ("train", "development")} - {"h3"}
    assert roi.margin.round(6).eq(0.1).all() and roi.image_id.is_unique
    tb4 = roi[roi.image_id == "tb4"].iloc[0]
    assert tb4.fallback_full and not tb4.sanity_pass and "area" in tb4.fail_reasons
    assert [tb4.crop_x0, tb4.crop_y0, tb4.crop_x1, tb4.crop_y1] == [0, 0, 512, 512]
    ok = roi[roi.image_id != "tb4"]
    assert not ok.fallback_full.any() and ok.sanity_pass.all() and ok.fail_reasons.eq("").all()
    assert (ok.crop_x0 < ok.lung_x0).all() and (ok.crop_x1 > ok.lung_x1).all()
    failures = pd.read_csv(root / "data/processed/v1/seg_failure.csv", keep_default_na=False)
    assert list(failures.image_id) == ["tb4"] and failures.split.tolist() == ["development"]
    report = json.loads((root / "artifacts/p1/c05_roi_v1_validation.json").read_text(encoding="utf-8"))
    assert report["all_pass"] and report["by_split"]["development"]["fallback_full"] == 1
    assert report["inputs"]["sanity"]["thresholds"] == SANITY and "D03" in report["status"]
    assert "tb4" not in json.dumps(report)  # counts only
    from tbcore.validators import validate_c05_lung_roi
    validate_c05_lung_roi(root / "data/processed/v1/lung_roi.parquet")
    assert lung_roi.main(_roi_args(root)) == 0  # rerun: unchanged


def make_boxes_c05_columns():
    from p1_data.mocks import C05_COLUMNS
    return C05_COLUMNS


def test_c05_refuses_bad_inputs(built, tmp_path):
    root, _raw = built
    assert lung_roi.main(_roi_args(root, "--splits", "train", "internal_test")) == 3
    bad = root / "sanity_bad.json"
    bad.write_text(json.dumps({**SANITY, "extra": 1}), encoding="utf-8")
    args = _roi_args(root)
    args[args.index("sanity.json")] = "sanity_bad.json"
    assert lung_roi.main(args) == 3
    # masks claimed for another C04 (the v1 manifest is not what the masks report names)
    args = _roi_args(root)
    args[args.index("data/processed/v0/manifest.parquet")] = "data/processed/v1/manifest.parquet"
    assert lung_roi.main(args) == 3


def test_c05_refuses_tampered_mask(built, tmp_path):
    import shutil
    root, _raw = built
    copy = tmp_path / "copy"
    shutil.copytree(root, copy)
    # tb1 is in train, which C05 reads; glob order is filesystem-dependent and could
    # pick a mask outside the checked splits (e.g. internal_test), so the test was flaky.
    mask = copy / "data/processed/v0/tbx11k/masks/tb1.png"
    assert mask.is_file()
    mask.write_bytes(mask.read_bytes() + b"x")
    assert lung_roi.main(_roi_args(copy)) == 3


def test_sanity_rules_each_reason():
    row = pd.Series({"lung_area_frac": 0.01, "n_components": 1, "lung_x0": 0, "lung_y0": 0, "lung_x1": 100,
                     "lung_y1": 512, "edges_touched": 3})
    assert lung_roi.fail_reasons(row, SANITY) == ["area", "components", "bbox_size", "truncated"]
    row = pd.Series({"lung_area_frac": 0.4, "n_components": 2, "lung_x0": 60, "lung_y0": 80, "lung_x1": 450,
                     "lung_y1": 430, "edges_touched": 0})
    assert lung_roi.fail_reasons(row, SANITY) == []
    assert lung_roi.crop_for_margin((60, 80, 450, 430), 0.10) == (21, 45, 489, 465)


# --------------------------------------------------------------------------- C06


def test_c06_full_files_validate_and_scale_boxes(built):
    root, raw = built
    assert lung_roi.main(_roi_args(root)) == 0
    assert make_boxes.main(["--raw-root", str(raw), "--data-root", str(root)]) == 0
    c01 = _c01(root)
    for split in ("train", "development"):
        doc = json.loads((root / f"data/boxes/v1/coco_{split}_full.json").read_text(encoding="utf-8"))
        assert boxes.validate_c06(doc, split=split, c01=c01).ok
    train = json.loads((root / "data/boxes/v1/coco_train_full.json").read_text(encoding="utf-8"))
    names = {img["id"]: img["file_name"] for img in train["images"]}
    assert set(names.values()) == {"h1", "s1", "tb1", "tb2"}  # h3 excluded in v1
    tb1 = [a for a in train["annotations"] if names[a["image_id"]] == "tb1"]
    assert tb1[0]["bbox"] == pytest.approx([150 * 512 / 600, 200 * 512 / 560, 60 * 512 / 600, 50 * 512 / 560])
    assert {a["tb_subtype"] for a in train["annotations"] if names[a["image_id"]] == "tb2"} == {"latent"}
    assert not (root / "data/boxes/v1/coco_train_m0.10.json").exists()
    report = json.loads((root / "artifacts/p1/c06_v1_build.json").read_text(encoding="utf-8"))
    assert report["all_pass"] and all(f["n_errors"] == 0 for f in report["files"])


def test_c06_cropped_files_and_outside_counts(built):
    root, raw = built
    assert lung_roi.main(_roi_args(root)) == 0
    assert make_boxes.main(["--raw-root", str(raw), "--data-root", str(root), "--c05",
                            "data/processed/v1/lung_roi.parquet", "--margins", "0.10", "--force"]) == 0
    reports = {(r.split, r.margin): r for r in boxes.validate_tree(root)}
    assert set(reports) == {("train", None), ("development", None), ("train", 0.10), ("development", 0.10)}
    assert all(r.ok for r in reports.values()), [e for r in reports.values() for e in r.errors]
    assert reports[("development", 0.10)].n_fallback == 1 and reports[("train", 0.10)].n_outside == 1
    outside = pd.read_csv(root / "data/boxes/v1/outside_crop_v1.csv")
    assert list(outside.columns) == boxes.OUTSIDE_COLUMNS and outside.image_id.tolist() == ["tb2"]
    counts = pd.read_csv(root / "data/boxes/v1/outside_crop_v1_counts.csv").set_index("split")
    assert counts.loc["train", "n_boxes_total"] == 4 and counts.loc["train", "n_fully_outside"] == 1
    assert counts.loc["train", "n_clipped"] == 1 and counts.loc["development", "n_fully_outside"] == 0
    crop = json.loads((root / "data/boxes/v1/coco_train_m0.10.json").read_text(encoding="utf-8"))
    clipped = [a for a in crop["annotations"] if a["visible_frac"] < 1]
    assert len(clipped) == 1 and clipped[0]["bbox"][0] == 0.0


def test_c06_refuses_sealed_splits_and_bad_annotations(built, tmp_path):
    import shutil
    root, raw = built
    for split in ("internal_test", "challenge_test"):
        assert make_boxes.main(["--raw-root", str(raw), "--data-root", str(root), "--splits", split,
                                "--report", "artifacts/p1/sealed.json"]) == 1
        assert not (root / f"data/boxes/v1/coco_{split}_full.json").exists()
    failed = json.loads((root / "artifacts/p1/sealed.FAILED.json").read_text(encoding="utf-8"))
    assert "refusing split" in failed["error"]
    bad_raw = tmp_path / "raw"
    shutil.copytree(raw, bad_raw)
    path = bad_raw / "annotations/json/TBX11K_train.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["annotations"][0]["category_id"] = 3
    path.write_text(json.dumps(doc), encoding="utf-8")
    before = file_sha256(root / "data/boxes/v1/coco_train_full.json") if (
        root / "data/boxes/v1/coco_train_full.json").exists() else None
    assert make_boxes.main(["--raw-root", str(bad_raw), "--data-root", str(root), "--force",
                            "--report", "artifacts/p1/bad.json"]) == 1
    if before:
        assert file_sha256(root / "data/boxes/v1/coco_train_full.json") == before
    assert "subtype" in json.loads((root / "artifacts/p1/bad.FAILED.json").read_text(encoding="utf-8"))["error"]


def test_c06_open_build_never_reads_the_val_annotations(built, tmp_path):
    """Train and development come from official train only, so their build must not open TBX11K_val.json,
    which also holds the sealed internal_test boxes."""
    import shutil
    root, raw = built
    c01 = _c01(root)
    c04 = pd.read_parquet(root / "data/processed/v1/manifest.parquet")
    assert make_boxes.officials_for(c01, ("train", "development")) == ("train",)
    assert make_boxes.officials_for(c01, ("development", "calibration")) == ("train", "val")
    reference, _, _ = make_boxes.build_all(raw_root=raw, c01=c01, c04=c04, splits=("train", "development"))
    no_val = tmp_path / "raw_no_val"
    shutil.copytree(raw, no_val)
    (no_val / "annotations/json/TBX11K_val.json").unlink()
    files, summaries, _ = make_boxes.build_all(raw_root=no_val, c01=c01, c04=c04, splits=("train", "development"))
    assert files == reference and len(summaries) == 2
    with pytest.raises(OSError):  # calibration comes from official val, so it does need that file
        make_boxes.build_all(raw_root=no_val, c01=c01, c04=c04, splits=("calibration",))
    with pytest.raises(make_boxes.BoxBuildError):
        make_boxes.read_tbx11k_boxes(raw, officials=("test",))


def test_c06_sealed_entry_builds_internal_test_only_under_a_claimed_token(built, tmp_path):
    """``sealed_full_document`` (used by p3_ops.sealed_run): refuses before the claim without opening
    any annotation file, then builds and checks the internal_test full-image document after it."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from tests.gate_tokens import write_gate_token
    root, raw = built
    c01 = _c01(root)
    c04 = pd.read_parquet(root / "data/processed/v1/manifest.parquet")
    gate = tmp_path / "gate"
    token_path = write_gate_token(gate, "internal_test")
    no_raw = tmp_path / "missing_raw"  # an unclaimed call must refuse before touching annotations
    with pytest.raises(PermissionError):
        make_boxes.sealed_full_document("internal_test", raw_root=no_raw, c01=c01, c04=c04, token_dir=gate,
                                        token=json.loads(token_path.read_text(encoding="utf-8")))
    assert make_boxes.main(["--raw-root", str(raw), "--data-root", str(root), "--splits", "internal_test",
                            "--report", "artifacts/p1/sealed_cli.json"]) == 1  # the CLI still refuses
    from p3_ops._tbcore_adapter import sealed_scope
    with sealed_scope("tbx11k", "internal_test", gate, "a" * 40) as token:
        doc = make_boxes.sealed_full_document("internal_test", raw_root=raw, c01=c01, c04=c04, token_dir=gate,
                                              token=token)
    with pytest.raises(PermissionError, match="live sealed-run scope"):  # claimed, but the scope has exited
        make_boxes.sealed_full_document("internal_test", raw_root=raw, c01=c01, c04=c04, token_dir=gate,
                                        token=token)
    report = boxes.check_c06(doc, split="internal_test", c01=c01)
    expected = c01[(c01.split == "internal_test") & c01.tb_label.astype(int).isin([0, 1])].image_id
    assert sorted(i["file_name"] for i in doc["images"]) == sorted(expected) and "tb6" in set(expected)
    assert report.n_annotations == 1 and doc["annotations"][0]["tb_subtype"] == "active"
    assert not (root / "data/boxes/v1/coco_internal_test_full.json").exists()  # nothing written
