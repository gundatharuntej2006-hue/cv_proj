"""P3-04: detector dataset adapter on FAKE P1 data (P1 mocks are not in the repo yet)."""
from __future__ import annotations

import hashlib
import json
import sys
import types
import warnings
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")
pytest.importorskip("pyarrow")
pytest.importorskip("PIL")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from p3_det.data import (  # noqa: E402
    AugmentConfig, DataPaths, DetDataConfig, SealedSplitError, TBDetectionDataset, augment, check_split,
    det_to_full512, full512_to_crop, full512_to_det, make_dataloader)
from p3_det.data.dataset import crop_and_resize  # noqa: E402
from p3_det.data.config import C04Snapshot, DetectorPreprocessing  # noqa: E402
from p3_det.data.fake_p1 import add_clahe_columns, make_fake_p1_tree  # noqa: E402


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    return add_clahe_columns(make_fake_p1_tree(tmp_path_factory.mktemp("p1"), n_per_split=15, seed=0))


@pytest.fixture(scope="module")
def no_decisions(tmp_path_factory):
    return tmp_path_factory.mktemp("decisions")   # D08/D09 not locked -> provisional


def ds(root, no_decisions, split="train", **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return TBDetectionDataset(DetDataConfig(split=split, **kw), DataPaths(root), no_decisions)


# --- index: splits, positives, negatives ---------------------------------------------------------

def test_train_index_positives_negatives(root, no_decisions):
    d = ds(root, no_decisions)
    info = d.describe()
    assert info["provisional"] and info["margin"] == 0.10 and info["clahe"] is False and info["augment"]
    assert info["positives"] > 0 and info["negatives"] > 0
    assert info["skipped_tb_without_boxes"] > 0               # uncertain TB is not a negative
    import csv
    with open(root / "data/splits/tbx11k_splits_v1.csv", newline="") as f:
        split_of = {r["image_id"]: r["split"] for r in csv.DictReader(f)}
    assert {split_of[s.image_id] for s in d.samples} == {"train"}
    assert all((len(s.boxes_full512) > 0) == (s.tb_label == 1) for s in d.samples)


def test_fake_data_covers_edge_cases(root, no_decisions):
    d = ds(root, no_decisions)
    assert any(s.crop_box == (0, 0, 512, 512) for s in d.samples)          # fallback_full crop
    clipped = [s for s in d.samples if len(s.boxes_full512)
               and (s.boxes_full512[:, 0] < s.crop_box[0]).any()]          # lesion straddles crop edge
    assert clipped


def test_development_split_no_augmentation(root, no_decisions):
    d = ds(root, no_decisions, split="development")
    assert d.describe()["augment"] is False
    img1, b1, _ = d.load(0)
    img2, b2, _ = d.load(0)
    assert np.array_equal(img1, img2) and np.array_equal(b1, b2)


def write_locked_d24(directory, *, view="lung", margin=0.05, clahe=True):
    path = directory / "p3_detector_preprocessing.json"
    path.write_text(json.dumps({
        "decision_id": "D24", "locked": True, "reviewed_by": "p4",
        "locked_at": "2026-12-03", "git_sha": "a" * 40, "evidence": ["study.json"],
        "value": {"view": view, "margin": margin, "clahe": clahe},
    }))
    return path


def test_provisional_warning_and_locked_decisions(root, tmp_path):
    for name, value in (("p2_crop_margin.json", {"margin": 0.00}), ("p2_clahe.json", {"clahe": False})):
        (tmp_path / name).write_text(json.dumps({"value": value, "locked": False}))
    with pytest.warns(UserWarning, match="PROVISIONAL"):
        TBDetectionDataset(DetDataConfig("train"), DataPaths(root), tmp_path)
    write_locked_d24(tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        d = TBDetectionDataset(DetDataConfig("train"), DataPaths(root), tmp_path)
    assert (d.margin, d.clahe, d.provisional) == (0.05, True, False)
    assert all("v1-clahe" in Path(s.img_path).as_posix() for s in d.samples)
    with pytest.raises(ValueError, match="D24"):
        TBDetectionDataset(DetDataConfig("train", margin=0.10), DataPaths(root), tmp_path)


def test_d24_full_view_loads_custom_release_and_verifies_bytes(tmp_path, monkeypatch):
    from p3_det.data.config import ReleaseIndex
    from p3_det.review_samples import render

    data = make_fake_p1_tree(tmp_path / "release", n_per_split=6, full_annotations=True)
    legacy = DataPaths(data)
    release_dir = data / "data/releases"
    release_dir.mkdir()
    files = {}
    for key, old in (("c01", legacy.splits), ("c04", legacy.manifest),
                     ("c06.development.full", legacy.full_boxes("development"))):
        new = release_dir / (key + old.suffix)
        old.rename(new)
        files[key] = {"path": new.relative_to(data).as_posix(), "sha256": hashlib.sha256(new.read_bytes()).hexdigest()}
    index = release_dir / "tbx11k.json"
    index.write_text(json.dumps({"format": "tbx11k_release_v1", "files": files}))
    legacy.lung_roi.unlink()
    monkeypatch.delenv("TB_P1_RELEASE_INDEX", raising=False)
    monkeypatch.delenv("TB_MOCK", raising=False)
    paths = DataPaths.default(root=data, require_release=True)
    write_locked_d24(tmp_path, view="full", margin=None, clahe=False)
    monkeypatch.setenv("TB_DECISIONS_DIR", str(tmp_path))
    dataset = TBDetectionDataset(DetDataConfig("development", eval_mode=True), paths, tmp_path)
    assert len(dataset) and all(s.crop_box == (0, 0, 512, 512) for s in dataset.samples)
    first = render(paths, tmp_path / "review", n=2)
    second = render(paths, tmp_path / "repeat", n=2)
    assert first.read_bytes() == second.read_bytes()
    review = json.loads(first.read_text(encoding="utf-8"))
    assert review["split"] == "development" and len(review["cases"]) == 2
    assert (first.parent / "review-01.png").is_file()
    paths.manifest.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="c04 SHA-256 mismatch"):
        TBDetectionDataset(DetDataConfig("development", eval_mode=True), paths, tmp_path)
    files["c01"]["path"] = "../splits.csv"
    index.write_text(json.dumps({"format": "tbx11k_release_v1", "files": files}))
    with pytest.raises(ValueError, match="under the P1 data root"):
        ReleaseIndex.load(index).entry(data, "c01")


def test_c06_inconsistency_is_caught(root, no_decisions, tmp_path):
    import shutil
    bad = tmp_path / "bad"
    shutil.copytree(root, bad)
    p = bad / "data/boxes/v1/coco_train_m0.10.json"
    doc = json.loads(p.read_text())
    doc["annotations"][0]["bbox"][0] += 5
    p.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="disagrees"):
        ds(bad, no_decisions)


def test_mock_release_pointer_resolves_draft_v3_without_enabling_real_loading(tmp_path, monkeypatch):
    from p3_det.data.config import MOCK_INDEX_FORMAT, ReleaseIndex

    release_dir = tmp_path / "mock/data/releases"
    release_dir.mkdir(parents=True)
    pointer = release_dir / "CURRENT"
    pointer.write_text("mock-r1\n")
    index = release_dir / "mock-r1.json"
    content = b"fixture C06"
    file = tmp_path / "mock/crop.json"
    file.write_bytes(content)
    index.write_text(json.dumps({"format": MOCK_INDEX_FORMAT, "release_id": "mock-r1", "mock": True,
                                 "status": "provisional", "entries": [
        {"contract": "C06", "split": "development", "margin": 0.1, "path": "crop.json",
         "sha256": hashlib.sha256(content).hexdigest()},
    ]}))
    monkeypatch.setenv("TB_MOCK", "1")
    paths = DataPaths.default(root=tmp_path)
    assert paths.coco("development", 0.10) == file
    assert paths.source_bytes("c06.development.m0.10", file) == content
    file.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        paths.source_bytes("c06.development.m0.10", file)
    with pytest.raises(ValueError, match="mock mode"):
        DataPaths.default(root=tmp_path, require_release=True)
    with pytest.raises(ValueError, match="expected release index format"):
        ReleaseIndex.load(index)
    pointer.write_text("../mock-r1")
    with pytest.raises(ValueError, match="invalid mock release ID"):
        DataPaths.default(root=tmp_path)


def test_c06_v2_validates_clipped_area_and_visible_fraction(root, no_decisions):
    dataset = ds(root, no_decisions)
    original = np.array([[10.0, 20.0, 30.0, 40.0]])
    crop = (20, 20, 40, 40)
    annotation = {"bbox": [0.0, 0.0, 10.0, 20.0], "area": 200.0, "visible_frac": 0.5}
    dataset._check_c06_bbox("fixture", [annotation], original, crop)
    for field, value in (("area", 400), ("visible_frac", 1)):
        with pytest.raises(ValueError, match=field):
            dataset._check_c06_bbox("fixture", [{**annotation, field: value}], original, crop)
    with pytest.raises(ValueError, match="bbox"):
        dataset._check_c06_bbox("fixture", [annotation], original, (50, 50, 60, 60))


def test_detector_candidates_share_original_development_annotations(tmp_path):
    data = add_clahe_columns(make_fake_p1_tree(tmp_path / "study", n_per_split=12, full_annotations=True))
    decisions = tmp_path / "decisions"
    decisions.mkdir()
    (decisions / "p2_clahe.json").write_text('{"locked": true, "value": {"clahe": true}}')
    (decisions / "p2_crop_margin.json").write_text('{"locked": true, "value": {"margin": 0.0}}')
    annotations = data / "data/boxes/v1/coco_development_full.json"
    doc = json.loads(annotations.read_text())
    doc["annotations"].append({**doc["annotations"][0], "id": len(doc["annotations"]) + 1,
                               "bbox": [0, 0, 12, 12], "orig_bbox_512": [0, 0, 12, 12], "area": 144})
    annotations.write_text(json.dumps(doc))

    full = ds(data, decisions, "development", candidate=DetectorPreprocessing(None, False))
    lung = ds(data, decisions, "development", candidate=DetectorPreprocessing(0.10, True))
    assert (full.margin, full.clahe, full.provisional) == (None, False, True)
    assert (lung.margin, lung.clahe, lung.provisional) == (0.10, True, True)
    assert [s.image_id for s in full.samples] == [s.image_id for s in lung.samples]
    assert full.describe()["fallback_full"] == 0
    assert lung.describe()["fallback_full"] == 1
    assert sum(s.crop_box == (0, 0, 512, 512) for s in lung.samples) == 1
    for f, c in zip(full.samples, lung.samples):
        assert f.crop_box == (0, 0, 512, 512)
        np.testing.assert_array_equal(f.boxes_full512, c.boxes_full512)
    assert (full.samples[0].boxes_full512[-1] == [0, 0, 12, 12]).all()
    assert not any(np.array_equal(box, [0, 0, 12, 12]) for box in lung.load(0)[1])
    assert len(full.load(0)[1]) > len(lung.load(0)[1])

    (data / "data/processed/v1/lung_roi.parquet").unlink()
    (data / "data/boxes/v1/coco_train_m0.10.json").unlink()
    assert len(ds(data, decisions, candidate=DetectorPreprocessing(None, False))) > 0


def test_c06_full_image_rejects_mismatched_original_box(tmp_path):
    from p3_det.data.boxes import original_boxes

    data = make_fake_p1_tree(tmp_path / "full", n_per_split=6, full_annotations=True)
    paths = DataPaths(data)
    source = paths.full_boxes("development")
    doc = json.loads(source.read_text())
    doc["annotations"][0]["bbox"][0] += 1
    source.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="disagrees with orig_bbox_512"):
        original_boxes(paths, "development", required=True)


def test_verified_v0_manifest_bytes_are_used_by_both_loaders(tmp_path):
    data = make_fake_p1_tree(tmp_path / "study", n_per_split=6, full_annotations=True)
    default_manifest = DataPaths(data).manifest
    v0 = data / "data/processed/v0/manifest.parquet"
    v0.parent.mkdir()
    default_manifest.rename(v0)
    digest = hashlib.sha256(v0.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="C04 SHA-256 mismatch"):
        C04Snapshot.verify(data, "v0", "0" * 64)
    snapshot = C04Snapshot.verify(data, "v0", digest)
    v0.write_bytes(b"changed after verification")

    paths = DataPaths(data, c04=snapshot)
    assert paths.manifest == v0
    for split in ("train", "development"):
        config = DetDataConfig(split, candidate=DetectorPreprocessing(None, False))
        assert len(TBDetectionDataset(config, paths)) > 0


def test_detector_candidates_refuse_sealed_splits_and_missing_original_boxes(root, no_decisions):
    candidate = DetectorPreprocessing(None, False)
    with pytest.raises(ValueError, match="train/development only"):
        ds(root, no_decisions, "internal_test", candidate=candidate)
    with pytest.raises(FileNotFoundError, match="original full-image annotations"):
        ds(root, no_decisions, candidate=candidate)


def test_ablation_cli_uses_the_verified_c01_snapshot(tmp_path, monkeypatch, capsys):
    from hashlib import sha256

    from p3_det.train import run as training

    split = tmp_path / "tbx11k_splits_v0.csv"
    original = b"image_id,split\r\nexample,development\r\n"
    split.write_bytes(original)
    args = ["--config", "dfine_512.yaml", "--ablation-view", "full", "--ablation-clahe", "off",
            "--ablation-dir", str(tmp_path / "out"), "--splits", str(split)]
    calls = []
    monkeypatch.delenv("TB_MOCK", raising=False)
    monkeypatch.setattr(training, "train", lambda *args, **kwargs: calls.append(kwargs))
    with pytest.raises(SystemExit) as exc:
        training.main(args)
    assert exc.value.code == 2 and "--c01-sha256" in capsys.readouterr().err
    with pytest.raises(SystemExit) as exc:
        training.main([*args, "--c01-sha256", "0" * 64])
    assert exc.value.code == 2 and "C01 SHA-256 mismatch" in capsys.readouterr().err
    assert not calls

    digest = sha256(original).hexdigest()
    assert training.main([*args, "--c01-sha256", digest.upper()]) == 0
    snapshot = calls[0]["c01"]
    assert snapshot.sha256 == digest
    split.write_bytes(b"image_id,split\r\nmutated,internal_test\r\n")
    with DataPaths(tmp_path, c01=snapshot).open_splits() as stream:
        assert stream.read() == original.decode()


# --- sealed splits -------------------------------------------------------------------------------

@pytest.mark.parametrize("split", ["internal_test", "challenge_test", "external_test", "excluded_duplicate"])
def test_sealed_split_refused_before_any_file_is_read(split, tmp_path):
    missing = DataPaths(tmp_path / "does_not_exist")           # opening anything would raise OSError
    with pytest.raises(SealedSplitError):
        TBDetectionDataset(DetDataConfig(split), missing, tmp_path)
    with pytest.raises(SealedSplitError):
        make_dataloader(DetDataConfig(split), batch_size=2, num_workers=0, paths=missing)


def _fake_tbcore(monkeypatch, guard):
    pkg = types.ModuleType("tbcore")
    pkg.guard = guard
    monkeypatch.setitem(sys.modules, "tbcore", pkg)
    monkeypatch.setitem(sys.modules, "tbcore.guard", guard)


def test_sealed_split_with_guard(monkeypatch, root, no_decisions):
    # guard without the expected API -> still refused (fails closed)
    _fake_tbcore(monkeypatch, types.ModuleType("tbcore.guard"))
    with pytest.raises(SealedSplitError):
        check_split("internal_test")
    # guard that refuses (no token)
    g = types.ModuleType("tbcore.guard")

    def no_token(**kw):
        raise PermissionError("no unlock token")
    g.require_unlocked = no_token
    _fake_tbcore(monkeypatch, g)
    with pytest.raises(PermissionError):
        ds(root, no_decisions, split="internal_test")
    # guard that allows (token present): loads
    g.require_unlocked = lambda **kw: None
    assert len(ds(root, no_decisions, split="internal_test")) > 0
    # excluded duplicates are never loadable, guard or not
    with pytest.raises(SealedSplitError):
        check_split("excluded_duplicate")


# --- geometry: round trip ------------------------------------------------------------------------

@pytest.mark.parametrize("S", [512, 640])
def test_box_round_trip_exact(S):
    r = np.random.default_rng(0)
    for _ in range(500):
        x0, y0 = r.integers(0, 80, 2)
        crop = (int(x0), int(y0), int(r.integers(400, 513)), int(r.integers(400, 513)))
        w, h = r.uniform(3, 100, 2)
        bx, by = r.uniform(crop[0], crop[2] - w), r.uniform(crop[1], crop[3] - h)
        box = np.array([[bx, by, bx + w, by + h]])
        det, keep = full512_to_det(box, crop, S)
        assert keep.all()
        back = det_to_full512(det, crop, S)
        assert np.abs(back - box).max() < 1e-6


@pytest.mark.parametrize("S", [512, 640])
def test_resize_round_trip_through_pixels_under_1px(S):
    """Draw a box into the image, crop+resize it like the dataset, find it, map it back: < 1 px."""
    r = np.random.default_rng(1)
    worst = 0.0
    for _ in range(200):
        crop = (int(r.integers(0, 60)), int(r.integers(0, 60)), int(r.integers(440, 513)), int(r.integers(440, 513)))
        x0, y0 = int(r.integers(crop[0] + 5, crop[2] - 60)), int(r.integers(crop[1] + 5, crop[3] - 60))
        x1, y1 = x0 + int(r.integers(10, 55)), y0 + int(r.integers(10, 55))
        img = np.zeros((512, 512), np.uint8)
        img[y0:y1, x0:x1] = 255
        det = crop_and_resize(img, crop, S)
        ys, xs = np.nonzero(det >= 128)
        found = np.array([[xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]], float)
        back = det_to_full512(found, crop, S)
        worst = max(worst, float(np.abs(back - [[x0, y0, x1, y1]]).max()))
    assert worst < 1.0, worst


def test_crop_clipping_and_drop_outside():
    crop = (100, 100, 300, 300)
    boxes = [[90, 120, 150, 160],     # straddles left edge -> clipped
             [10, 10, 50, 50],        # fully outside -> dropped
             [200, 200, 250, 260]]    # inside
    c, keep = full512_to_crop(boxes, crop)
    assert keep.tolist() == [True, False, True]
    assert c.tolist() == [[0, 20, 50, 60], [100, 100, 150, 160]]


# --- augmentation: property tests ----------------------------------------------------------------

def _assert_valid(boxes, S, min_size):
    assert (boxes >= 0).all() and (boxes[:, [0, 2]] <= S).all() and (boxes[:, [1, 3]] <= S).all()
    assert (boxes[:, 2] - boxes[:, 0] >= min_size).all() and (boxes[:, 3] - boxes[:, 1] >= min_size).all()


@pytest.mark.parametrize("S", [512, 640])
def test_augment_property_random_boxes(S):
    r = np.random.default_rng(2)
    cfg = AugmentConfig(hflip_p=0.5)                      # exercise the flip path too
    img = np.full((S, S), 100, np.uint8)
    for _ in range(400):
        k = int(r.integers(0, 5))
        w, h = r.uniform(2, 150, (2, k))
        x0, y0 = r.uniform(0, S - w), r.uniform(0, S - h)  # includes boxes touching the border
        boxes = np.stack([x0, y0, x0 + w, y0 + h], 1) if k else np.zeros((0, 4))
        out_img, out, params = augment(img, boxes, r, cfg)
        assert out_img.shape == (S, S) and out_img.dtype == np.uint8
        assert len(out) == k                               # never loses a box
        _assert_valid(out, S, cfg.min_size)


@pytest.mark.parametrize("S", [512, 640])
def test_dataset_samples_always_valid(root, no_decisions, S):
    d = ds(root, no_decisions, input_size=S)
    n_checked = 0
    for epoch in range(8):
        d.set_epoch(epoch)
        for i in range(len(d)):
            img, boxes, info = d.load(i)
            _, plain, _ = d.load(i, augment_=False)
            assert img.shape == (S, S)
            assert len(boxes) == len(plain)                 # augmentation keeps every box
            assert (len(boxes) > 0) == (d.samples[i].tb_label == 1)
            _assert_valid(boxes, S, d.cfg.min_box_size)
            n_checked += 1
    assert n_checked == 8 * len(d)


def test_hflip_off_by_default():
    assert AugmentConfig().hflip_p == 0.0


def test_augmentation_reproducible_per_epoch(root, no_decisions):
    d = ds(root, no_decisions)
    a = d.load(3)
    assert np.array_equal(a[0], d.load(3)[0]) and np.array_equal(a[1], d.load(3)[1])
    d.set_epoch(1)
    assert not np.array_equal(a[0], d.load(3)[0])


# --- torch interface -----------------------------------------------------------------------------

@pytest.mark.parametrize("S", [512, 640])
def test_getitem_and_dataloader(root, no_decisions, S):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dl = make_dataloader(DetDataConfig("train", input_size=S), batch_size=4, num_workers=0,
                             paths=DataPaths(root), decisions_dir=no_decisions)
    images, targets = next(iter(dl))
    assert images.shape == (4, 3, S, S) and images.dtype == torch.float32
    assert 0.0 <= images.min() and images.max() <= 1.0
    for t in targets:
        assert t["boxes"].dtype == torch.float32 and t["boxes"].shape[1] == 4
        assert (t["labels"] == 0).all() and len(t["labels"]) == len(t["boxes"])
        assert t["input_size"] == S and t["crop_box"].shape == (4,)
