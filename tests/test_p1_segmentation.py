"""P1-08a tests: lung segmentation code, offline only.

Every test uses a stub segmenter and synthetic images in a temporary project. No
pretrained weights are constructed or downloaded, no real image is read, and nothing is
written under the repository's ``data/`` or ``artifacts/``.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from p1_data import make_masks, segmentation as seg
from p1_data.store import (conform, encode_png, manifest_content_sha256, pixel_digest, pixel_sha256,
                           png_chunk_types)

REPO = Path(__file__).resolve().parents[1]
TARGETS = ["Left Clavicle", "Right Clavicle", "Left Scapula", "Right Scapula", "Left Lung", "Right Lung",
           "Left Hilus Pulmonis", "Right Hilus Pulmonis", "Heart", "Aorta", "Facies Diaphragmatica",
           "Mediastinum", "Weasand", "Spine"]
FAKE_WEIGHTS = "a" * 64


class StubSegmenter:
    """Deterministic stand-in for PSPNet: dark pixels (input < 0) are lung.

    Left half of the image -> "Left Lung" channel, right half -> "Right Lung"; every other
    channel is background. Same call signature and output shape as the real model.
    """

    targets = TARGETS

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        assert x.shape == (1, 1, 512, 512) and x.dtype == torch.float32
        dark = x[0, 0] < 0
        cols = torch.arange(512).unsqueeze(0).expand(512, 512)
        logits = torch.full((1, len(TARGETS), 512, 512), -10.0)
        logits[0, TARGETS.index("Left Lung")] = torch.where(dark & (cols < 256), 10.0, -10.0)
        logits[0, TARGETS.index("Right Lung")] = torch.where(dark & (cols >= 256), 10.0, -10.0)
        return logits


class ConstantSegmenter:
    """Every lung logit equals ``value`` (to test the strict ``> 0.5`` rule)."""

    targets = TARGETS

    def __init__(self, value: float):
        self.value = value

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        logits = torch.full((1, len(TARGETS), 512, 512), -10.0)
        logits[0, TARGETS.index("Left Lung")] = self.value
        return logits


class NoisySegmenter(StubSegmenter):
    """Non-deterministic on purpose: a different random mask on every call."""

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        logits = torch.full((1, len(TARGETS), 512, 512), -10.0)
        logits[0, TARGETS.index("Left Lung")] = torch.randn(512, 512) * 10
        return logits


@pytest.fixture(autouse=True)
def _restore_torch_state(monkeypatch):
    # environment() shells out to git for provenance; these offline tests never call git.
    monkeypatch.setattr(make_masks, "environment", lambda: {"stubbed_in_tests": True})
    det, threads = torch.are_deterministic_algorithms_enabled(), torch.get_num_threads()
    yield
    torch.use_deterministic_algorithms(det)
    torch.set_num_threads(threads)


def _image(kind: str) -> np.ndarray:
    img = np.full((512, 512), 200, dtype=np.uint8)
    if kind in ("two", "edge"):
        img[100:400, 60:220] = 40
        img[100:400, 300:460] = 40
    if kind == "one":
        img[120:380, 80:220] = 40
    if kind == "edge":
        img[0:200, 0:120] = 40  # left lung reaching the top and left borders
    return img


def _box(shape: tuple[int, int], y0: int, x0: int, h: int, w: int) -> np.ndarray:
    mask = np.zeros(shape, dtype=bool)
    mask[y0:y0 + h, x0:x0 + w] = True
    return mask


# ---------------------------------------------------------------- settings and pins

def test_approved_settings_and_requirement_pins():
    assert seg.SEG_MODEL == "torchxrayvision.baseline_models.chestx_det.PSPNet"
    assert seg.XRV_VERSION == "1.5.7"
    assert seg.SEG_THRESHOLD == 0.5
    assert seg.MIN_COMPONENT_PX == 2622 and seg.CONNECTIVITY == 8
    assert "DRAFT" in seg.MASK_SCHEMA_STATUS and "not the C05 contract" in seg.MASK_SCHEMA_STATUS
    lines = (REPO / "requirements" / "p1.txt").read_text(encoding="utf-8").splitlines()
    assert "torchxrayvision==1.5.7" in lines and "scipy==1.17.1" in lines


def test_draft_fields_are_the_approved_list():
    assert make_masks.MASK_COLUMNS == [
        "image_id", "split", "mask_path", "mask_sha256", "mask_pixel_sha256", "lung_area_frac", "n_components",
        "left_present", "right_present", "lung_x0", "lung_y0", "lung_x1", "lung_y1", "edges_touched",
        "seg_model", "seg_weights_sha256", "seg_threshold", "seg_version"]


# ---------------------------------------------------------------- input and model call

def test_prepare_input_matches_torchxrayvision_normalize():
    import torchxrayvision as xrv  # importing the library does not fetch weights

    img = np.arange(512 * 512, dtype=np.uint32).reshape(512, 512).astype(np.uint8)
    x = seg.prepare_input(img)
    assert tuple(x.shape) == (1, 1, 512, 512) and x.dtype == torch.float32
    np.testing.assert_allclose(x[0, 0].numpy(), xrv.utils.normalize(img, 255), rtol=0, atol=1e-3)
    assert float(x.min()) == -1024.0 and float(x.max()) == 1024.0


@pytest.mark.parametrize("bad", [np.zeros((512, 512), np.float32), np.zeros((256, 256), np.uint8),
                                 np.zeros((512, 512, 3), np.uint8)])
def test_prepare_input_rejects_wrong_arrays(bad):
    with pytest.raises(ValueError):
        seg.prepare_input(bad)


def test_lung_masks_and_stored_mask_format():
    left, right = seg.lung_masks(StubSegmenter(), _image("two"))
    assert left.dtype == np.bool_ and right.dtype == np.bool_ and left.shape == (512, 512)
    assert left[:, 256:].sum() == 0 and right[:, :256].sum() == 0
    mask = seg.combine(left, right)
    assert mask.dtype == np.uint8 and set(np.unique(mask).tolist()) == {0, 255}
    assert png_chunk_types(encode_png(mask)) == [b"IHDR", b"IDAT", b"IEND"]


def test_threshold_is_strictly_greater_than_half():
    at_half, _ = seg.lung_masks(ConstantSegmenter(0.0), _image("two"))  # sigmoid(0) == 0.5
    above, _ = seg.lung_masks(ConstantSegmenter(0.01), _image("two"))
    assert not at_half.any() and above.all()


def test_segmenter_without_lung_targets_or_with_wrong_shape_is_rejected():
    class NoTargets(StubSegmenter):
        targets = ["Heart"]

    class WrongShape(StubSegmenter):
        def __call__(self, x):
            return torch.zeros(1, len(TARGETS), 256, 256)

    with pytest.raises(ValueError, match="targets"):
        seg.lung_masks(NoTargets(), _image("two"))
    with pytest.raises(ValueError, match="shape"):
        seg.lung_masks(WrongShape(), _image("two"))


def test_segmentation_is_repeatable():
    with seg.configure_determinism(1):
        first = seg.combine(*seg.lung_masks(StubSegmenter(), _image("two")))
        second = seg.combine(*seg.lung_masks(StubSegmenter(), _image("two")))
    assert np.array_equal(first, second)


def test_configure_determinism_restores_the_previous_torch_settings():
    threads = max(2, torch.get_num_threads())
    torch.use_deterministic_algorithms(False)
    torch.set_num_threads(threads)
    with seg.configure_determinism(1):
        assert torch.are_deterministic_algorithms_enabled() and torch.get_num_threads() == 1
    assert not torch.are_deterministic_algorithms_enabled() and torch.get_num_threads() == threads
    torch.use_deterministic_algorithms(True, warn_only=True)
    with pytest.raises(RuntimeError, match="boom"):
        with seg.configure_determinism(1):
            assert not torch.is_deterministic_algorithms_warn_only_enabled()
            raise RuntimeError("boom")
    assert torch.are_deterministic_algorithms_enabled() and torch.is_deterministic_algorithms_warn_only_enabled()
    assert torch.get_num_threads() == threads


# ---------------------------------------------------------------- measurements

def test_measurements_two_blobs():
    left, right = _box((512, 512), 100, 60, 300, 160), _box((512, 512), 100, 300, 300, 160)
    m = seg.mask_measurements(left, right)
    assert m["n_components"] == 2 and m["left_present"] and m["right_present"]
    assert m["lung_area_frac"] == pytest.approx(2 * 300 * 160 / 262144, rel=1e-6)
    assert (m["lung_x0"], m["lung_y0"], m["lung_x1"], m["lung_y1"]) == (60, 100, 460, 400)  # half-open
    assert m["edges_touched"] == 0


def test_measurements_one_blob_and_missing_lung():
    m = seg.mask_measurements(_box((512, 512), 120, 80, 260, 140), np.zeros((512, 512), bool))
    assert m["n_components"] == 1 and m["left_present"] and not m["right_present"]


def test_measurements_empty_mask():
    empty = np.zeros((512, 512), bool)
    m = seg.mask_measurements(empty, empty)
    assert m["n_components"] == 0 and m["lung_area_frac"] == 0.0
    assert not m["left_present"] and not m["right_present"]
    assert (m["lung_x0"], m["lung_y0"], m["lung_x1"], m["lung_y1"], m["edges_touched"]) == (0, 0, 0, 0, 0)


def test_measurements_edges_touched():
    left = _box((512, 512), 0, 0, 200, 120)  # top and left borders
    right = _box((512, 512), 300, 400, 212, 112)  # bottom and right borders
    m = seg.mask_measurements(left, right)
    assert m["edges_touched"] == 4 and (m["lung_x1"], m["lung_y1"]) == (512, 512)


def test_component_cutoff_is_2622_pixels():
    exactly = _box((512, 512), 10, 10, 6, 437)  # 6 * 437 = 2,622 px
    below = exactly.copy()
    below[10, 10] = False  # 2,621 px
    assert seg.count_components(exactly) == 1
    assert seg.count_components(below) == 0
    assert seg.mask_measurements(below, np.zeros_like(below))["left_present"] is False


def test_components_are_8_connected():
    mask = _box((512, 512), 100, 100, 51, 51) | _box((512, 512), 151, 151, 51, 51)  # touch at one corner only
    assert seg.component_sizes(mask).tolist() == [5202]  # one component under 8-connectivity
    assert seg.count_components(mask) == 1  # 2,601 px each would both fall below the cutoff if split


def test_measurements_recompute_from_stored_mask():
    left, right = _box((512, 512), 100, 60, 300, 160), _box((512, 512), 0, 300, 300, 212)
    full = seg.mask_measurements(left, right)
    again = seg.measurements_from_stored(seg.combine(left, right))
    assert again == {k: v for k, v in full.items() if k not in ("left_present", "right_present")}


# ---------------------------------------------------------------- weights are never downloaded

def test_load_pspnet_refuses_without_local_weights_and_never_downloads(tmp_path, monkeypatch):
    import torchxrayvision as xrv

    def _no_network(*args, **kwargs):
        raise AssertionError("download attempted")

    monkeypatch.setattr(xrv.utils, "download", _no_network)
    cache = tmp_path / "cache"
    with pytest.raises(seg.WeightsNotAvailable):
        seg.load_pspnet(cache)
    assert not cache.exists()


# ---------------------------------------------------------------- CLI on a synthetic C04 store

@pytest.fixture()
def project(tmp_path: Path):
    root = tmp_path / "proj"
    kinds = {"t0": ("train", "two"), "t1": ("train", "one"), "d0": ("development", "two"),
             "c0": ("calibration", "edge"), "i0": ("internal_test", "blank"), "u0": ("train", None)}
    rows, pixels = [], {}
    for image_id, (split, kind) in kinds.items():
        if kind is None:  # an unreadable C04 row must be skipped, not segmented
            rows.append({"image_id": image_id, "dataset": "tbx11k", "split": split,
                         "src_rel_path": f"imgs/{image_id}.png", "src_sha256": "0" * 64, "src_format": "unknown",
                         "orig_h": 0, "orig_w": 0, "decode_status": "unreadable", "error_msg": "CORRUPT",
                         "phi_tags_removed": 0, "path_img512": "", "sha256_img512": "", "store_version": "v0"})
            continue
        img = _image(kind)
        data = encode_png(img)
        rel = f"data/processed/v0/tbx11k/img512/{image_id}.png"
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(data)
        pixels[image_id] = pixel_sha256(img)
        rows.append({"image_id": image_id, "dataset": "tbx11k", "split": split,
                     "src_rel_path": f"imgs/{image_id}.png", "src_sha256": "0" * 64, "src_format": "png",
                     "orig_h": 512, "orig_w": 512, "decode_status": "ok", "error_msg": "", "phi_tags_removed": 0,
                     "path_img512": rel, "sha256_img512": hashlib.sha256(data).hexdigest(), "store_version": "v0"})
    c04 = conform(pd.DataFrame(rows))
    c04.to_parquet(root / "data/processed/v0/manifest.parquet", index=False)
    (root / "data/splits").mkdir(parents=True)
    c04[["image_id", "split"]].to_csv(root / "data/splits/tbx11k_splits_v0.csv", index=False)
    (root / "artifacts/p1").mkdir(parents=True)
    (root / "artifacts/p1/c04_v0_validation.json").write_text(
        json.dumps({"manifest_content_sha256": manifest_content_sha256(c04)}), encoding="utf-8")
    return root, pixel_digest(pixels)


def _args(root: Path, digest: str, *extra: str) -> list[str]:
    return ["--project-root", str(root), "--c04-pixel-digest", digest, *extra]


def _c04_files(root: Path) -> dict[str, str]:
    base = root / "data/processed/v0"
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [base / "manifest.parquet", *sorted((base / "tbx11k/img512").glob("*.png"))]}


def _no_staging(root: Path) -> bool:
    return not list((root / "data/processed").glob(".staging-*")) and not list(
        (root / "data/processed").rglob(".replaced-*"))


def test_cli_end_to_end_publishes_validated_masks(project):
    root, digest = project
    before = _c04_files(root)
    assert make_masks.main(_args(root, digest), segmenter=StubSegmenter(), weights_sha256=FAKE_WEIGHTS) == 0

    report = json.loads((root / "artifacts/p1/c05_masks_v0_validation.json").read_text(encoding="utf-8"))
    assert report["all_pass"] and report["publish"] == "created" and report["n_rows"] == 5
    assert report["determinism"]["sample_size"] == 5 and report["determinism"]["bit_identical"] == 5
    assert report["settings"]["seg_threshold"] == 0.5 and report["settings"]["min_component_px"] == 2622
    assert report["settings"]["connectivity"] == 8 and report["settings"]["torchxrayvision_pinned"] == "1.5.7"

    manifest = pd.read_parquet(root / "data/processed/v0/lung_masks.parquet")
    assert list(manifest.columns) == make_masks.MASK_COLUMNS and "u0" not in set(manifest.image_id)
    masks = sorted(p.name for p in (root / "data/processed/v0/tbx11k/masks").iterdir())
    assert masks == ["c0.png", "d0.png", "i0.png", "t0.png", "t1.png"]
    by_id = manifest.set_index("image_id")
    assert by_id.loc["t0", "n_components"] == 2 and by_id.loc["t1", "n_components"] == 1
    assert not by_id.loc["t1", "right_present"] and by_id.loc["i0", "lung_area_frac"] == 0
    assert by_id.loc["c0", "edges_touched"] >= 2
    assert _c04_files(root) == before and _no_staging(root)


def test_rerun_is_unchanged_different_content_needs_force(project):
    root, digest = project
    stub = StubSegmenter()
    assert make_masks.main(_args(root, digest), segmenter=stub, weights_sha256=FAKE_WEIGHTS) == 0
    manifest_path = root / "data/processed/v0/lung_masks.parquet"
    first = manifest_path.read_bytes()

    assert make_masks.main(_args(root, digest), segmenter=stub, weights_sha256=FAKE_WEIGHTS) == 0
    report = json.loads((root / "artifacts/p1/c05_masks_v0_validation.json").read_text(encoding="utf-8"))
    assert report["publish"] == "unchanged" and manifest_path.read_bytes() == first

    other = "b" * 64  # different weights hash -> different manifest content
    assert make_masks.main(_args(root, digest), segmenter=stub, weights_sha256=other) == 2
    assert manifest_path.read_bytes() == first

    assert make_masks.main(_args(root, digest, "--force"), segmenter=stub, weights_sha256=other) == 0
    assert set(pd.read_parquet(manifest_path).seg_weights_sha256) == {other}
    assert _no_staging(root)


def test_failed_validation_publishes_nothing(project):
    root, digest = project
    before = _c04_files(root)
    assert make_masks.main(_args(root, digest), segmenter=NoisySegmenter(), weights_sha256=FAKE_WEIGHTS) == 1
    assert not (root / "data/processed/v0/tbx11k/masks").exists()
    assert not (root / "data/processed/v0/lung_masks.parquet").exists()
    assert not (root / "artifacts/p1/c05_masks_v0_validation.json").exists()
    failed = json.loads((root / "artifacts/p1/c05_masks_v0_validation.FAILED.json").read_text(encoding="utf-8"))
    assert not failed["all_pass"] and failed["determinism"]["bit_identical"] < failed["determinism"]["sample_size"]
    assert _c04_files(root) == before and _no_staging(root)


def test_c04_hash_mismatch_refuses_before_segmenting(project):
    root, _ = project
    calls = []

    class Counting(StubSegmenter):
        def __call__(self, x):
            calls.append(1)
            return super().__call__(x)

    assert make_masks.main(_args(root, "f" * 64), segmenter=Counting(), weights_sha256=FAKE_WEIGHTS) == 3
    assert not calls and not (root / "data/processed/v0/tbx11k/masks").exists()
    assert not (root / "artifacts/p1/c05_masks_v0_validation.json").exists()


def test_real_model_path_without_weights_writes_nothing(project, tmp_path, monkeypatch):
    import torchxrayvision as xrv

    monkeypatch.setattr(xrv.utils, "download", lambda *a, **k: (_ for _ in ()).throw(AssertionError("download")))
    root, digest = project
    with pytest.raises(seg.WeightsNotAvailable):
        make_masks.main(_args(root, digest, "--cache-dir", str(tmp_path / "empty-cache")))
    assert not (root / "data/processed/v0/tbx11k/masks").exists() and _no_staging(root)


def test_validator_detects_missing_mask_and_orphan(project, tmp_path):
    root, _ = project
    c04 = conform(pd.read_parquet(root / "data/processed/v0/manifest.parquet"))
    c01 = pd.read_csv(root / "data/splits/tbx11k_splits_v0.csv", dtype=str)
    out = tmp_path / "out"
    manifest = make_masks.build_masks(c04, model=StubSegmenter(), weights_sha256=FAKE_WEIGHTS,
                                      c04_root=root, out_root=out)
    clean = make_masks.validate_masks(manifest, c04, c01, out_root=out, c04_root=root)
    assert clean["all_pass"]

    masks_dir = out / "data/processed/v0/tbx11k/masks"
    (masks_dir / "t1.png").unlink()
    (masks_dir / "stray.png").write_bytes(b"x")
    broken = make_masks.validate_masks(manifest, c04, c01, out_root=out, c04_root=root)
    failed = {c["check"] for c in broken["checks"] if not c["pass"]}
    assert "mask files exist, hash matches, uint8[512,512] mode L" in failed
    assert "no orphan files in the mask directory" in failed


def test_validator_detects_tampered_measurement(project, tmp_path):
    root, _ = project
    c04 = conform(pd.read_parquet(root / "data/processed/v0/manifest.parquet"))
    c01 = pd.read_csv(root / "data/splits/tbx11k_splits_v0.csv", dtype=str)
    out = tmp_path / "out"
    manifest = make_masks.build_masks(c04, model=StubSegmenter(), weights_sha256=FAKE_WEIGHTS,
                                      c04_root=root, out_root=out)
    manifest.loc[manifest.image_id == "t0", "n_components"] = 3
    report = make_masks.validate_masks(manifest, c04, c01, out_root=out, c04_root=root)
    assert not report["all_pass"]


def test_determinism_sample_is_fixed_and_stratified(project):
    root, _ = project
    c04 = conform(pd.read_parquet(root / "data/processed/v0/manifest.parquet"))
    sample = make_masks.determinism_sample(c04, per_split=1)
    assert sample == make_masks.determinism_sample(c04, per_split=1)
    assert sorted(c04.set_index("image_id").loc[sample, "split"]) == [
        "calibration", "development", "internal_test", "train"]


# ---------------------------------------------------------------- --limit N (benchmark run)

LIMITED_REPORT = "artifacts/p1/c05_masks_v0_validation.LIMITED.json"


def test_limit_segments_first_n_ok_images_and_publishes_nothing(project):
    root, digest = project
    before = _c04_files(root)
    seen = []

    class Counting(StubSegmenter):
        def __call__(self, x):
            seen.append(1)
            return super().__call__(x)

    assert make_masks.main(_args(root, digest, "--limit", "2"), segmenter=Counting(),
                           weights_sha256=FAKE_WEIGHTS) == 0
    report = json.loads((root / LIMITED_REPORT).read_text(encoding="utf-8"))
    assert report["all_pass"] and report["n_rows"] == 2
    assert report["rows_by_split"] == {"train": 2}  # t0, t1: the first two ok rows in manifest order
    assert report["publish"] == "not published: limited run (--limit 2)"
    limited = report["limited_run"]
    assert limited["limit"] == 2 and limited["processed"] == 2 and limited["eligible_ok_images"] == 5
    assert limited["segmentation_seconds"] >= 0 and limited["seconds_per_image"] >= 0
    assert report["determinism"]["sample_size"] == 2
    assert len(seen) == 4  # 2 segmented + 2 re-segmented for determinism; nothing else
    assert not (root / "data/processed/v0/tbx11k/masks").exists()
    assert not (root / "data/processed/v0/lung_masks.parquet").exists()
    assert not (root / "artifacts/p1/c05_masks_v0_validation.json").exists()
    assert _c04_files(root) == before and _no_staging(root)


def test_limit_above_eligible_count_processes_all_and_leaves_published_masks_untouched(project):
    root, digest = project
    stub = StubSegmenter()
    assert make_masks.main(_args(root, digest), segmenter=stub, weights_sha256=FAKE_WEIGHTS) == 0
    published = {p: (root / p).read_bytes() for p in ("data/processed/v0/lung_masks.parquet",
                                                      "artifacts/p1/c05_masks_v0_validation.json")}

    assert make_masks.main(_args(root, digest, "--limit", "100"), segmenter=stub, weights_sha256="b" * 64) == 0
    limited = json.loads((root / LIMITED_REPORT).read_text(encoding="utf-8"))["limited_run"]
    assert limited["processed"] == 5 and limited["eligible_ok_images"] == 5  # the unreadable row is skipped
    assert {p: (root / p).read_bytes() for p in published} == published
    assert _no_staging(root)


def test_failed_limited_run_writes_only_the_limited_failed_report(project):
    root, digest = project
    assert make_masks.main(_args(root, digest, "--limit", "3"), segmenter=NoisySegmenter(),
                           weights_sha256=FAKE_WEIGHTS) == 1
    failed = json.loads((root / "artifacts/p1/c05_masks_v0_validation.LIMITED.FAILED.json").read_text(encoding="utf-8"))
    assert not failed["all_pass"] and failed["limited_run"]["processed"] == 3
    assert not (root / LIMITED_REPORT).exists()
    assert not (root / "artifacts/p1/c05_masks_v0_validation.FAILED.json").exists()
    assert not (root / "data/processed/v0/tbx11k/masks").exists() and _no_staging(root)


@pytest.mark.parametrize("extra", [("--limit", "0"), ("--limit", "-1"), ("--limit", "abc"), ("--limit", "1.5"),
                                   ("--limit", "2", "--force")])
def test_limit_rejects_bad_values_and_force(project, extra):
    root, digest = project
    with pytest.raises(SystemExit) as exc:
        make_masks.main(_args(root, digest, *extra), segmenter=StubSegmenter(), weights_sha256=FAKE_WEIGHTS)
    assert exc.value.code == 2
    assert not (root / "data/processed/v0/tbx11k/masks").exists() and _no_staging(root)
    assert sorted(p.name for p in (root / "artifacts/p1").iterdir()) == ["c04_v0_validation.json"]


# ---------------------------------------------------------------- --resume (interrupted runs)

RESUME_STAGING = "data/processed/.staging-masks-v0-resume"


class InterruptingSegmenter(StubSegmenter):
    """The stub, interrupted (as by Ctrl+C) after ``after`` successful calls."""

    def __init__(self, after: int):
        self.left = after

    def __call__(self, x):
        if self.left == 0:
            raise KeyboardInterrupt
        self.left -= 1
        return super().__call__(x)


class CountingSegmenter(StubSegmenter):
    def __init__(self):
        self.calls = 0

    def __call__(self, x):
        self.calls += 1
        return super().__call__(x)


def _interrupt(root: Path, digest: str, after: int, *extra: str, weights: str = FAKE_WEIGHTS) -> None:
    with pytest.raises(KeyboardInterrupt):
        make_masks.main(_args(root, digest, "--resume", *extra), segmenter=InterruptingSegmenter(after),
                        weights_sha256=weights)


def _staged(root: Path, image_id: str) -> tuple[Path, Path]:
    base = root / RESUME_STAGING
    return base / f".resume/rows/{image_id}.json", base / f"data/processed/v0/tbx11k/masks/{image_id}.png"


def _fresh_manifest_sha256(root: Path, out: Path) -> str:
    c04 = conform(pd.read_parquet(root / "data/processed/v0/manifest.parquet"))
    return make_masks.mask_manifest_content_sha256(make_masks.build_masks(
        c04, model=StubSegmenter(), weights_sha256=FAKE_WEIGHTS, c04_root=root, out_root=out))


def test_interrupted_run_without_resume_keeps_nothing(project):
    root, digest = project
    with pytest.raises(KeyboardInterrupt):
        make_masks.main(_args(root, digest), segmenter=InterruptingSegmenter(2), weights_sha256=FAKE_WEIGHTS)
    assert _no_staging(root) and not (root / "data/processed/v0/tbx11k/masks").exists()
    assert not (root / "artifacts/p1/c05_masks_v0_validation.json").exists()


def test_resume_continues_after_interruption_and_matches_a_fresh_run(project, tmp_path):
    root, digest = project
    before = _c04_files(root)
    _interrupt(root, digest, 3)
    assert sorted(p.stem for p in (root / RESUME_STAGING / ".resume/rows").glob("*.json")) == ["d0", "t0", "t1"]
    assert not (root / "data/processed/v0/tbx11k/masks").exists()  # nothing was promoted

    counting = CountingSegmenter()
    assert make_masks.main(_args(root, digest, "--resume"), segmenter=counting, weights_sha256=FAKE_WEIGHTS) == 0
    report = json.loads((root / "artifacts/p1/c05_masks_v0_validation.json").read_text(encoding="utf-8"))
    assert report["resume"] == {"staging_matched_this_run": True, "staging_state": "matched",
                                "reused": 3, "segmented": 2}
    assert counting.calls == 2 + 5  # two remaining images, then the full determinism sample
    assert report["all_pass"] and report["publish"] == "created" and report["n_rows"] == 5
    published = pd.read_parquet(root / "data/processed/v0/lung_masks.parquet")
    assert make_masks.mask_manifest_content_sha256(published) == _fresh_manifest_sha256(root, tmp_path / "fresh")
    assert _c04_files(root) == before and _no_staging(root)


@pytest.mark.parametrize("change", ["weights", "unreadable_fingerprint", "limit", "threads", "packages", "code"])
def test_resume_discards_staging_from_a_different_run(project, change, capsys, monkeypatch):
    root, digest = project
    _interrupt(root, digest, 3)
    weights, extra = FAKE_WEIGHTS, ()
    if change == "weights":
        weights = "b" * 64
    elif change == "unreadable_fingerprint":
        (root / RESUME_STAGING / ".resume/run.json").write_text("{not json", encoding="utf-8")
    elif change == "threads":
        extra = ("--threads", "2")
    elif change == "packages":  # e.g. torch upgraded between the interrupted run and the resume
        versions = make_masks._package_versions()
        monkeypatch.setattr(make_masks, "_package_versions", lambda: {**versions, "torch": "99.0"})
    elif change == "code":  # segmentation code edited between the two runs
        monkeypatch.setattr(make_masks, "_code_sha256", lambda: "c" * 64)
    else:
        extra = ("--limit", "2")
    counting = CountingSegmenter()
    assert make_masks.main(_args(root, digest, "--resume", *extra), segmenter=counting,
                           weights_sha256=weights) == 0
    assert "discarding them and starting over" in capsys.readouterr().err
    limited = change == "limit"
    name = "c05_masks_v0_validation.LIMITED.json" if limited else "c05_masks_v0_validation.json"
    report = json.loads((root / "artifacts/p1" / name).read_text(encoding="utf-8"))
    processed = 2 if limited else 5
    assert report["resume"] == {"staging_matched_this_run": False, "staging_state": "discarded",
                                "reused": 0, "segmented": processed}
    assert counting.calls == 2 * processed and report["all_pass"]
    if limited:  # a limited run still never publishes
        assert not (root / "data/processed/v0/tbx11k/masks").exists()
    else:
        assert set(pd.read_parquet(root / "data/processed/v0/lung_masks.parquet").seg_weights_sha256) == {weights}
    assert _no_staging(root)


def test_resume_segments_again_any_staged_image_that_does_not_revalidate(project, tmp_path):
    root, digest = project
    _interrupt(root, digest, 5)  # all five staged; interrupted during the determinism check
    record_t1, _ = _staged(root, "t1")
    _, mask_t0 = _staged(root, "t0")
    mask_t0.write_bytes(encode_png(np.zeros((512, 512), dtype=np.uint8)))  # mask no longer matches its record
    record_t1.write_text("{truncated", encoding="utf-8")  # unreadable record
    for image_id, field, value in (("d0", "n_components", 0),  # measurement disagrees with the mask
                                   ("i0", "left_present", True)):  # flag impossible for an empty mask
        record_path, _ = _staged(root, image_id)
        record = json.loads(record_path.read_text(encoding="utf-8"))
        record[field] = value
        record_path.write_text(json.dumps(record), encoding="utf-8")

    assert make_masks.main(_args(root, digest, "--resume"), segmenter=StubSegmenter(),
                           weights_sha256=FAKE_WEIGHTS) == 0
    report = json.loads((root / "artifacts/p1/c05_masks_v0_validation.json").read_text(encoding="utf-8"))
    assert report["resume"] == {"staging_matched_this_run": True, "staging_state": "matched",
                                "reused": 1, "segmented": 4}  # only c0 reused
    published = pd.read_parquet(root / "data/processed/v0/lung_masks.parquet")
    assert make_masks.mask_manifest_content_sha256(published) == _fresh_manifest_sha256(root, tmp_path / "fresh")
    assert _no_staging(root)


def test_resumed_limited_run_still_publishes_nothing(project):
    root, digest = project
    _interrupt(root, digest, 2, "--limit", "3")
    assert make_masks.main(_args(root, digest, "--resume", "--limit", "3"), segmenter=StubSegmenter(),
                           weights_sha256=FAKE_WEIGHTS) == 0
    report = json.loads((root / LIMITED_REPORT).read_text(encoding="utf-8"))
    assert report["resume"] == {"staging_matched_this_run": True, "staging_state": "matched",
                                "reused": 2, "segmented": 1}
    assert report["publish"] == "not published: limited run (--limit 3)" and report["limited_run"]["processed"] == 3
    assert not (root / "data/processed/v0/tbx11k/masks").exists()
    assert not (root / "data/processed/v0/lung_masks.parquet").exists() and _no_staging(root)


def test_resumed_run_that_fails_validation_publishes_nothing_and_clears_staging(project):
    root, digest = project
    _interrupt(root, digest, 2)
    assert make_masks.main(_args(root, digest, "--resume"), segmenter=NoisySegmenter(),
                           weights_sha256=FAKE_WEIGHTS) == 1
    assert not (root / "data/processed/v0/tbx11k/masks").exists()
    assert not (root / "data/processed/v0/lung_masks.parquet").exists()
    assert not (root / "artifacts/p1/c05_masks_v0_validation.json").exists() and _no_staging(root)


def test_resume_fingerprint_records_code_threads_packages_and_selection(project):
    root, digest = project
    _interrupt(root, digest, 1)
    fingerprint = json.loads((root / RESUME_STAGING / ".resume/run.json").read_text(encoding="utf-8"))
    assert fingerprint["threads"] == 1 and len(fingerprint["code_sha256"]) == 64
    assert set(fingerprint["packages"]) == {"torch", "torchxrayvision", "numpy", "scipy", "Pillow"}
    c04 = conform(pd.read_parquet(root / "data/processed/v0/manifest.parquet"))
    assert fingerprint["selected_ids_sha256"] == make_masks._ids_sha256(c04)


def test_resume_with_a_reordered_manifest_and_limit_starts_over(project, capsys):
    root, digest = project
    _interrupt(root, digest, 1, "--limit", "2")
    path = root / "data/processed/v0/manifest.parquet"
    c04 = conform(pd.read_parquet(path))
    c04.iloc[::-1].to_parquet(path, index=False)  # same content hash, different first-N selection
    counting = CountingSegmenter()
    assert make_masks.main(_args(root, digest, "--resume", "--limit", "2"), segmenter=counting,
                           weights_sha256=FAKE_WEIGHTS) == 0
    assert "discarding them and starting over" in capsys.readouterr().err
    report = json.loads((root / LIMITED_REPORT).read_text(encoding="utf-8"))
    assert report["resume"]["staging_state"] == "discarded" and report["resume"]["reused"] == 0
    assert report["all_pass"] and _no_staging(root)


def test_second_resume_run_is_refused_while_the_lock_is_held(project, capsys):
    root, digest = project
    _interrupt(root, digest, 3)
    staged_before = sorted(p.name for p in (root / RESUME_STAGING / ".resume/rows").glob("*.json"))
    lock = root / "data/processed/.staging-masks-v0-resume.lock"
    lock.write_text("held by another run\n", encoding="utf-8")
    counting = CountingSegmenter()
    assert make_masks.main(_args(root, digest, "--resume"), segmenter=counting, weights_sha256=FAKE_WEIGHTS) == 4
    assert "another --resume run" in capsys.readouterr().err and counting.calls == 0
    assert lock.read_text(encoding="utf-8") == "held by another run\n"  # the other run's lock is left alone
    assert sorted(p.name for p in (root / RESUME_STAGING / ".resume/rows").glob("*.json")) == staged_before
    assert not (root / "data/processed/v0/tbx11k/masks").exists()


def test_resume_lock_is_released_after_success_failure_and_interruption(project):
    root, digest = project
    lock = root / "data/processed/.staging-masks-v0-resume.lock"
    _interrupt(root, digest, 2)
    assert not lock.exists()
    assert make_masks.main(_args(root, digest, "--resume"), segmenter=NoisySegmenter(),
                           weights_sha256=FAKE_WEIGHTS) == 1
    assert not lock.exists()
    assert make_masks.main(_args(root, digest, "--resume"), segmenter=StubSegmenter(),
                           weights_sha256=FAKE_WEIGHTS) == 0
    assert not lock.exists()


def test_refused_promotion_keeps_validated_staging_for_a_forced_resume(project, capsys):
    root, digest = project
    assert make_masks.main(_args(root, digest), segmenter=StubSegmenter(), weights_sha256=FAKE_WEIGHTS) == 0
    # Same masks under a different weights label: valid, but differs from what is published.
    assert make_masks.main(_args(root, digest, "--resume"), segmenter=StubSegmenter(),
                           weights_sha256="d" * 64) == 2
    assert "staged masks kept" in capsys.readouterr().err
    assert (root / RESUME_STAGING / ".resume/run.json").exists()
    counting = CountingSegmenter()
    assert make_masks.main(_args(root, digest, "--resume", "--force"), segmenter=counting,
                           weights_sha256="d" * 64) == 0
    report = json.loads((root / "artifacts/p1/c05_masks_v0_validation.json").read_text(encoding="utf-8"))
    assert report["resume"]["staging_state"] == "matched" and report["resume"]["segmented"] == 0
    assert counting.calls == 5  # determinism sample only; nothing segmented again
    assert report["publish"] == "replaced" and _no_staging(root)


def test_resumed_benchmark_timing_counts_segmented_images_only(project):
    root, digest = project
    _interrupt(root, digest, 2, "--limit", "3")
    assert make_masks.main(_args(root, digest, "--resume", "--limit", "3"), segmenter=StubSegmenter(),
                           weights_sha256=FAKE_WEIGHTS) == 0
    limited = json.loads((root / LIMITED_REPORT).read_text(encoding="utf-8"))["limited_run"]
    assert limited["segmented"] == 1 and limited["reused"] == 2 and limited["processed"] == 3
    assert limited["seconds_per_image"] == pytest.approx(limited["segmentation_seconds"], abs=1e-3)


def test_mask_build_restores_torch_settings_and_two_builds_are_byte_identical(project):
    root, digest = project
    threads = max(2, torch.get_num_threads())
    torch.use_deterministic_algorithms(False)
    torch.set_num_threads(threads)
    seen = []

    class Recording(StubSegmenter):
        def __call__(self, x):
            seen.append((torch.are_deterministic_algorithms_enabled(), torch.get_num_threads()))
            return super().__call__(x)

    published = ["data/processed/v0/lung_masks.parquet", "artifacts/p1/c05_masks_v0_validation.json"]
    builds = []
    for _ in range(2):
        assert make_masks.main(_args(root, digest), segmenter=Recording(), weights_sha256=FAKE_WEIGHTS) == 0
        assert not torch.are_deterministic_algorithms_enabled() and torch.get_num_threads() == threads
        masks = root / "data/processed/v0/tbx11k/masks"
        builds.append({p.name: p.read_bytes() for p in sorted(masks.iterdir())})
        for rel in published:
            (root / rel).unlink()
        shutil.rmtree(masks)
    assert seen and set(seen) == {(True, 1)}
    assert len(builds[0]) == 5 and builds[0] == builds[1]
