import json

import pytest
from p3_det.api import _read
from p3_det.verify_runtime import compare_entry, verify


def test_runtime_comparison_catches_count_score_and_geometry_drift():
    expected = {"crop_box": [0, 0, 512, 512], "n_lesions_above_thr": 1,
                "boxes": [[10, 20, 30, 40, 0.8], [50, 60, 70, 80, 0.2]]}
    actual = {**expected, "boxes": list(reversed(expected["boxes"]))}
    assert compare_entry(expected, actual)
    assert not compare_entry(expected, {**actual, "n_lesions_above_thr": 0})
    assert not compare_entry(expected, {**actual, "boxes": [[10, 20, 30, 40, 0.7]]})
    assert not compare_entry(expected, {**actual, "crop_box": [10, 20, 30, 40]})
    empty = {**expected, "boxes": [], "n_lesions_above_thr": 0}
    assert compare_entry(empty, empty)


def test_acceptance_refuses_mock_before_loading_data_or_model(monkeypatch):
    monkeypatch.setenv("TB_MOCK", "1")
    with pytest.raises(PermissionError, match="mock"):
        verify(device="cpu")


def test_runtime_refuses_placeholder_d18_and_checks_optional_guide_ack(tmp_path):
    path = tmp_path / "p3_det_conf_threshold.json"
    record = {"decision_id": "D18", "value": {"conf_threshold": 0.42}, "locked": True,
              "reviewed_by": "p4", "guide_ack": True, "git_sha": "c0ffee1",
              "evidence": ["development.json"], "locked_at": "2026-12-03"}
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(RuntimeError, match="invalid git_sha"):
        _read(path, allow_unlocked=False)
    record["git_sha"] = "a" * 40
    path.write_text(json.dumps(record), encoding="utf-8")
    record["guide_ack"] = False
    path.write_text(json.dumps(record), encoding="utf-8")
    assert _read(path, allow_unlocked=False)["value"]["conf_threshold"] == 0.42
    record["guide_ack"] = True
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(RuntimeError, match="without a matching record"):
        _read(path, allow_unlocked=False)
    record["value"]["guide_ack_record"] = {
        "conf_threshold_acknowledged": 0.42, "date": "2026-12-03", "note": "Synthetic fixture",
    }
    path.write_text(json.dumps(record), encoding="utf-8")
    assert _read(path, allow_unlocked=False)["value"]["conf_threshold"] == 0.42


def test_profile_uses_development_and_detects_interface_drift(tmp_path, monkeypatch):
    import numpy as np
    from PIL import Image
    from p3_det import profile_preprocessing as profile

    image = tmp_path / "full.png"
    Image.new("L", (512, 512), color=10).save(image)
    calls = []

    def inputs(paths, split, dataset, margin, clahe):
        calls.append((split, dataset, margin, clahe))
        return [("dev", image, [0, 0, 512, 512])], 0

    monkeypatch.setattr(profile, "split_images", inputs)
    full = profile.make_preprocessing_candidate_provider(None, margin=None, clahe=False)
    results = profile.measure(None, {
        "full-off": full,
        "full-on": lambda frame: (frame.astype(np.float32), [0, 0, 511, 512]),
    }, n=1, synchronise=lambda: None)
    assert {split for split, *_ in calls} == {"development"}
    assert results[0]["exact_pixel_matches"] == results[0]["exact_crop_matches"] == results[0]["n"] == 1
    assert results[1]["exact_pixel_matches"] == results[1]["exact_crop_matches"] == 0
