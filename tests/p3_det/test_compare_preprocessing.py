import hashlib
import json

import numpy as np
import pytest

from p3_det import compare_preprocessing as study
from p3_det.decisions import PREPROCESSING_ABLATION, Refused


ENV = {"gpu": "Tesla T4", "torch": "2.6.0", "cuda": "12.4", "cudnn": 90100, "pip_freeze_sha256": "f" * 64,
       "lock_packages": ["scipy"], "seed_util": "tbcore.seed.set_all", "cudnn_deterministic": True,
       "cudnn_benchmark": False}


def _run(root, name, *, margin, clahe, hit):
    path = root / name
    path.mkdir()
    prep = {"margin": margin, "clahe": clahe, "provisional": True}
    meta = {
        "purpose": PREPROCESSING_ABLATION, "run_dir": name, "input_size": 512,
        "schedule_hash": "same", "seed": 0, "dfine_commit": "test", "repo_git_sha": "test",
        "init": {"note": "test"}, "amp": False, "preprocessing": prep,
        "development_artifact_precision": "native",
        "train_data": {"n": 2, "positives": 1, "negatives": 1, "split": "train"},
        "dev_data": {"fallback_full": int(margin is not None)},
        "config": {"schedule": {"epochs": 1}},
        "input_sha256": {key: "a" * 64 for key in ("c01_split", study.C04_MANIFESTS["v1"], study.FULL_DEV_BOXES)},
        "environments": [ENV],
    }
    gt = {"split": "development", "coords": "full512",
          "images": {"tb": {"boxes": [[0, 0, 10, 10]], "subtype": "active"},
                     "healthy": {"boxes": [], "subtype": None}}}
    det = {"coords": "full512", "input_size": 512, "model_id": name, "epoch": 0, "min_score": 0.01,
           "images": [{"image_id": "tb", "boxes": [[0, 0, 10, 10, 0.99]] if hit else []},
                      {"image_id": "healthy", "boxes": []}]}
    for file, doc in (("run_meta.json", meta), ("dev_ground_truth.json", gt), ("dev_detections_last.json", det)):
        (path / file).write_text(json.dumps(doc))
    (path / "train_log.csv").write_text("epoch\n0\n")
    return path


@pytest.fixture
def runs(tmp_path):
    baseline = _run(tmp_path, "baseline", margin=None, clahe=False, hit=False)
    full_on = _run(tmp_path, "full_on", margin=None, clahe=True, hit=True)
    crop_off = _run(tmp_path, "crop_off", margin=0.10, clahe=False, hit=True)
    crop_on = _run(tmp_path, "crop_on", margin=0.10, clahe=True, hit=True)
    return baseline, [crop_on, crop_off, full_on]  # CLI order must not control comparisons


def test_reports_ordered_comparisons_without_writing_any_decision(tmp_path, runs):
    baseline, candidates = runs
    out = tmp_path / "report.json"
    args = ["--baseline", str(baseline), "--resamples", "8", "--seed", "42", "--out", str(out)]
    for candidate in candidates:
        args += ["--candidate", str(candidate)]
    assert study.main(args) == 0
    report = json.loads(out.read_text())
    assert report["status"] == "provisional"
    assert report["c01_verified_at_training"]
    assert report["runs"][0]["ap50"]["value"] == 0
    assert report["runs"][0]["train_counts"] == {"n": 2, "positives": 1, "negatives": 1}
    assert report["bootstrap"]["seed"] == 42
    assert report["fixed_training_settings"]["schedule_hash"] == "same"
    assert report["runs"][0]["artifact_sha256"]["dev_detections_last.json"] == hashlib.sha256(
        (baseline / "dev_detections_last.json").read_bytes()).hexdigest()
    assert [r["run"] for r in report["runs"]] == ["baseline", "full_on", "crop_off", "crop_on"]
    assert [r["development_fallback_full"] for r in report["runs"]] == [0, 0, 1, 1]
    assert [r["ap50"]["value"] for r in report["runs"]] == [0, 1, 1, 1]
    assert [c["current"] for c in report["comparisons"]] == ["baseline", "full_on", "full_on"]
    assert [c["promoted"] for c in report["comparisons"]] == [True, False, False]
    assert report["choice_for_review"] == "full_on"
    delta = report["comparisons"][0]["paired_ap50_difference"]
    assert delta["value"] == delta["ci_low"] == delta["ci_high"] == 1
    assert delta["n_boxes"] == 1 and delta["n_images"] == 2
    assert {path.name for path in tmp_path.iterdir()} == {"baseline", "full_on", "crop_off", "crop_on", "report.json"}


def test_promotion_requires_both_the_gain_and_a_positive_interval(runs, monkeypatch):
    from p3_det.metrics.detection import MetricResult

    baseline, candidates = runs
    values = iter([(0.0099, 0.002), (0.01, 0.0), (0.03 - 0.02, 0.001)])

    def paired(*args, **kwargs):
        gain, lower = next(values)
        return MetricResult("ap50_difference", gain, lower, 0.02, 2, 1, 1, 1, "bootstrap_percentile")

    monkeypatch.setattr(study, "ap50_difference", paired)
    report = study.compare(baseline, candidates, resamples=8, seed=42)
    assert [c["current"] for c in report["comparisons"]] == ["baseline"] * 3
    assert [c["promoted"] for c in report["comparisons"]] == [False, False, True]
    assert report["choice_for_review"] == "crop_on"


def test_requires_all_four_protocol_candidates(runs):
    baseline, candidates = runs
    with pytest.raises(Refused, match="all three"):
        study.compare(baseline, candidates[:-1], resamples=8, seed=42)


def test_report_accepts_verified_v0_manifest_but_refuses_mixed_versions(runs):
    baseline, candidates = runs
    for run in [baseline, *candidates]:
        path = run / "run_meta.json"
        meta = json.loads(path.read_text())
        digest = meta["input_sha256"].pop(study.C04_MANIFESTS["v1"])
        meta["input_sha256"][study.C04_MANIFESTS["v0"]] = digest
        meta["c04_manifest_verified"] = True
        path.write_text(json.dumps(meta))

    report = study.compare(baseline, candidates, resamples=2, seed=42)
    assert report["c04_verified_at_training"]
    assert report["shared_input_sha256"][study.C04_MANIFESTS["v0"]] == digest

    meta["input_sha256"][study.C04_MANIFESTS["v1"]] = meta["input_sha256"].pop(study.C04_MANIFESTS["v0"])
    path.write_text(json.dumps(meta))
    with pytest.raises(Refused, match="shared input digests"):
        study.compare(baseline, candidates, resamples=2, seed=42)


def test_canonical_d21_draws_are_reused_and_reported(tmp_path, runs):
    baseline, candidates = runs
    draws = tmp_path / "draws.csv"
    raw = (b"replicate,stratum,draw_position,image_id\n"
           b"0,tb,0,tb\n0,non_tb,0,healthy\n1,tb,0,tb\n1,non_tb,0,healthy\n")
    assert study.main(["--baseline", str(baseline), "--resamples", "2", "--seed", "42",
                       "--create-resampling-csv", str(draws)]) == 0
    assert draws.read_bytes() == raw
    report = study.compare(baseline, candidates, resamples=2, seed=42, resampling_csv=draws)
    assert report["bootstrap"]["derived_seed"] == 380664076
    assert report["bootstrap"]["resampling_csv_sha256"] == hashlib.sha256(raw).hexdigest()
    assert report["runs"][0]["replicate_ap50"] == [0, 0]
    assert report["comparisons"][0]["replicate_ap50_difference"] == [1, 1]
    assert report["comparisons"][0]["paired_ap50_difference"]["name"] == "ap50_difference"
    assert report["choice_for_review"] == "full_on"

    draws.write_bytes(raw.replace(b"0,non_tb,0,healthy", b"0,non_tb,0,tb"))
    with pytest.raises(Refused, match="replicate 0, non_tb draw 0"):
        study.compare(baseline, candidates, resamples=2, seed=42, resampling_csv=draws)


def test_canonical_study_reports_invalid_replicates(tmp_path, runs, monkeypatch):
    draws = tmp_path / "draws.csv"
    draws.write_bytes(b"replicate,stratum,draw_position,image_id\n0,tb,0,tb\n0,non_tb,0,healthy\n")
    monkeypatch.setattr(study, "ap50_resamples", lambda *args: np.array([np.nan]))
    baseline, candidates = runs
    out = tmp_path / "invalid.json"
    args = ["--baseline", str(baseline), "--resamples", "1", "--seed", "42",
            "--resampling-csv", str(draws), "--out", str(out)]
    for candidate in candidates:
        args += ["--candidate", str(candidate)]

    assert study.main(args) == 2
    report = json.loads(out.read_text())
    assert report["status"] == "invalid"
    assert report["choice_for_review"] is None
    assert all(run["invalid_replicate_ids"] == [0] for run in report["invalid_runs"])
    assert all(run["replicate_ap50"] == [None] for run in report["runs"])


@pytest.mark.parametrize(("change", "message"), [
    ("split_digest", "shared input digests"),
    ("cohort", "ground truth"),
    ("missing_detection", "cover each development image"),
    ("initialization", "in init"),
    ("precision", "artifact precision"),
])
def test_refuses_incomparable_runs(runs, change, message):
    baseline, candidates = runs
    candidate = candidates[0]
    if change in ("split_digest", "initialization", "precision"):
        path = candidate / "run_meta.json"
        doc = json.loads(path.read_text())
        if change == "split_digest":
            doc["input_sha256"]["c01_split"] = "b" * 64
        elif change == "initialization":
            doc["init"] = {"note": "different initialization"}
        else:
            doc["development_artifact_precision"] = "rounded_3dp"
    elif change == "cohort":
        path = candidate / "dev_ground_truth.json"
        doc = json.loads(path.read_text())
        doc["images"]["tb"]["boxes"] = [[1, 1, 10, 10]]
    else:
        path = candidate / "dev_detections_last.json"
        doc = json.loads(path.read_text())
        doc["images"].pop()
    path.write_text(json.dumps(doc))
    with pytest.raises(Refused, match=message):
        study.compare(baseline, candidates, resamples=8, seed=42)


def _set_environment(run, **changes):
    path = run / "run_meta.json"
    doc = json.loads(path.read_text())
    doc["environments"] = [{**ENV, **changes}]
    path.write_text(json.dumps(doc))


@pytest.mark.parametrize(("change", "field"), [
    ({"gpu": "Tesla P100-PCIE-16GB"}, "gpu"),
    ({"torch": "2.7.0"}, "torch"),
    ({"pip_freeze_sha256": "e" * 64}, "pinned_packages"),
    ({"seed_util": "fallback (tbcore.seed not available)"}, "seeding"),
])
def test_refuses_runs_from_different_environments_unless_a_reason_is_recorded(runs, change, field):
    baseline, candidates = runs
    for run in (baseline, *candidates):
        _set_environment(run)
    _set_environment(candidates[0], **change)
    with pytest.raises(Refused, match=f"not comparable.*{field}"):
        study.compare(baseline, candidates, resamples=8, seed=42)
    with pytest.raises(Refused, match="written reason"):
        study.compare(baseline, candidates, resamples=8, seed=42, environment_override=" ")
    report = study.compare(baseline, candidates, resamples=8, seed=42, environment_override="reviewed exception")
    assert report["environment"]["mismatches"] == [field]
    assert report["environment"]["override"] == "reviewed exception"


def test_baseline_replicate_is_descriptive_and_never_a_study_arm(tmp_path, runs):
    baseline, candidates = runs
    replicate = _run(tmp_path, "baseline_replicate1", margin=None, clahe=False, hit=True)
    path = replicate / "run_meta.json"
    doc = json.loads(path.read_text())
    doc["replicate"] = {"number": 1, "note": "declared"}
    path.write_text(json.dumps(doc))
    with pytest.raises(Refused, match="replicate is descriptive"):
        study.compare(replicate, candidates, resamples=8, seed=42)
    with pytest.raises(Refused, match="replicate is descriptive"):
        study.compare(baseline, [replicate, *candidates[1:]], resamples=8, seed=42)
    report = study.compare(baseline, candidates, resamples=8, seed=42, baseline_replicate=replicate)
    noise = report["baseline_replicate"]
    assert noise["ap50_minus_baseline"] == 1 and noise["abs_gap_at_least_minimum_gain"] is True
    assert report["choice_for_review"] == "full_on"            # the replicate does not change the rule
    with pytest.raises(Refused, match="declared replicate"):
        study.compare(baseline, candidates, resamples=8, seed=42, baseline_replicate=candidates[0])
