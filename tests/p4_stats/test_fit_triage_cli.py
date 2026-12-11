"""D22/D23 fitting CLI on synthetic C08/C01 files: split filtering, label join, evidence, drafts."""

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from p4_stats import fit_triage as ft
from tbcore.version import compute_decisions_hash


def synthetic(tmp_path, n_dev=40, n_cal=60, extra_c08=None, c01_changes=None):
    rng = np.random.default_rng(7)
    c01_rows, c08_rows = [], []
    for split, n in (("train", 10), ("development", n_dev), ("calibration", n_cal)):
        for k in range(n):
            y = k % 2
            iid = f"syn_{split[:3]}_{k}"
            c01_rows.append({"image_id": iid, "rel_path": f"x/{iid}.png", "official_split": "train",
                             "split": split, "category": "tb" if y else "healthy", "tb_label": y,
                             "active_tb_label": y, "has_boxes": False, "n_boxes": 0, "dup_of": "",
                             "split_version": "v1", "seed": 1})
            p = float(np.clip(rng.normal(0.7 if y else 0.3, 0.15), 0.01, 0.99))
            c08_rows.append({"image_id": iid, "dataset": "tbx11k", "split": split, "model_id": "m1",
                             "head": "binary", "p_tb_raw": p, "is_primary": True})
    c01 = pd.DataFrame(c01_rows)
    for iid, col, val in (c01_changes or []):
        c01.loc[c01.image_id == iid, col] = val
    c08 = pd.DataFrame(c08_rows + (extra_c08 or []))
    c01_path, c08_path = tmp_path / "c01.csv", tmp_path / "c08.csv"
    c01.to_csv(c01_path, index=False)
    c08.to_csv(c08_path, index=False)
    return c08_path, c01_path


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_temperature_then_thresholds_write_evidence_and_unlocked_drafts(tmp_path):
    c08, c01 = synthetic(tmp_path)
    before = compute_decisions_hash()
    assert ft.main(["temperature", "--c08", str(c08), "--c01", str(c01),
                    "--out-dir", str(tmp_path / "cal")]) == 0
    fit = json.loads((tmp_path / "cal/dev_temperature_fit.json").read_text())
    assert fit["split"] == "development" and fit["n"] == 40 and fit["n_tb"] == 20
    assert fit["inputs"]["c08"]["sha256"] == sha(c08) and fit["inputs"]["c01"]["sha256"] == sha(c01)

    d22 = json.loads((tmp_path / "cal/d22_proposal_DRAFT.json").read_text())
    assert d22["locked"] is False and d22["locked_at"] is None and d22["guide_ack"] is False
    assert d22["reviewed_by"] is None and d22["review_status"] == "reviewed_by: pending"
    assert d22["git_sha"] is None and d22["data_used"] == ["development"]
    assert d22["preregistered_at"] == "2026-10-05"  # copied from decisions/, not invented
    assert d22["value"]["temperature"] == fit["temperature"]
    for ref, digest in d22["evidence_sha256"].items():
        assert sha(tmp_path / "cal" / ref.rsplit("/", 1)[-1]) == digest
    assert len(d22["evidence"]) == 2

    assert ft.main(["thresholds", "--c08", str(c08), "--c01", str(c01),
                    "--temperature-fit", str(tmp_path / "cal/dev_temperature_fit.json"),
                    "--out-dir", str(tmp_path / "tri")]) == 0
    metrics = json.loads((tmp_path / "tri/calibration_split_metrics.json").read_text())
    assert metrics["split"] == "calibration" and metrics["n"] == 60 and metrics["n_tb"] == 30
    assert metrics["temperature"] == fit["temperature"]
    curve = pd.read_parquet(tmp_path / "tri/operating_curve_calibration_v1.parquet")
    assert curve["is_locked_default"].any()
    d23 = json.loads((tmp_path / "tri/d23_proposal_DRAFT.json").read_text())
    assert d23["locked"] is False and d23["reviewed_by"] is None and d23["data_used"] == ["calibration"]
    assert d23["value"]["t_lower"] == round(metrics["t_lower"], 4)
    assert compute_decisions_hash() == before  # decisions/ untouched


def test_labels_come_from_c01_not_c08(tmp_path):
    c08, c01 = synthetic(tmp_path)
    df = pd.read_csv(c08)
    df["tb_label"] = 1  # a stray label column in C08 is ignored
    df.to_csv(c08, index=False)
    joined = ft.load_split_scores(c08, c01, "development")
    assert joined["tb_label"].sum() == 20 and set(joined["split"]) == {"development"}


@pytest.mark.parametrize("kwargs,needle", [
    ({"extra_c08": [{"image_id": "syn_int_0", "dataset": "tbx11k", "split": "internal_test",
                     "model_id": "m1", "head": "binary", "p_tb_raw": 0.5, "is_primary": True}]},
     "sealed-split"),
    ({"extra_c08": [{"image_id": "syn_dev_x", "dataset": "tbx11k", "split": "development",
                     "model_id": "m1", "head": "binary", "p_tb_raw": 0.5, "is_primary": True}]},
     "not in the C01 file"),
    ({"c01_changes": [("syn_dev_0", "split", "calibration")]}, "different split in C01"),
    ({"extra_c08": [{"image_id": "syn_dev_0", "dataset": "tbx11k", "split": "development",
                     "model_id": "m2", "head": "binary", "p_tb_raw": 0.5, "is_primary": True}]},
     "exactly one model"),
])
def test_inputs_that_would_mix_splits_or_models_are_refused(tmp_path, capsys, kwargs, needle):
    c08, c01 = synthetic(tmp_path, **kwargs)
    assert ft.main(["temperature", "--c08", str(c08), "--c01", str(c01),
                    "--out-dir", str(tmp_path / "cal")]) == 1
    err = capsys.readouterr().err
    assert needle in err and "syn_" not in err
    assert not (tmp_path / "cal" / "d22_proposal_DRAFT.json").exists()


def test_existing_evidence_is_not_overwritten(tmp_path):
    c08, c01 = synthetic(tmp_path)
    args = ["temperature", "--c08", str(c08), "--c01", str(c01), "--out-dir", str(tmp_path / "cal")]
    assert ft.main(args) == 0
    assert ft.main(args) == 1


def test_thresholds_refuse_a_fit_from_another_model(tmp_path):
    c08, c01 = synthetic(tmp_path)
    assert ft.main(["temperature", "--c08", str(c08), "--c01", str(c01),
                    "--out-dir", str(tmp_path / "cal")]) == 0
    fit_path = tmp_path / "cal/dev_temperature_fit.json"
    fit = json.loads(fit_path.read_text())
    fit["model_id"] = "other"
    fit_path.write_text(json.dumps(fit))
    with pytest.raises(ValueError, match="different model"):
        ft.run_thresholds(c08, c01, fit_path, tmp_path / "tri")


def test_fit_functions_refuse_other_splits():
    dev = pd.DataFrame({"split": ["development", "calibration"], "p_tb_raw": [0.2, 0.8], "y": [0, 1]})
    with pytest.raises(ValueError, match="not development"):
        ft.fit_temperature_on_dev(dev)
    cal = pd.DataFrame({"p_tb_raw": np.linspace(0.1, 0.9, 20), "y": [1] * 10 + [0] * 10})
    with pytest.raises(ValueError, match="'split' column"):
        ft.fit_thresholds_on_calibration(cal, 1.0)


def test_recorded_thresholds_are_floored_ceiled_and_the_evidence_uses_them(tmp_path, monkeypatch):
    """Rounding t_lower up would drop TB cases between the fitted and the recorded value."""
    monkeypatch.setattr(ft, "compute_conformal_lower_threshold", lambda s, alpha: 0.4123456)
    monkeypatch.setattr(ft, "compute_precision_upper_threshold",
                        lambda *a, **k: (0.8765432, 0.9))
    c08, c01 = synthetic(tmp_path)
    assert ft.main(["temperature", "--c08", str(c08), "--c01", str(c01),
                    "--out-dir", str(tmp_path / "cal")]) == 0
    res = ft.run_thresholds(c08, c01, tmp_path / "cal/dev_temperature_fit.json", tmp_path / "tri")
    d23 = json.loads((tmp_path / "tri/d23_proposal_DRAFT.json").read_text())
    metrics = json.loads((tmp_path / "tri/calibration_split_metrics.json").read_text())
    assert d23["value"]["t_lower"] == 0.4123 and d23["value"]["t_upper"] == 0.8766
    assert metrics["t_lower"] == 0.4123 and metrics["t_upper"] == 0.8766
    assert res["t_lower"] == 0.4123 and res["t_upper"] == 0.8766


def _upper_case(monkeypatch, fitted):
    """Calibration scores where ceiling the fitted t_upper drops the TB case at 0.87655."""
    monkeypatch.setattr(ft, "compute_conformal_lower_threshold", lambda s, alpha: 0.3)
    monkeypatch.setattr(ft, "compute_precision_upper_threshold", lambda *a, **k: (fitted, 0.8))
    p = [0.1, 0.2, 0.25, 0.4, 0.5, 0.87655, 0.88003, 0.89, 0.90, 0.91]
    y = [0, 0, 1, 1, 0, 1, 0, 1, 1, 1]
    return pd.DataFrame({"split": "calibration", "p_tb_raw": p, "y": y})


def _meets(df, t, target, min_count):
    upper = df.p_tb_raw.to_numpy() >= t
    return upper.sum() >= min_count and df.y.to_numpy()[upper].mean() >= target


def test_ceiled_t_upper_steps_up_when_precision_falls_below_target(monkeypatch):
    df = _upper_case(monkeypatch, 0.87651)          # fitted: 4 of 5 TB (0.80); at 0.8766: 3 of 4 (0.75)
    assert _meets(df, 0.87651, 0.8, 2) and not _meets(df, 0.8766, 0.8, 2)
    _, t_upper, record = ft.fit_thresholds_on_calibration(df, 1.0, target_precision=0.8, min_upper_count=2)
    assert t_upper == record["value"]["t_upper"] == 0.8801    # lowest 4-decimal value that qualifies
    assert _meets(df, t_upper, 0.8, 2)


def test_ceiled_t_upper_is_never_recorded_below_min_upper_count(monkeypatch):
    df = _upper_case(monkeypatch, 0.87651)          # fitted: 5 cases; at 0.8766 and above: at most 4
    _, t_upper, _ = ft.fit_thresholds_on_calibration(df, 1.0, target_precision=0.8, min_upper_count=5)
    assert t_upper == 1.01                          # unattainable: TB category empty, as documented


def test_thresholds_evidence_meets_the_target_at_the_recorded_t_upper(tmp_path, monkeypatch):
    c08, c01 = synthetic(tmp_path)
    assert ft.main(["temperature", "--c08", str(c08), "--c01", str(c01), "--out-dir", str(tmp_path / "cal")]) == 0
    ft.run_thresholds(c08, c01, tmp_path / "cal/dev_temperature_fit.json", tmp_path / "tri", min_upper_count=3)
    m = json.loads((tmp_path / "tri/calibration_split_metrics.json").read_text())
    assert m["t_upper"] == 1.01 or (m["n_at_or_above_t_upper"] >= m["min_upper_count"]
                                    and m["precision_at_t_upper"] >= m["target_precision"])


@pytest.mark.parametrize("x", [0.12345, 0.1, 0.70000001, 0.99999, 1.01])
def test_floor_and_ceil_bracket_the_fitted_value(x):
    lo, hi = ft._floor4(x), ft._ceil4(x)
    assert lo <= x <= hi and round(lo, 4) == lo and round(hi, 4) == hi


def test_a_c08_with_no_primary_model_says_which_model_id_to_pass(tmp_path, capsys):
    """p2_44 exports is_primary=False (none is primary before D11): the refusal names the fix."""
    c08, c01 = synthetic(tmp_path)
    df = pd.read_csv(c08)
    df["is_primary"] = False
    df.to_csv(c08, index=False)
    out = ["--out-dir", str(tmp_path / "cal")]
    assert ft.main(["temperature", "--c08", str(c08), "--c01", str(c01)] + out) == 1
    err = capsys.readouterr().err
    assert "found 0" in err and "is_primary" in err and "pass --model-id with one of: m1" in err
    assert "syn_" not in err
    assert ft.main(["temperature", "--c08", str(c08), "--c01", str(c01), "--model-id", "m9"] + out) == 1
    assert "no development row has model_id 'm9'" in capsys.readouterr().err
    assert ft.main(["temperature", "--c08", str(c08), "--c01", str(c01), "--model-id", "m1"] + out) == 0


def test_running_fit_triage_as_a_module_gives_no_runpy_warning():
    import os
    import subprocess
    import sys
    from pathlib import Path
    src = Path(__file__).resolve().parents[2] / "src"
    env = {**os.environ, "PYTHONPATH": str(src)}
    proc = subprocess.run([sys.executable, "-W", "error::RuntimeWarning", "-m", "p4_stats.fit_triage", "--help"],
                          capture_output=True, text=True, env=env)
    assert proc.returncode == 0 and "RuntimeWarning" not in proc.stderr, proc.stderr
    import p4_stats
    assert p4_stats.build_triage_table is ft.build_triage_table          # the package names still resolve
    with pytest.raises(AttributeError):
        p4_stats.no_such_name
