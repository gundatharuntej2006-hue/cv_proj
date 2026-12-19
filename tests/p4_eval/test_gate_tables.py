"""Tests for p4_eval: No-test-tuning gate, table generators, challenge mapping, and comparisons."""

import json
import sys
from pathlib import Path
import pandas as pd
import pytest

from p4_eval.challenge import format_challenge_submission, generate_table_12_8_challenge
from p4_eval.comparisons import generate_table_14_comparisons
from p4_eval.external import run_all_external_evaluations
from p4_eval.gate import GateValidationError, check_all_decisions, issue_token
from p4_eval.recalibration import run_external_recalibration
from p4_eval.tables import export_evaluation_tables
from tbcore.validators import validate_c18_tables

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gate_fixtures import write_decisions, write_prereqs  # noqa: E402


def test_gate_check_all_decisions(tmp_path):
    dec_dir = write_decisions(tmp_path)
    assert len(check_all_decisions(dec_dir)) == 24

    record_path = dec_dir / "d01.json"
    record = json.loads(record_path.read_text(encoding="utf-8"))
    record["git_sha"] = "c0ffee1"
    record_path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(GateValidationError, match="placeholder git_sha"):
        check_all_decisions(dec_dir)


def test_gate_issue_token(tmp_path, monkeypatch):
    # Complete synthetic D01-D24 set and sealed-run prerequisites (gate_fixtures.py).
    dec_dir = write_decisions(tmp_path)
    c01, excl, sha = write_prereqs(tmp_path)
    prereqs = dict(c01_path=c01, exclusions_path=excl, exclusions_sha256=sha)
    monkeypatch.setattr("p4_eval.gate.get_decisions_dir", lambda: dec_dir)
    monkeypatch.setattr("p4_eval.gate.get_repo_root", lambda: tmp_path)
    monkeypatch.setattr("p4_eval.gate.resolve_path", lambda _: tmp_path / "audit.md")
    token_path = issue_token("internal_test", out_dir=tmp_path / "tokens", **prereqs)
    assert token_path.exists()
    audit_before = (tmp_path / "audit.md").read_text(encoding="utf-8")
    assert "Issued token for `internal_test`" in audit_before  # tracked audit by default
    assert len(check_all_decisions()) == 24
    with pytest.raises(GateValidationError, match="already exists"):
        issue_token("internal_test", out_dir=tmp_path / "tokens", **prereqs)

    record_path = dec_dir / "d01.json"
    record = json.loads(record_path.read_text(encoding="utf-8"))
    record["git_sha"] = "c0ffee1"
    record_path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(GateValidationError, match="placeholder git_sha"):
        issue_token("external_test", out_dir=tmp_path / "tokens", **prereqs)
    assert not (tmp_path / "tokens" / "token_external_test.json").exists()
    assert (tmp_path / "audit.md").read_text(encoding="utf-8") == audit_before


def test_recalibration_rejects_subsets_without_enough_tb_cases(tmp_path):
    df = pd.DataFrame({"tb_label": [1] * 20 + [0] * 80,
                       "p_tb_raw": [0.8] * 20 + [0.2] * 80})
    with pytest.raises(ValueError, match="only 5 labelled TB cases"):
        run_external_recalibration(df, subset_sizes=[25], out_dir=tmp_path)


def test_table_generation_c18(tmp_path):
    export_evaluation_tables(out_dir=tmp_path)

    t12_1 = tmp_path / "t12_1_classification.csv"
    assert t12_1.exists()
    df12_1 = validate_c18_tables(t12_1)
    assert "roc_auc" in df12_1["metric"].values

    t12_3 = tmp_path / "t12_3_triage.csv"
    assert t12_3.exists()
    df12_3 = validate_c18_tables(t12_3)
    assert df12_3["n_tb"].gt(0).all()


def test_comparisons_and_external_tables(tmp_path):
    with pytest.raises(RuntimeError, match="no verified comparison artifacts"):
        generate_table_14_comparisons(out_dir=tmp_path)
    assert not (tmp_path / "t14_comparisons.csv").exists()

    t13 = run_all_external_evaluations(out_dir=tmp_path)
    assert len(t13) >= 4
    validate_c18_tables(tmp_path / "t13_external.csv")


def test_table_bootstraps_use_the_seed_passed_in():
    import numpy as np
    from p4_eval.tables import generate_table_12_1_classification, generate_table_12_2_calibration
    from p4_stats.ci import bootstrap_ci
    from p4_stats.metrics import compute_ece, compute_roc_auc
    rng = np.random.default_rng(5)
    y = np.array([1] * 30 + [0] * 70)
    df = pd.DataFrame({"tb_label": y, "p_tb_raw": np.clip(0.3 * y + rng.random(100) * 0.7, 0, 1)})
    idx = np.arange(len(y))
    for seed in (42, 123456789):
        t1 = generate_table_12_1_classification(df, seed=seed).set_index("metric")
        _, lo, hi = bootstrap_ci(idx, lambda i: compute_roc_auc(y[i], df.p_tb_raw.to_numpy()[i]),
                                 stratified=True, y=y, seed=seed)
        assert (t1.loc["roc_auc", "ci_low"], t1.loc["roc_auc", "ci_high"]) == (lo, hi)
        t2 = generate_table_12_2_calibration(df, temperature=1.0, seed=seed).set_index("metric")
        _, lo, hi = bootstrap_ci(idx, lambda i: compute_ece(y[i], df.p_tb_raw.to_numpy()[i], n_bins=10),
                                 stratified=True, y=y, seed=seed)
        assert (t2.loc["ece_uncalibrated", "ci_low"], t2.loc["ece_uncalibrated", "ci_high"]) == (lo, hi)
