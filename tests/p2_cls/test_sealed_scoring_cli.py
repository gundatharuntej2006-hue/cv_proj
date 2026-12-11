"""Exercise the scorer with a synthetic C01, frozen exclusions, and mock embeddings."""

import importlib.util
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from p2_cls import registry, sealed
from p4_eval import gate
from tbcore import guard
from tests.gate_tokens import write_gate_token
from tests.p4_eval.gate_fixtures import (
    exclusions_record, record, write_c01, write_decisions, write_exclusions,
)


SCRIPT = Path(__file__).resolve().parents[2] / "scripts/p2_14_score_sealed.py"
SPEC = importlib.util.spec_from_file_location("p2_14_score_sealed", SCRIPT)
CLI = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CLI)
SYNTHETIC_KEY = "synthetic-sealed-scoring-key"


@pytest.fixture
def scoring(tmp_path, monkeypatch):
    c01 = write_c01(tmp_path / "c01.csv")
    rows = pd.read_csv(c01)
    rows.loc[rows["image_id"].isin(["syn_int_3", "syn_int_5"]), "category"] = "tb"
    rows.loc[rows["image_id"] == "syn_int_3", "active_tb_label"] = 1
    rows.loc[rows["image_id"] == "syn_int_5", "active_tb_label"] = np.nan
    rows.to_csv(c01, index=False)
    exclusions = tmp_path / "exclusions.json"
    exclusion_sha = write_exclusions(exclusions, exclusions_record(c01))
    weight = tmp_path / "head.npz"
    np.savez(weight, W=np.array([[0.0], [1.0]]), b=np.zeros(2), n_classes=np.array(2))
    entry = registry.RegistryEntry(
        model_id="mock", head_type="binary", variant="mock", backbone="mock",
        weight_path=str(weight), weight_sha256=sealed.file_sha256(weight), n_classes=2, is_primary=True,
    )
    out = tmp_path / "sealed"
    model_seal = sealed.seal("mock", entry, {"temperature": 2.0}, c01, out)
    token = sealed.save_token(sealed.issue_token(model_seal, SYNTHETIC_KEY), out / "signed.json")
    gate_dir = tmp_path / "gate"
    embedding_path = tmp_path / "artifacts/p2/emb/radino_tbx11k_mock_c04_v1.npz"
    embedding_path.parent.mkdir(parents=True)
    ids = ["syn_int_5", "syn_cal_0", "syn_int_0", "syn_int_3", "syn_int_4", "syn_int_2", "syn_int_1"]
    np.savez(embedding_path, image_id=ids, emb=np.array([[5], [20], [100], [3], [4], [2], [101]]))

    monkeypatch.setattr(CLI, "ROOT", tmp_path)
    monkeypatch.setattr(CLI, "SEAL_DIR", out)
    monkeypatch.setattr(CLI, "load_bundle_entry", lambda: ({}, entry, {}))
    monkeypatch.setattr(guard, "resolve_path", lambda _: gate_dir)
    monkeypatch.setenv("TB_SEAL_KEY", SYNTHETIC_KEY)
    args = SimpleNamespace(seal_id="mock", token=token, split=c01, exclusions=exclusions, key_file=None)
    return args, out, gate_dir, exclusion_sha, embedding_path


@pytest.mark.parametrize("mismatch, message", [
    (None, "[SEAL REVIEW PASS]"),
    ("C01", "reviewed C01 SHA-256"),
    ("D14", "locked D14"),
    ("D22", "locked D22"),
    ("D23", "sealed t_upper does not match locked D23"),
    ("unlocked", "locked=false"),
])
def test_seal_review_uses_only_metadata(scoring, monkeypatch, capsys, mismatch, message):
    args, out, gate_dir, _, _ = scoring
    root = args.split.parent
    approved_sha = sealed.file_sha256(args.split)
    args.split.unlink()
    _, entry, _ = CLI.load_bundle_entry()
    thresholds = {"temperature": 2.0, "t_lower": 0.2, "t_upper": 1.01}
    monkeypatch.setattr(CLI, "load_bundle_entry", lambda: ({"provisional": False}, entry, thresholds))
    monkeypatch.setattr(CLI, "get_key", lambda *_: pytest.fail("signing key accessed during review"))
    monkeypatch.setattr(guard, "check_split_access", lambda *_a, **_kw: pytest.fail("gate accessed"))
    monkeypatch.setattr(sys, "argv", [
        str(SCRIPT), "seal", "--seal-id", "metadata", "--c01-sha256", approved_sha,
    ])
    assert CLI.main() is None
    assert sealed.load_seal(out / "seal_metadata.json").split_sha256 == approved_sha

    overrides = {
        "D14": {**record("D14"), "value": {"mock": "0" * 64 if mismatch == "D14" else entry.weight_sha256}},
        "D22": {**record("D22"), "locked": mismatch != "unlocked",
                "value": {"temperature": 1.0 if mismatch == "D22" else 2.0}},
        "D23": {**record("D23"), "value": {"t_lower": 0.2, "t_upper": 0.8 if mismatch == "D23" else 1.01}},
    }
    dec_dir = write_decisions(root, overrides=overrides)
    monkeypatch.setattr(gate, "get_decisions_dir", lambda: dec_dir)
    monkeypatch.setattr(gate, "get_repo_root", lambda: root)
    monkeypatch.setattr(sys, "argv", [
        str(SCRIPT), "review-seal", "--seal-id", "metadata", "--c01-sha256",
        "0" * 64 if mismatch == "C01" else approved_sha,
    ])
    assert CLI.main() == (0 if mismatch is None else 2)
    assert message in capsys.readouterr().out
    assert not gate_dir.exists()
    assert not (out / "gate_metadata.json").exists()


def test_scorer_excludes_both_groups_and_scores_the_gate_count(scoring, monkeypatch, capsys):
    args, out, gate_dir, sha, _ = scoring
    root = args.split.parent
    monkeypatch.setattr(gate, "get_repo_root", lambda: root)
    monkeypatch.setattr(gate, "resolve_path", lambda _: root / "audit.md")
    token = gate.issue_token("internal_test", out_dir=gate_dir, c01_path=args.split,
                             exclusions_path=args.exclusions, exclusions_sha256=sha,
                             dec_dir=write_decisions(root))
    seen = []
    classify = registry.classify_embeddings
    read_bytes = Path.read_bytes
    manifest_reads = []

    def count_manifest_reads(path):
        if path == args.split:
            manifest_reads.append(path)
        return read_bytes(path)

    def predict(entry, features):
        seen.extend(features[:, 0])
        return classify(entry, features)

    monkeypatch.setattr(registry, "classify_embeddings", predict)
    monkeypatch.setattr(Path, "read_bytes", count_manifest_reads)
    CLI.cmd_score(args)
    assert seen == [2, 3, 4, 5]
    assert manifest_reads == [args.split]
    result = json.loads((out / "sealed_result_mock.json").read_text(encoding="utf-8"))
    assert result["metrics"]["n"] == 4
    assert result["metrics"]["n_tb"] == 2
    export, = (root / "runs/p4-sealed-scores").glob("*.csv")
    assert result["metrics"]["per_image_scores_sha256"] == sealed.file_sha256(export)
    scores = pd.read_csv(export)
    assert scores["image_id"].tolist() == ["syn_int_2", "syn_int_3", "syn_int_4", "syn_int_5"]
    assert scores["tb_label"].tolist() == [0, 1, 0, 1]
    assert scores["active_tb_label"].iloc[:3].tolist() == [0, 1, 0]
    assert pd.isna(scores["active_tb_label"].iloc[3])
    np.testing.assert_allclose(scores["p_tb_raw"], 1 / (1 + np.exp(-np.array(seen))), rtol=1e-6)
    np.testing.assert_allclose(scores["p_tb_cal"], 1 / (1 + np.exp(-np.array(seen) / 2)), rtol=1e-6)
    assert json.loads(token.read_text(encoding="utf-8"))["consumed"] is True
    assert "syn_int_" not in capsys.readouterr().out
    assert not list(export.parent.glob("*.tmp"))
    assert CLI.cmd_score(args) == 2
    assert manifest_reads == [args.split]
    assert result["metrics"]["per_image_scores_sha256"] == sealed.file_sha256(export)

    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "tables", "--seal-id", "mock"])
    monkeypatch.setattr(CLI, "cmd_score", lambda *_: pytest.fail("scorer was invoked"))
    monkeypatch.setattr(CLI, "load_bundle_entry", lambda: pytest.fail("bundle was opened"))
    monkeypatch.setattr(CLI, "get_key", lambda *_: pytest.fail("signing key was requested"))
    assert CLI.main() == 0
    output_dir = export.parent / f"tables_{result['seal']['config_sha']}"
    for name in ("t12_1_classification.csv", "t12_2_calibration.csv"):
        table = pd.read_csv(output_dir / name)
        assert table.iloc[0][["n_tb", "n_non_tb"]].tolist() == [2, 2]
        assert set(table["model_id"]) == {"mock"}
        assert "image_id" not in table.columns
    calibration = pd.read_csv(output_dir / "t12_2_calibration.csv")
    assert calibration["value"].nunique() == 2
    assert calibration["note"].str.contains("T=2.000", regex=False).any()
    assert CLI.main() == 0
    assert manifest_reads == [args.split]
    assert seen == [2, 3, 4, 5]
    assert len(sealed.ledger_entries(out)) == 1


@pytest.mark.parametrize("mismatch, message", [
    ("checksum", "SHA-256 does not match"),
    ("count", "row count does not match"),
])
def test_tables_refuses_inconsistent_saved_scores(scoring, capsys, mismatch, message):
    args, out, _, _, _ = scoring
    seal = sealed.load_seal(out / "seal_mock.json")
    directory = args.split.parent / CLI.SCORE_SUBDIR
    directory.mkdir(parents=True)
    saved = b"image_id,tb_label,active_tb_label,p_tb_raw,p_tb_cal\na,0,0,0.2,0.3\nb,1,1,0.8,0.7\n"
    (directory / f"scores_{seal.config_sha}.csv").write_bytes(saved)
    sha = hashlib.sha256(saved).hexdigest()
    summary = {
        "seal": seal.to_json(),
        "metrics": {"n": 3, "n_tb": 1, "per_image_scores_sha256": sha if mismatch == "count" else "0" * 64},
    }
    (out / "sealed_result_mock.json").write_text(json.dumps(summary), encoding="utf-8")

    assert CLI.cmd_tables(args) == 2
    assert message in capsys.readouterr().out
    assert not list(directory.glob("tables_*"))


@pytest.mark.parametrize("field,bad_value", [
    ("exclusions_sha256", "a" * 64),
    ("c01_sha256", "b" * 64),
    ("eligible_denominator", 5),
])
def test_scorer_refuses_gate_mismatch_before_reading_c01(scoring, monkeypatch, capsys, field, bad_value):
    args, out, gate_dir, sha, _ = scoring
    claims = {"c01_sha256": sealed.file_sha256(args.split), "exclusions_sha256": sha,
              "eligible_denominator": 4}
    claims[field] = bad_value
    token = write_gate_token(gate_dir, **claims)
    read_bytes = Path.read_bytes

    def checked_read(path):
        assert path != args.split
        return read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", checked_read)
    assert CLI.cmd_score(args) == 2
    assert field in capsys.readouterr().out
    assert json.loads(token.read_text(encoding="utf-8"))["consumed"] is False
    assert not sealed.attempt_entries(out)


def test_scorer_rejects_count_mismatch_after_applying_exclusions(scoring, monkeypatch, capsys):
    args, out, gate_dir, _, _ = scoring
    sha = write_exclusions(args.exclusions, exclusions_record(args.split, eligible_denominator=5))
    write_gate_token(gate_dir, c01_sha256=sealed.file_sha256(args.split),
                     exclusions_sha256=sha, eligible_denominator=5)
    monkeypatch.setattr(registry, "classify_embeddings",
                        lambda *_: pytest.fail("the mismatched cohort reached the classifier"))

    assert CLI.cmd_score(args) == 2
    assert "expected 5 eligible internal_test cases, found 4" in capsys.readouterr().out
    assert not sealed.ledger_entries(out)


@pytest.mark.parametrize("problem,message", [
    ("missing embedding", "found embeddings for 3 of 4"),
    ("duplicate embedding", "duplicate embeddings"),
    ("wrong prediction count", "expected 4 finite internal_test predictions"),
])
def test_scorer_rejects_incomplete_or_ambiguous_results(scoring, monkeypatch, capsys, problem, message):
    args, out, gate_dir, sha, emb_path = scoring
    write_gate_token(gate_dir, c01_sha256=sealed.file_sha256(args.split), exclusions_sha256=sha)
    if problem == "wrong prediction count":
        monkeypatch.setattr(registry, "classify_embeddings", lambda *_: np.zeros(3))
    else:
        ids = ["syn_int_2", "syn_int_3", "syn_int_4"]
        if problem == "duplicate embedding":
            ids += ["syn_int_4", "syn_int_5"]
        np.savez(emb_path, image_id=ids, emb=np.zeros((len(ids), 1)))
        monkeypatch.setattr(registry, "classify_embeddings",
                            lambda *_: pytest.fail("incomplete embeddings reached the classifier"))

    assert CLI.cmd_score(args) == 2
    output = capsys.readouterr().out
    assert message in output
    assert "syn_int_" not in output
    assert sealed.attempt_entries(out)[0]["outcome"].startswith("failed: SealError")
    assert not sealed.ledger_entries(out)
    assert not (out / "sealed_result_mock.json").exists()
    assert not list((args.split.parent / "runs/p4-sealed-scores").iterdir())


def test_export_publish_failure_does_not_record_success(scoring, monkeypatch, capsys):
    args, out, gate_dir, sha, _ = scoring
    token = write_gate_token(gate_dir, c01_sha256=sealed.file_sha256(args.split), exclusions_sha256=sha)

    def refuse_publication(*_):
        raise PermissionError("mock output write failure")

    monkeypatch.setattr(CLI.os, "link", refuse_publication)
    assert CLI.cmd_score(args) == 2
    assert "could not save local per-image scores" in capsys.readouterr().out
    assert not list((args.split.parent / "runs/p4-sealed-scores").iterdir())
    assert json.loads(token.read_text(encoding="utf-8"))["consumed"] is True
    assert sealed.attempt_entries(out)[0]["outcome"].startswith("failed: SealError")
    assert not sealed.ledger_entries(out)
