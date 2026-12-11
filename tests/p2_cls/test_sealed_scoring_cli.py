"""Exercise the scorer with a synthetic C01, frozen exclusions, and mock embeddings."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from p2_cls import registry, sealed
from p4_eval import gate
from tbcore import guard
from tests.gate_tokens import write_gate_token
from tests.p4_eval.gate_fixtures import exclusions_record, write_c01, write_decisions, write_exclusions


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
    rows.fillna("").to_csv(c01, index=False)
    exclusions = tmp_path / "exclusions.json"
    exclusion_sha = write_exclusions(exclusions, exclusions_record(c01))
    weight = tmp_path / "head.npz"
    np.savez(weight, W=np.array([[0.0], [1.0]]), b=np.zeros(2), n_classes=np.array(2))
    entry = registry.RegistryEntry(
        model_id="mock", head_type="binary", variant="mock", backbone="mock",
        weight_path=str(weight), weight_sha256=sealed.file_sha256(weight), n_classes=2, is_primary=True,
    )
    out = tmp_path / "sealed"
    model_seal = sealed.seal("mock", entry, {"temperature": 1.0}, c01, out)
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


def test_scorer_excludes_both_groups_and_scores_the_gate_count(scoring, monkeypatch):
    args, out, gate_dir, sha, _ = scoring
    root = args.split.parent
    monkeypatch.setattr(gate, "get_repo_root", lambda: root)
    monkeypatch.setattr(gate, "resolve_path", lambda _: root / "audit.md")
    token = gate.issue_token("internal_test", out_dir=gate_dir, c01_path=args.split,
                             exclusions_path=args.exclusions, exclusions_sha256=sha,
                             dec_dir=write_decisions(root))
    seen = []
    classify = registry.classify_embeddings

    def predict(entry, features):
        seen.extend(features[:, 0])
        return classify(entry, features)

    monkeypatch.setattr(registry, "classify_embeddings", predict)
    CLI.cmd_score(args)
    assert seen == [2, 3, 4, 5]
    result = json.loads((out / "sealed_result_mock.json").read_text(encoding="utf-8"))
    assert result["metrics"]["n"] == 4
    assert result["metrics"]["n_tb"] == 2
    assert json.loads(token.read_text(encoding="utf-8"))["consumed"] is True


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
