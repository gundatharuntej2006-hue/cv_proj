"""P4-13: challenge packaging needs every score, a P4 token and at most one submission."""

import json

import pandas as pd
import pytest

from p4_eval.challenge import (ChallengeSubmissionError, cohort_counts,
                               format_challenge_submission, generate_table_12_8_challenge,
                               log_challenge_submission)
from tbcore.validators import validate_c18_tables
from tests.gate_tokens import write_gate_token


def scores(n=4, **override):
    df = pd.DataFrame({"image_id": [f"syn_ch_{i}" for i in range(n)],
                       "p_tb_raw": [0.1 + 0.2 * i for i in range(n)]})
    for k, v in override.items():
        df[k] = v
    return df


def token(dir_):
    write_gate_token(dir_, "challenge_test")
    return dir_


def test_one_submission_with_token_then_refused(tmp_path):
    gate_dir = token(tmp_path / "gate")
    path, sha = format_challenge_submission(scores(), out_dir=tmp_path / "ch", gate_token_dir=gate_dir)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert [r["prob_active_tb"] for r in data["classification"]] == pytest.approx([0.1, 0.3, 0.5, 0.7])
    assert len(data["git_sha"]) == 40
    assert (gate_dir / "token_challenge_test.json.consumed").exists()
    ledger = (tmp_path / "ch/submission_ledger.jsonl").read_text().splitlines()
    assert json.loads(ledger[0])["sha256"] == sha
    token(gate_dir)  # even a fresh token cannot buy a second submission
    with pytest.raises(ChallengeSubmissionError, match="exactly one submission"):
        format_challenge_submission(scores(), out_dir=tmp_path / "ch", gate_token_dir=gate_dir)

    log = tmp_path / "log.md"
    log_challenge_submission(path, sha, {"AP_50": 0.5}, log_file=log)
    assert sha in log.read_text(encoding="utf-8")
    with pytest.raises(ChallengeSubmissionError, match="does not match"):
        log_challenge_submission(path, "0" * 64, {"AP_50": 0.5}, log_file=log)


def test_crash_after_the_file_before_the_ledger_still_refuses_a_second_submission(tmp_path):
    # A crash between os.replace and the ledger append leaves the file without a ledger line.
    ch = tmp_path / "ch"
    ch.mkdir()
    (ch / "submission_tbx11k_v1.json").write_text("{}", encoding="utf-8")
    gate_dir = token(tmp_path / "gate")
    with pytest.raises(ChallengeSubmissionError, match="exactly one submission"):
        format_challenge_submission(scores(), out_dir=ch, gate_token_dir=gate_dir)
    assert not (gate_dir / "token_challenge_test.json.consumed").exists()


def test_two_ledger_entries_do_not_unlock_the_labels(tmp_path):
    cohort = tmp_path / "cohort.csv"
    pd.DataFrame({"image_id": ["a", "b"], "tb_label": [1, 0]}).to_csv(cohort, index=False)
    ch = tmp_path / "ch"
    format_challenge_submission(scores(), out_dir=ch, gate_token_dir=token(tmp_path / "gate"))
    ledger = ch / "submission_ledger.jsonl"
    ledger.write_text(ledger.read_text(encoding="utf-8") * 2, encoding="utf-8")
    with pytest.raises(ChallengeSubmissionError, match="exactly one ledger entry"):
        cohort_counts(cohort, submission_dir=ch)


def test_no_token_no_submission(tmp_path):
    with pytest.raises(ChallengeSubmissionError, match="P4 gate refused"):
        format_challenge_submission(scores(), out_dir=tmp_path / "ch", gate_token_dir=tmp_path / "gate")
    assert not (tmp_path / "ch/submission_tbx11k_v1.json").exists()
    assert not (tmp_path / "ch/submission_ledger.jsonl").exists()


@pytest.mark.parametrize("df,needle", [
    (scores().drop(columns=["p_tb_raw"]), "no p_tb_raw"),
    (scores(p_tb_raw=[0.1, None, 0.3, 0.4]), "missing or out-of-range"),
    (scores(p_tb_raw=[0.1, 1.2, 0.3, 0.4]), "missing or out-of-range"),
    (scores(image_id=["a", "a", "b", "c"]), "duplicate image_id"),
    (scores(n=0), "no challenge scores"),
])
def test_missing_or_bad_scores_are_refused_before_the_token(tmp_path, df, needle):
    gate_dir = token(tmp_path / "gate")
    with pytest.raises(ChallengeSubmissionError, match=needle):
        format_challenge_submission(df, out_dir=tmp_path / "ch", gate_token_dir=gate_dir)
    assert not (gate_dir / "token_challenge_test.json.consumed").exists()


def test_table_counts_come_from_the_cohort_file(tmp_path):
    cohort = tmp_path / "cohort.csv"
    pd.DataFrame({"image_id": ["a", "b", "c", "d", "e"],
                  "split": ["challenge_test"] * 4 + ["calibration"],
                  "tb_label": [1, 0, 0, 0, 1]}).to_csv(cohort, index=False)
    ch = tmp_path / "ch"
    format_challenge_submission(scores(), out_dir=ch, gate_token_dir=token(tmp_path / "gate"))
    assert cohort_counts(cohort, submission_dir=ch) == (1, 3)
    df = generate_table_12_8_challenge({"AP_50": 0.4}, cohort, "model_x", out_dir=tmp_path,
                                       submission_dir=ch)
    assert df.loc[0, "n_tb"] == 1 and df.loc[0, "n_non_tb"] == 3 and df.loc[0, "model_id"] == "model_x"
    validate_c18_tables(tmp_path / "t12_8_challenge.csv")

    pd.DataFrame({"image_id": ["a", "b"], "tb_label": [1, None]}).to_csv(cohort, index=False)
    with pytest.raises(ValueError, match="cannot be derived"):
        generate_table_12_8_challenge({"AP_50": 0.4}, cohort, "model_x", out_dir=tmp_path,
                                      submission_dir=ch)


def test_numpy_scalars_in_boxes_are_written(tmp_path):
    np = pytest.importorskip("numpy")
    gate_dir = token(tmp_path / "gate")
    boxes = {"images": [{"image_id": "syn_ch_0",
                         "boxes": [[np.float32(1.5), np.float32(2.0), np.int64(10), np.float64(12.25)]],
                         "scores": np.array([0.75], dtype=np.float32)}]}
    path, _ = format_challenge_submission(scores(), df_det_boxes=boxes, out_dir=tmp_path / "ch",
                                          gate_token_dir=gate_dir)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["detection_boxes"][0]["boxes"] == [[1.5, 2.0, 10, 12.25]]
    assert data["detection_boxes"][0]["scores"] == [0.75]
    assert (gate_dir / "token_challenge_test.json.consumed").exists()


def test_failed_serialisation_does_not_spend_the_token(tmp_path):
    gate_dir = token(tmp_path / "gate")
    bad = {"images": [{"image_id": "syn_ch_0", "boxes": [[object()]]}]}
    with pytest.raises((TypeError, ChallengeSubmissionError)):
        format_challenge_submission(scores(), df_det_boxes=bad, out_dir=tmp_path / "ch",
                                    gate_token_dir=gate_dir)
    assert not (gate_dir / "token_challenge_test.json.consumed").exists()
    assert not (tmp_path / "ch/submission_tbx11k_v1.json").exists()
    assert list((tmp_path / "ch").glob("*.tmp")) == []
    # the unspent token still buys the one submission
    path, _ = format_challenge_submission(scores(), out_dir=tmp_path / "ch", gate_token_dir=gate_dir)
    assert path.exists()


@pytest.mark.parametrize("value", ["nan", "inf", "-inf"])
def test_nan_or_infinity_in_boxes_does_not_spend_the_token(tmp_path, value):
    np = pytest.importorskip("numpy")
    gate_dir = token(tmp_path / "gate")
    bad = {"images": [{"image_id": "syn_ch_0", "boxes": [[np.float32(value), 2.0, 10.0, 12.0]],
                       "scores": np.array([0.75], dtype=np.float32)}]}
    with pytest.raises(ChallengeSubmissionError, match="NaN or Infinity"):
        format_challenge_submission(scores(), df_det_boxes=bad, out_dir=tmp_path / "ch", gate_token_dir=gate_dir)
    assert not (gate_dir / "token_challenge_test.json.consumed").exists()
    assert json.loads((gate_dir / "token_challenge_test.json").read_text(encoding="utf-8"))["consumed"] is False
    assert list((tmp_path / "ch").iterdir()) == []


def test_refused_token_leaves_no_temp_file(tmp_path):
    with pytest.raises(ChallengeSubmissionError, match="P4 gate refused"):
        format_challenge_submission(scores(), out_dir=tmp_path / "ch", gate_token_dir=tmp_path / "gate")
    assert list((tmp_path / "ch").iterdir()) == []


@pytest.mark.parametrize("probs", [{"healthy": 1.4, "sick_non_tb": 0.1},
                                   {"healthy": 0.5, "sick_non_tb": -0.2},
                                   {"healthy": float("nan"), "sick_non_tb": 0.1}])
def test_invalid_three_class_probability_does_not_spend_the_token(tmp_path, probs):
    gate_dir = token(tmp_path / "gate")
    df = scores()
    df["three_class"] = [probs] + [None] * (len(df) - 1)
    with pytest.raises(ChallengeSubmissionError, match="three_class"):
        format_challenge_submission(df, out_dir=tmp_path / "ch", gate_token_dir=gate_dir)
    assert not (gate_dir / "token_challenge_test.json.consumed").exists()
    assert list((tmp_path / "ch").iterdir()) == []


def test_cohort_counts_refused_before_the_submission(tmp_path):
    cohort = tmp_path / "cohort.csv"
    pd.DataFrame({"image_id": ["a", "b"], "split": ["challenge_test"] * 2,
                  "tb_label": [1, 0]}).to_csv(cohort, index=False)
    ch = tmp_path / "ch"
    with pytest.raises(ChallengeSubmissionError, match="no recorded submission"):
        cohort_counts(cohort, submission_dir=ch)
    with pytest.raises(ChallengeSubmissionError, match="no recorded submission"):
        generate_table_12_8_challenge({"AP_50": 0.4}, cohort, "m", out_dir=tmp_path / "t",
                                      submission_dir=ch)
    assert not (tmp_path / "t/t12_8_challenge.csv").exists()

    path, _ = format_challenge_submission(scores(), out_dir=ch, gate_token_dir=token(tmp_path / "gate"))
    assert cohort_counts(cohort, submission_dir=ch) == (1, 1)
    path.write_text("{}", encoding="utf-8")  # a file that no longer matches the ledger
    with pytest.raises(ChallengeSubmissionError, match="does not match"):
        cohort_counts(cohort, submission_dir=ch)


# --------------------------------------------------------------------------- crash after the claim
def _break_replace(monkeypatch):
    import os
    from p4_eval import challenge as ch_mod
    real = os.replace

    def boom(src, dst, *a, **k):
        if str(dst).endswith("submission_tbx11k_v1.json"):
            raise OSError("disk full")
        return real(src, dst, *a, **k)
    monkeypatch.setattr(ch_mod.os, "replace", boom)
    return real


def _claims(gate_dir):
    return sorted(p.name for p in gate_dir.iterdir() if p.name.endswith(".consumed"))


def test_failed_move_after_the_claim_keeps_the_paid_file_and_a_rerun_finishes_it(tmp_path, monkeypatch):
    from p4_eval import challenge as ch_mod
    gate_dir, ch = token(tmp_path / "gate"), tmp_path / "ch"
    real = _break_replace(monkeypatch)
    with pytest.raises(OSError, match="disk full"):
        format_challenge_submission(scores(), out_dir=ch, gate_token_dir=gate_dir)
    assert _claims(gate_dir) == ["token_challenge_test.json.consumed"]
    assert [p.name for p in ch.iterdir()] == [".submission_tbx11k_v1.json.tmp"]   # deterministic, kept
    monkeypatch.setattr(ch_mod.os, "replace", real)

    calls = []
    import tbcore.guard as guard
    monkeypatch.setattr(ch_mod, "check_split_access", lambda *a, **k: calls.append(k) or guard.check_split_access(*a, **k))
    path, sha = format_challenge_submission(scores(), out_dir=ch, gate_token_dir=gate_dir)
    assert calls == []                                    # the rerun claims nothing
    assert sorted(p.name for p in ch.iterdir()) == ["submission_ledger.jsonl", "submission_tbx11k_v1.json"]
    ledger = [json.loads(line) for line in (ch / "submission_ledger.jsonl").read_text().splitlines()]
    assert len(ledger) == 1 and ledger[0]["sha256"] == sha and ledger[0]["n_images"] == 4
    assert [r["prob_active_tb"] for r in json.loads(path.read_text())["classification"]] == pytest.approx(
        [0.1, 0.3, 0.5, 0.7])
    token(gate_dir)                                       # a third run, even with a fresh token, is refused
    with pytest.raises(ChallengeSubmissionError, match="exactly one submission"):
        format_challenge_submission(scores(), out_dir=ch, gate_token_dir=gate_dir)


def test_a_rerun_with_different_scores_cannot_replace_the_paid_pending_file(tmp_path, monkeypatch):
    from p4_eval import challenge as ch_mod
    from p4_eval.challenge import finish_pending_submission
    gate_dir, ch = token(tmp_path / "gate"), tmp_path / "ch"
    real = _break_replace(monkeypatch)
    with pytest.raises(OSError):
        format_challenge_submission(scores(), out_dir=ch, gate_token_dir=gate_dir)
    monkeypatch.setattr(ch_mod.os, "replace", real)
    paid = (ch / ".submission_tbx11k_v1.json.tmp").read_bytes()
    with pytest.raises(ChallengeSubmissionError, match="finish_pending_submission"):
        format_challenge_submission(scores(p_tb_raw=[0.9, 0.9, 0.9, 0.9]), out_dir=ch, gate_token_dir=gate_dir)
    assert (ch / ".submission_tbx11k_v1.json.tmp").read_bytes() == paid
    path, sha = finish_pending_submission(out_dir=ch, gate_token_dir=gate_dir)
    assert path.read_bytes() == paid
    with pytest.raises(ChallengeSubmissionError, match="already recorded"):
        finish_pending_submission(out_dir=ch, gate_token_dir=gate_dir)


def test_crash_between_the_move_and_the_ledger_is_finished_without_a_second_claim(tmp_path, monkeypatch):
    from p4_eval import challenge as ch_mod
    from p4_eval.challenge import finish_pending_submission
    gate_dir, ch = token(tmp_path / "gate"), tmp_path / "ch"
    real_append = ch_mod._append_ledger

    def die(*a, **k):
        raise KeyboardInterrupt
    monkeypatch.setattr(ch_mod, "_append_ledger", die)
    with pytest.raises(KeyboardInterrupt):
        format_challenge_submission(scores(), out_dir=ch, gate_token_dir=gate_dir)
    monkeypatch.setattr(ch_mod, "_append_ledger", real_append)
    assert not (ch / "submission_ledger.jsonl").exists()
    path, sha = finish_pending_submission(out_dir=ch, gate_token_dir=gate_dir)
    assert [json.loads(line)["sha256"] for line in (ch / "submission_ledger.jsonl").read_text().splitlines()] == [sha]
    assert _claims(gate_dir) == ["token_challenge_test.json.consumed"]


def test_finish_refuses_when_the_token_is_unspent_or_nothing_is_pending(tmp_path):
    from p4_eval.challenge import finish_pending_submission
    gate_dir, ch = token(tmp_path / "gate"), tmp_path / "ch"
    ch.mkdir()
    (ch / ".submission_tbx11k_v1.json.tmp").write_text("{}", encoding="utf-8")   # written, never paid for
    with pytest.raises(ChallengeSubmissionError, match="not spent"):
        finish_pending_submission(out_dir=ch, gate_token_dir=gate_dir)
    assert not (ch / "submission_tbx11k_v1.json").exists()
    # an unpaid temp file left by a crash before the claim is simply rewritten by the next run
    path, _ = format_challenge_submission(scores(), out_dir=ch, gate_token_dir=gate_dir)
    assert len(json.loads(path.read_text())["classification"]) == 4
    gate2, ch2 = token(tmp_path / "gate2"), tmp_path / "ch2"
    (gate2 / "token_challenge_test.json.consumed").write_text("x", encoding="utf-8")
    with pytest.raises(ChallengeSubmissionError, match="no pending"):
        finish_pending_submission(out_dir=ch2, gate_token_dir=gate2)


def test_refused_claim_on_an_already_spent_token_keeps_no_temp_file(tmp_path):
    # The temp file is kept only when this run spent the token; otherwise a rerun would "finish" an unpaid file.
    gate_dir, ch = token(tmp_path / "gate"), tmp_path / "ch"
    (gate_dir / "token_challenge_test.json.consumed").write_text("x", encoding="utf-8")
    with pytest.raises(ChallengeSubmissionError, match="P4 gate refused"):
        format_challenge_submission(scores(), out_dir=ch, gate_token_dir=gate_dir)
    assert list(ch.iterdir()) == []


def test_the_ledger_append_is_synced(tmp_path, monkeypatch):
    from p4_eval import challenge as ch_mod
    synced = []
    real = ch_mod.os.fsync
    monkeypatch.setattr(ch_mod.os, "fsync", lambda fd: synced.append(fd) or real(fd))
    format_challenge_submission(scores(), out_dir=tmp_path / "ch", gate_token_dir=token(tmp_path / "gate"))
    assert len(synced) == 3              # the temp file, the consumed token (guard) and the ledger row


def test_a_hand_written_challenge_token_is_refused_and_writes_nothing(tmp_path):
    gate_dir, ch = tmp_path / "gate", tmp_path / "ch"
    gate_dir.mkdir()
    (gate_dir / "token_challenge_test.json").write_text(json.dumps(
        {"token_id": "tok", "split": "challenge_test", "consumed": False, "consumed_at": None}),
        encoding="utf-8")
    with pytest.raises(ChallengeSubmissionError, match="P4 gate refused"):
        format_challenge_submission(scores(), out_dir=ch, gate_token_dir=gate_dir)
    assert list(ch.iterdir()) == []
    assert not (gate_dir / "token_challenge_test.json.consumed").exists()


def test_a_hand_written_spent_token_cannot_finish_an_unpaid_file(tmp_path):
    """finish_pending_submission records a file only when the gate-issued token was spent."""
    from p4_eval.challenge import finish_pending_submission
    gate_dir, ch = tmp_path / "gate", tmp_path / "ch"
    gate_dir.mkdir()
    ch.mkdir()
    (gate_dir / "token_challenge_test.json").write_text(json.dumps(
        {"token_id": "tok", "split": "challenge_test", "consumed": True}), encoding="utf-8")
    (gate_dir / "token_challenge_test.json.consumed").write_text("x", encoding="utf-8")
    (ch / ".submission_tbx11k_v1.json.tmp").write_text("{}", encoding="utf-8")
    with pytest.raises(ChallengeSubmissionError, match="not spent"):
        finish_pending_submission(out_dir=ch, gate_token_dir=gate_dir)
    assert not (ch / "submission_tbx11k_v1.json").exists()
    assert not (ch / "submission_ledger.jsonl").exists()
