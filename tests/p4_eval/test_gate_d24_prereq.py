"""Gate: D24 registry rules, D14 hashes, empty data_used, sealed-run prerequisites, token writing.

Synthetic fixtures only (gate_fixtures.py); isolated token and audit paths.
"""

import copy
import json
import os
import sys
from pathlib import Path

import jsonschema
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gate_fixtures import (SYN_HEX64, exclusions_record, record, write_decisions,  # noqa: E402
                           write_exclusions, write_prereqs)

from p4_eval import gate  # noqa: E402
from p4_eval.gate import GateValidationError, check_all_decisions, issue_token  # noqa: E402
from tbcore.version import compute_decisions_hash  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SCHEMAS = [ROOT / "contracts/decision.schema.json", ROOT / "contracts/schemas/c16_decision.schema.json"]


def schema():
    return json.loads(SCHEMAS[1].read_text(encoding="utf-8"))


@pytest.fixture(autouse=True)
def no_tracked_audit(monkeypatch, tmp_path):
    """Any write through resolve_path (the tracked audit) lands in tmp and is recorded.

    Autouse: a test expecting a refusal must never write docs/p4_gate_audit.md if the refusal
    regresses and a token is issued."""
    calls = []

    def fake(rel):
        calls.append(str(rel))
        return tmp_path / "tracked" / Path(rel).name
    monkeypatch.setattr(gate, "resolve_path", fake)
    return calls


# --------------------------------------------------------------------------- decisions
def test_complete_synthetic_set_passes_with_24_decisions(tmp_path):
    decs = check_all_decisions(write_decisions(tmp_path))
    assert sorted(decs) == [f"D{i:02d}" for i in range(1, 25)]


def test_missing_d24_is_refused(tmp_path):
    with pytest.raises(GateValidationError, match="Missing decision files for: D24"):
        check_all_decisions(write_decisions(tmp_path, {"D24": None}))


def test_unlocked_d24_is_refused(tmp_path):
    d24 = record("D24")
    d24.update(locked=False, locked_at=None)
    with pytest.raises(GateValidationError, match=r"D24 \(d24.json\) is not locked"):
        check_all_decisions(write_decisions(tmp_path, {"D24": d24}))


def test_duplicate_d24_is_refused(tmp_path):
    dec = write_decisions(tmp_path)
    (dec / "d24_copy.json").write_text(json.dumps(record("D24")), encoding="utf-8")
    with pytest.raises(GateValidationError, match="D24: duplicate records"):
        check_all_decisions(dec)


MALFORMED_D24 = {
    "no protocol commit": (lambda v: v.pop("protocol_commit"), "protocol_commit"),
    "short protocol commit": (lambda v: v.update(protocol_commit="c0ffee1"), "protocol_commit"),
    "baseline dropped": (lambda v: v.update(approved_arms=[{"view": "lung", "margin": 0.1, "clahe": False}]),
                         "baseline"),
    "margin on full view": (lambda v: v.update(view="full", margin=0.1), "margin"),
    "placeholder digest": (lambda v: v.update(input_digests={"c01": "3b9c81f0a41d9e21"}), "input_digests"),
    "no d21 settings": (lambda v: v.update(d21_settings={}), "d21_settings"),
    "wrong evidence split": (lambda v: v.update(evidence_split="calibration"), "evidence_split"),
    "no runtime evidence": (lambda v: v.update(runtime_interface_evidence=[]), "runtime_interface_evidence"),
}


@pytest.mark.parametrize("case", sorted(MALFORMED_D24))
def test_malformed_d24_is_refused_by_gate_and_both_schemas(tmp_path, case):
    mutate, needle = MALFORMED_D24[case]
    d24 = record("D24")
    mutate(d24["value"])
    with pytest.raises(GateValidationError, match=needle):
        check_all_decisions(write_decisions(tmp_path, {"D24": d24}))
    for path in SCHEMAS:
        with pytest.raises(jsonschema.ValidationError):
            jsonschema.validate(d24, json.loads(path.read_text(encoding="utf-8")))


def test_selected_arm_outside_approved_arms_is_refused(tmp_path):
    d24 = record("D24")
    d24["value"].update(view="lung", margin=0.10, clahe=True)
    with pytest.raises(GateValidationError, match="not one of value.approved_arms"):
        check_all_decisions(write_decisions(tmp_path, {"D24": d24}))


def test_d24_artifacts_must_be_cited_as_evidence(tmp_path):
    d24 = record("D24")
    d24["evidence"] = ["evidence.txt"]
    with pytest.raises(GateValidationError, match="must also be listed in evidence"):
        check_all_decisions(write_decisions(tmp_path, {"D24": d24}))


@pytest.mark.parametrize("key, wrong", [("bootstrap_replicates", 1000), ("master_seed", 0),
                                        ("analysis_id", "other_analysis")])
def test_d24_d21_settings_must_match_the_locked_d21(tmp_path, key, wrong):
    d24 = record("D24")
    d24["value"]["d21_settings"][key] = wrong
    with pytest.raises(GateValidationError, match=rf"d21_settings\.{key} is .* but D21 value"):
        check_all_decisions(write_decisions(tmp_path, {"D24": d24}))


def test_the_real_d21_value_is_what_the_d24_cross_check_reads(tmp_path):
    d21 = json.loads((ROOT / "decisions/p4_analysis_plan.json").read_text(encoding="utf-8"))
    d24 = record("D24")
    d24["value"]["d21_settings"] = {"bootstrap_replicates": 2000, "master_seed": 42,
                                    "analysis_id": "p3_detector_preprocessing_v1"}
    overrides = {"D21": dict(record("D21"), value=d21["value"]), "D24": d24}
    assert "D24" in check_all_decisions(write_decisions(tmp_path, overrides))


def test_schema_copies_are_identical_and_accept_the_complete_d24_and_the_current_draft():
    assert SCHEMAS[0].read_bytes() == SCHEMAS[1].read_bytes()
    jsonschema.validate(record("D24"), schema())
    draft = json.loads((ROOT / "decisions/p3_detector_preprocessing.json").read_text(encoding="utf-8"))
    jsonschema.validate(draft, schema())  # unlocked drafts stay valid; the gate refuses them
    bad = dict(record("D01"), decision_id="D25")
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(bad, schema())


def test_changing_the_approved_d24_record_changes_the_decisions_digest(tmp_path):
    dec = write_decisions(tmp_path)
    before = compute_decisions_hash(dec)
    d24 = record("D24")
    d24["value"]["p1_release"] = "synthetic-release-2"
    (dec / "d24.json").write_text(json.dumps(d24), encoding="utf-8")
    after = compute_decisions_hash(dec)
    assert before != after and len(after) == len("sha256:") + 64


def test_empty_data_used_is_refused(tmp_path):
    d03 = record("D03")
    d03["data_used"] = []
    with pytest.raises(GateValidationError, match=r"D03 \(d03.json\) has empty data_used"):
        check_all_decisions(write_decisions(tmp_path, {"D03": d03}))


@pytest.mark.parametrize("case", [
    "full-image", "selected crop", "approved crop", "unlocked D24", "missing D24",
    "mixed data use", "fabricated ranges", "missing reason", "wrong status",
])
def test_d03_unused_requires_explicit_record_and_locked_no_crop_d24(tmp_path, case):
    d03 = record("D03")
    d03.update(data_used=["none"], value={
        "status": "not_used_in_v1", "ranges": None, "reason": "v1 uses full images",
    })
    d24 = record("D24")
    baseline, crop = d24["value"]["approved_arms"]
    if case != "selected crop":
        d24["value"].update(baseline, approved_arms=[baseline, {**baseline, "clahe": True}])
    if case == "approved crop":
        d24["value"]["approved_arms"].append(crop)
    if case == "unlocked D24":
        d24["locked"] = False
    if case == "mixed data use":
        d03["data_used"].append("development")
    if case == "fabricated ranges":
        d03["value"]["ranges"] = {"area": [0.1, 0.9]}
    if case == "missing reason":
        del d03["value"]["reason"]
    if case == "wrong status":
        d03["value"]["status"] = "fitted"

    dec_dir = write_decisions(tmp_path, {"D03": d03, "D24": None if case == "missing D24" else d24})
    if case == "full-image":
        assert check_all_decisions(dec_dir)["D03"].data_used == ["none"]
    else:
        message = "requires a locked D24 with only full-image arms" if case in (
            "selected crop", "approved crop", "unlocked D24", "missing D24",
        ) else "requires data_used"
        with pytest.raises(GateValidationError, match=f"D03 no-crop record {message}"):
            check_all_decisions(dec_dir)


# --------------------------------------------------------------------------- D14 registry
def test_d14_placeholder_hashes_are_invalid(tmp_path):
    d14 = record("D14")
    d14["value"] = {"model_a": "3b9c81f0a41d9e21"}
    with pytest.raises(GateValidationError, match="model_a: placeholder or truncated hash"):
        check_all_decisions(write_decisions(tmp_path, {"D14": d14}))


def test_d14_compares_full_sha256_of_present_model_files(tmp_path):
    import hashlib
    weights = tmp_path / "head.npz"
    weights.write_bytes(b"synthetic weights")
    real = hashlib.sha256(b"synthetic weights").hexdigest()
    registry = {"models": [{"model_id": "model_a", "weight_path": "head.npz", "weight_sha256": real}]}
    (tmp_path / "registry.json").write_text(json.dumps(registry), encoding="utf-8")
    d14 = record("D14")
    d14.update(value={"model_a": real}, evidence=["registry.json"])
    assert "D14" in check_all_decisions(write_decisions(tmp_path, {"D14": d14}))

    weights.write_bytes(b"changed weights")
    with pytest.raises(GateValidationError, match="model_a: model file SHA-256 does not match D14"):
        check_all_decisions(write_decisions(tmp_path, {"D14": d14}))

    d14["value"] = {"model_a": SYN_HEX64}
    with pytest.raises(GateValidationError, match="registry weight_sha256 differs"):
        check_all_decisions(write_decisions(tmp_path, {"D14": d14}))


# --------------------------------------------------------------------------- token issuance
def issue(tmp_path, **kw):
    dec = kw.pop("dec", None) or write_decisions(tmp_path)
    c01, excl, sha = kw.pop("prereqs", None) or write_prereqs(tmp_path)
    args = dict(c01_path=c01, exclusions_path=excl, exclusions_sha256=sha, dec_dir=dec)
    args.update(kw)
    return issue_token("internal_test", out_dir=tmp_path / "tokens", **args)


def test_token_is_issued_atomically_with_prerequisite_hashes(tmp_path, no_tracked_audit):
    tok = issue(tmp_path)
    data = json.loads(tok.read_text(encoding="utf-8"))
    assert data["split"] == "internal_test" and data["consumed"] is False
    assert len(data["git_sha"]) == 40 and data["eligible_denominator"] == 4
    assert len(data["c01_sha256"]) == 64 and len(data["exclusions_sha256"]) == 64
    assert data["decisions_hash"].startswith("sha256:")
    assert sorted(p.name for p in tok.parent.iterdir()) == ["gate_audit.jsonl", tok.name]
    audit = [json.loads(l) for l in (tok.parent / "gate_audit.jsonl").read_text().splitlines()]
    assert audit[0]["token_id"] == data["token_id"]
    assert no_tracked_audit == ["docs/p4_gate_audit.md"]  # the tracked audit is written by default
    with pytest.raises(GateValidationError, match="already exists"):
        issue(tmp_path)

    from tbcore.guard import check_split_access
    assert check_split_access("internal_test", token_dir=tok.parent, consume_token=True)


def test_tracked_audit_is_written_by_default(tmp_path, no_tracked_audit):
    tok = issue(tmp_path)
    assert no_tracked_audit == ["docs/p4_gate_audit.md"]
    tracked = (tmp_path / "tracked/p4_gate_audit.md").read_text()
    assert "Issued token for `internal_test`" in tracked
    assert json.loads(tok.read_text(encoding="utf-8"))["token_id"] in tracked
    assert (tok.parent / "gate_audit.jsonl").exists()  # the untracked JSON-lines copy stays


def test_tracked_audit_has_no_opt_out(tmp_path, no_tracked_audit):
    with pytest.raises(TypeError):
        issue(tmp_path, append_tracked_audit=False)
    with pytest.raises(SystemExit) as e:
        gate.main(["unlock", "internal_test", "--c01", "x", "--exclusions", "y",
                   "--exclusions-sha256", "z", "--no-tracked-audit"])
    assert e.value.code == 2


def test_concurrent_issuance_cannot_replace_a_token(tmp_path, no_tracked_audit, monkeypatch):
    """A second unlock that passed the exists() check before the first wrote must not win."""
    real_dt = gate.datetime
    first = {"split": "internal_test", "token_id": "tok_first", "consumed": False}

    class RacingDatetime:
        @staticmethod
        def now(tz=None):
            tf = tmp_path / "tokens" / "token_internal_test.json"
            tf.write_text(json.dumps(first), encoding="utf-8")  # the other issuer lands first
            return real_dt.now(tz)

    monkeypatch.setattr(gate, "datetime", RacingDatetime)
    with pytest.raises(GateValidationError, match="already exists"):
        issue(tmp_path)
    tf = tmp_path / "tokens" / "token_internal_test.json"
    assert json.loads(tf.read_text(encoding="utf-8")) == first
    assert not (tmp_path / "tokens" / "gate_audit.jsonl").exists()
    assert no_tracked_audit == []
    assert [q.name for q in tf.parent.iterdir()] == [tf.name]  # no temp file left


def test_deleting_a_spent_token_does_not_buy_a_second_one(tmp_path, no_tracked_audit):
    from tbcore.guard import check_split_access
    tok = issue(tmp_path)
    assert check_split_access("internal_test", token_dir=tok.parent, consume_token=True)
    claim = tok.with_name(tok.name + ".consumed")
    tok.unlink()                       # token gone, claim still there
    with pytest.raises(GateValidationError, match="not reissued"):
        issue(tmp_path)
    claim.unlink()                     # both gone; the audit still records the issue
    with pytest.raises(GateValidationError, match="not reissued"):
        issue(tmp_path)
    assert not tok.exists()
    assert len((tok.parent / "gate_audit.jsonl").read_text().splitlines()) == 1


def test_a_gate_issued_token_opens_the_split_once_end_to_end(tmp_path, no_tracked_audit):
    """issue_token -> check_split_access(consume) succeeds; the second use is refused."""
    from tbcore.guard import SealedSplitAccessError, check_split_access
    tok = issue(tmp_path)
    assert check_split_access("internal_test", token_dir=tok.parent, consume_token=False)
    assert check_split_access("internal_test", token_dir=tok.parent, consume_token=True)
    assert json.loads(tok.read_text(encoding="utf-8"))["consumed"] is True
    for consume in (True, False):
        with pytest.raises(SealedSplitAccessError, match="already been consumed"):
            check_split_access("internal_test", token_dir=tok.parent, consume_token=consume)


def test_a_hand_copied_token_beside_a_real_audit_is_refused(tmp_path, no_tracked_audit):
    """A token written by hand next to the gate's audit (same split, other id) does not open it."""
    from tbcore.guard import SealedSplitAccessError, check_split_access
    tok = issue(tmp_path)
    data = json.loads(tok.read_text(encoding="utf-8"))
    data["token_id"] = data["token_id"] + "_copy"
    tok.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(SealedSplitAccessError, match="no line in"):
        check_split_access("internal_test", token_dir=tok.parent, consume_token=True)
    assert not tok.with_name(tok.name + ".consumed").exists()


def test_unreadable_audit_refuses_issue(tmp_path, no_tracked_audit):
    (tmp_path / "tokens").mkdir()
    (tmp_path / "tokens" / "gate_audit.jsonl").write_text("{not json\n", encoding="utf-8")
    with pytest.raises(GateValidationError, match="unreadable"):
        issue(tmp_path)


def test_audit_of_another_split_does_not_block(tmp_path, no_tracked_audit):
    (tmp_path / "tokens").mkdir()
    (tmp_path / "tokens" / "gate_audit.jsonl").write_text(
        json.dumps({"split": "challenge_test", "token_id": "t"}) + "\n", encoding="utf-8")
    assert issue(tmp_path).exists()


def test_token_refused_without_prerequisite_record(tmp_path, no_tracked_audit):
    with pytest.raises(GateValidationError, match="prerequisites not met"):
        issue(tmp_path, exclusions_path=None)
    c01, excl, sha = write_prereqs(tmp_path)
    excl.unlink()
    with pytest.raises(GateValidationError, match="exclusions record not found"):
        issue(tmp_path, prereqs=(c01, excl, sha))
    assert not (tmp_path / "tokens" / "token_internal_test.json").exists()


@pytest.mark.parametrize("change,needle", [
    ({"n_excluded": 1}, "n_excluded"),
    ({"eligible_denominator": 5}, "eligible_denominator"),
    ({"n_split_rows": 7}, "n_split_rows"),
    ({"split": "challenge_test"}, "record is for split"),
    ({"c01_version": "v0"}, "c01_version"),
    ({"frozen_at": "2026-12-01"}, "frozen_at"),
    ({"frozen_at": "2999-01-01T00:00:00Z"}, "future"),
    ({"c01_sha256": "c0ffee1"}, "c01_sha256"),
    ({"viewer_exclusions": [{"image_id": "syn_cal_1", "reason": "r"}],
      "duplicate_exclusions": [], "n_excluded": 1, "eligible_denominator": 5}, "not internal_test rows"),
    ({"viewer_exclusions": [{"image_id": "syn_int_1", "reason": "r"}]}, "more than once"),
    ({"viewer_exclusions": [{"image_id": "syn_int_0"}]}, "viewer_exclusions"),
    ({"duplicate_exclusions": [{"image_id": "syn_int_1", "duplicate_of": "syn_unknown",
                                "reason": "r"}]}, "duplicate_of reference"),
])
def test_invalid_exclusions_record_is_refused_without_printing_ids(tmp_path, change, needle):
    with pytest.raises(GateValidationError, match=needle) as err:
        issue(tmp_path, prereqs=write_prereqs(tmp_path, **change))
    assert "syn_" not in str(err.value)
    assert not (tmp_path / "tokens" / "token_internal_test.json").exists()


def test_record_sha_and_split_sha_must_match(tmp_path):
    c01, excl, sha = write_prereqs(tmp_path)
    with pytest.raises(GateValidationError, match="does not match the recorded value"):
        issue(tmp_path, prereqs=(c01, excl, "0" * 64))
    with pytest.raises(GateValidationError, match="reviewed SHA-256"):
        issue(tmp_path, prereqs=(c01, excl, "c0ffee1"))
    # The C01 file changes after the record was frozen: the split SHA check fails.
    c01.write_text(c01.read_text() + "\n", encoding="utf-8")
    with pytest.raises(GateValidationError, match="split SHA check failed"):
        issue(tmp_path, prereqs=(c01, excl, sha))


def test_splits_without_a_prerequisite_format_are_refused(tmp_path):
    c01, excl, sha = write_prereqs(tmp_path)
    with pytest.raises(GateValidationError, match="no sealed prerequisite format"):
        issue_token("external_test", out_dir=tmp_path / "tokens", c01_path=c01,
                    exclusions_path=excl, exclusions_sha256=sha, dec_dir=write_decisions(tmp_path))


def test_decisions_are_checked_before_prerequisites(tmp_path):
    d01 = record("D01")
    d01["git_sha"] = "c0ffee1"
    with pytest.raises(GateValidationError, match="placeholder git_sha"):
        issue(tmp_path, dec=write_decisions(tmp_path, {"D01": d01}), exclusions_path=None)


def test_cli_prereq_and_unlock(tmp_path, monkeypatch, no_tracked_audit, capsys):
    dec = write_decisions(tmp_path)
    c01, excl, sha = write_prereqs(tmp_path)
    monkeypatch.setattr(gate, "get_decisions_dir", lambda: dec)
    monkeypatch.setattr(gate, "get_repo_root", lambda: tmp_path)
    argv = ["internal_test", "--c01", str(c01), "--exclusions", str(excl), "--exclusions-sha256", sha]
    with pytest.raises(SystemExit) as e:
        gate.main(["prereq"] + argv)
    assert e.value.code == 0 and "eligible denominator 4 of 6" in capsys.readouterr().out
    with pytest.raises(SystemExit) as e:
        gate.main(["unlock"] + argv[:-1] + ["0" * 64])
    assert e.value.code == 1


@pytest.mark.parametrize("field,value,needle", [
    ("locked_at", None, "no locked_at"),
    ("reviewed_by", "", "no reviewer"),
    ("evidence", ["../outside_evidence.txt"], "cites missing evidence"),
])
def test_decision_provenance_refusals(tmp_path, field, value, needle):
    root = tmp_path / "repo"
    root.mkdir()
    (tmp_path / "outside_evidence.txt").write_text("x", encoding="utf-8")  # exists, but outside root
    d05 = record("D05")
    d05[field] = value
    with pytest.raises(GateValidationError, match=needle):
        check_all_decisions(write_decisions(root, {"D05": d05}))


def test_no_token_ever_exists_without_its_audit_lines(tmp_path, no_tracked_audit, monkeypatch):
    """Crash window: the token must be created only after both audit lines are on disk."""
    real = gate._create_json_exclusive
    seen = {}

    def watch(path, data):
        jsonl = path.parent / "gate_audit.jsonl"
        tracked = tmp_path / "tracked" / "p4_gate_audit.md"
        seen["jsonl"] = jsonl.exists() and data["token_id"] in jsonl.read_text(encoding="utf-8")
        seen["tracked"] = tracked.exists() and data["token_id"] in tracked.read_text(encoding="utf-8")
        return real(path, data)
    monkeypatch.setattr(gate, "_create_json_exclusive", watch)
    issue(tmp_path)
    assert seen == {"jsonl": True, "tracked": True}


def test_a_crash_after_the_audit_before_the_token_refuses_a_reissue(tmp_path, no_tracked_audit, monkeypatch):
    def crash(path, data):
        raise KeyboardInterrupt                    # the process dies before the token is created
    monkeypatch.setattr(gate, "_create_json_exclusive", crash)
    # A hard crash (power loss, killed process) runs no handler, so nothing is taken back.
    monkeypatch.setattr(gate, "_remove_audit_line", lambda path, line: None)
    with pytest.raises(KeyboardInterrupt):
        issue(tmp_path)
    monkeypatch.undo()
    monkeypatch.setattr(gate, "resolve_path", lambda rel: tmp_path / "tracked" / Path(rel).name)
    assert not (tmp_path / "tokens" / "token_internal_test.json").exists()
    assert len((tmp_path / "tokens" / "gate_audit.jsonl").read_text().splitlines()) == 1
    with pytest.raises(GateValidationError, match="not reissued"):
        issue(tmp_path)
    assert not (tmp_path / "tokens" / "token_internal_test.json").exists()


def test_a_failed_tracked_audit_creates_no_token(tmp_path, no_tracked_audit, monkeypatch):
    monkeypatch.setattr(gate, "resolve_path", lambda rel: tmp_path / "no_dir_file")
    (tmp_path / "no_dir_file").mkdir()               # opening a directory for append fails
    with pytest.raises(OSError):
        issue(tmp_path)
    assert not (tmp_path / "tokens" / "token_internal_test.json").exists()


def test_a_failed_audit_write_does_not_spend_the_split(tmp_path, monkeypatch):
    """The JSON-lines audit is written before the tracked audit; if the tracked write fails (file
    locked, read-only, Ctrl-C) no token exists, so this run's audit line is taken back and the
    legitimate first run can be retried."""
    blocked = tmp_path / "blocked"
    blocked.mkdir()
    monkeypatch.setattr(gate, "resolve_path", lambda rel: blocked)   # open(dir, "a") raises
    with pytest.raises(OSError):
        issue(tmp_path)
    tokens = tmp_path / "tokens"
    assert not (tokens / "token_internal_test.json").exists()
    assert (tokens / "gate_audit.jsonl").read_bytes() == b""

    tracked = tmp_path / "tracked.md"
    tracked.write_bytes(b"# audit" + os.linesep.encode() + b"- older line" + os.linesep.encode())
    monkeypatch.setattr(gate, "resolve_path", lambda rel: tracked)
    tok = issue(tmp_path)
    assert tok.exists()
    assert tracked.read_bytes().startswith(b"# audit" + os.linesep.encode() + b"- older line")


def test_an_error_after_both_audit_lines_takes_both_back(tmp_path, monkeypatch, no_tracked_audit):
    tracked = tmp_path / "tracked" / "p4_gate_audit.md"
    tracked.parent.mkdir()
    tracked.write_bytes(b"- older line" + os.linesep.encode())
    before = tracked.read_bytes()

    def boom(path, data):
        raise KeyboardInterrupt
    monkeypatch.setattr(gate, "_create_json_exclusive", boom)
    with pytest.raises(KeyboardInterrupt):
        issue(tmp_path)
    assert tracked.read_bytes() == before
    assert (tmp_path / "tokens" / "gate_audit.jsonl").read_bytes() == b""
