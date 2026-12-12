import json

import pytest

from p3_det import decisions as d


def test_result_recording_refuses_conflicting_older_results(tmp_path, monkeypatch):
    path = tmp_path / "decision.json"
    doc = d.new_decision("D16", "test", "current rule", [512, 640], ["development"])
    path.write_text(json.dumps(doc))
    before = path.read_bytes()
    commits = [d.Commit("old", "old", "legacy locked scaffold", "older rule", True, True),
               d.Commit("new", "new", "current preregistration", "current rule", False, False)]
    monkeypatch.setattr(d, "history", lambda p: commits)
    with pytest.raises(d.Refused, match="history conflicts"):
        d.load_for_result(path, "current rule")
    assert path.read_bytes() == before


@pytest.mark.parametrize("rel", d.STAGE2_LEGACY_RULES)
def test_stage2_registration_preserves_legacy_history_and_checks_the_new_rule(tmp_path, monkeypatch, rel):
    path = tmp_path / rel
    legacy_result = d.Commit("scaffold", "old", "unverified result", "scaffold rule", True, True)
    legacy_rule = d.Commit(d.STAGE2_LEGACY_RULES[rel], "old", "D08/D09", "old rule", False, False)
    new_rule = d.Commit("registered", "new", "D24 registration", "D24 rule", False, False)
    active = []
    monkeypatch.setattr(d, "_rel_in_repo", lambda _: (tmp_path, rel))

    def history(_, *, since=None):
        if since is None:
            return [legacy_result, legacy_rule, *active]
        assert since == d.STAGE2_HISTORY_BOUNDARY
        return active

    monkeypatch.setattr(d, "history", history)
    assert not d.verify_order(path)[0]
    active.append(new_rule)
    valid, report = d.verify_order(path)
    assert valid and report.count("[legacy]") == 2
    assert d.criterion_commit(path, "old rule") is None
    assert d.criterion_commit(path, "D24 rule") == new_rule.sha

    active.append(d.Commit("drift", "later", "rule changed", "different rule", True, True))
    assert not d.verify_order(path)[0]


def test_final_training_and_preflight_require_a_detector_protocol(tmp_path, monkeypatch, capsys):
    from p3_det.train import run as training
    from p3_ops import preflight

    decision_dir = tmp_path / "decisions"
    decision_dir.mkdir()
    decision = {"locked": True, "value": {"clahe": False}, "git_sha": "c0ffee1",
                "reviewed_by": "p4", "locked_at": "2026-11-19", "evidence": ["result.csv"]}
    path = decision_dir / "p2_clahe.json"
    path.write_text(json.dumps(decision))
    assert "placeholder git_sha" in d.reviewed_lock_problem(path)
    path.write_text(json.dumps({**decision, "git_sha": "a" * 40}))
    assert d.reviewed_lock_problem(path) is None
    (decision_dir / "p2_crop_margin.json").write_text(
        json.dumps({**decision, "git_sha": "b" * 40, "value": {"margin": 0.10}}))

    from p3_det import setup

    def no_checkout(_):
        raise RuntimeError("fixture has no D-FINE checkout")

    monkeypatch.setattr(setup, "setup", no_checkout)
    checks = {c["check"]: c for c in preflight.inspect(tmp_path, check_cuda=False, stage="training")}
    assert not checks["D24 review and history"]["ready"]
    assert not checks["P1 release index"]["ready"]
    study = {c["check"]: c for c in preflight.inspect(tmp_path, check_cuda=False, stage="study")}
    assert not study["D21 bootstrap"]["ready"]
    assert "D24 review and history" not in study

    from p3_det.data.config import RELEASE_INDEX

    index = tmp_path / RELEASE_INDEX
    index.parent.mkdir(parents=True)
    index.write_text('{"format": "tbx11k_release_v1", "files": {}}')
    monkeypatch.setenv("TB_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("TB_DECISIONS_DIR", str(decision_dir))
    monkeypatch.delenv("TB_P1_RELEASE_INDEX", raising=False)
    monkeypatch.delenv("TB_MOCK", raising=False)
    with pytest.raises(SystemExit) as exc:
        training.main(["--config", "dfine_512.yaml"])
    assert exc.value.code == 2
    assert "Final training requires locked D24" in capsys.readouterr().err
