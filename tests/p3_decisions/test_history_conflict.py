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
    new_rule = d.Commit(d.STAGE2_RULE, "new", "35 epochs", "35-epoch rule", False, False)
    active = []
    monkeypatch.setattr(d, "_rel_in_repo", lambda _: (tmp_path, rel))

    def history(_, *, since=None):
        if since is None:
            return [legacy_result, legacy_rule, *active]
        assert since == "9f05682ff20c50c5bede0d60adf69e85fc3e863d"
        return active

    monkeypatch.setattr(d, "history", history)
    assert not d.verify_order(path)[0]
    active.append(d.Commit("later", "new", "replacement", "35-epoch rule", False, False))
    assert not d.verify_order(path)[0]
    active[:] = [new_rule]
    valid, report = d.verify_order(path)
    assert valid and report.count("[legacy]") == 2
    assert d.criterion_commit(path, "old rule") is None
    assert d.criterion_commit(path, "35-epoch rule") == new_rule.sha

    active.append(d.Commit("drift", "later", "rule changed", "different rule", True, True))
    assert not d.verify_order(path)[0]


def test_d18_boundary_is_exclusive_and_does_not_apply_to_d19(tmp_path, monkeypatch):
    path = tmp_path / "decisions/p3_det_conf_threshold.json"
    monkeypatch.setattr(d, "REPO", tmp_path)
    old = d.Commit("old", "old", "scaffold", "old", True, True)
    rule = d.Commit("b9585216a9d311e42915922be345d0655c845a39", "", "", "rule", False, False)
    result = d.Commit("result", "", "", "rule", True, False)
    active = [rule, result]
    monkeypatch.setattr(d, "_rel_in_repo", lambda p: (tmp_path, p.relative_to(tmp_path).as_posix()))

    def history(p, *, since=None):
        if since is None:
            return [old, *active]
        if p.name == "p3_gradcam_config.json":
            assert since == "67ec4351688e38a98ed5fc49742ba406704b6e07"
            return []
        assert p == path and since == "e7ba134e13f2e233d70f758a5e6288045f38499f"
        return active

    monkeypatch.setattr(d, "history", history)
    valid, report = d.verify_order(path)
    assert valid and report.count("[legacy]") == 1
    assert d.criterion_commit(path, "rule") == rule.sha
    assert not d.verify_order(path.with_name("p3_gradcam_config.json"))[0]
    for invalid in ([], [result], [old, rule], [rule, old],
                    [rule, d.Commit("later", "", "", None, False, False)]):
        active[:] = invalid
        assert not d.verify_order(path)[0]


def test_legacy_writer_cannot_replace_the_registered_regional_rule():
    from p3_xai import sanity

    with pytest.raises(d.Refused, match="Legacy CLS writer"):
        sanity.write_d19({}, object(), None, dry_run=True)


def test_d19_registration_requires_the_reviewed_rule_after_its_own_boundary(tmp_path, monkeypatch):
    path = tmp_path / "decisions/p3_gradcam_config.json"
    monkeypatch.setattr(d, "REPO", tmp_path)
    monkeypatch.setattr(d, "_rel_in_repo", lambda p: (tmp_path, p.relative_to(tmp_path).as_posix()))
    legacy = d.Commit("old", "", "", "CLS", True, True)
    rule = d.Commit("f4d019b76b78fec8313058018515637b487918bc", "", "", "regional", False, False)
    result = d.Commit("later", "", "", "regional", True, False)
    active = [rule]

    def history(p, *, since=None):
        if since is None:
            return [legacy, *active]
        assert p == path and since == "67ec4351688e38a98ed5fc49742ba406704b6e07"
        return active

    monkeypatch.setattr(d, "history", history)
    assert d.verify_order(path)[0]
    assert d.criterion_commit(path, "regional") == rule.sha
    assert d.criterion_commit(path, "CLS") is None
    active.append(result)
    assert d.verify_order(path)[0]
    for invalid in ([], [result], [legacy, rule], [rule, legacy],
                    [rule, d.Commit("later", "", "", None, False, False)]):
        active[:] = invalid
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
    assert "invalid git_sha" in d.reviewed_lock_problem(path)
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


@pytest.mark.parametrize("decision_id", ["D16", "D17"])
def test_stage2_lock_cites_review_only_for_approved_commit(decision_id):
    doc = {"decision_id": decision_id, "value": {"criterion_commit": "other"}, "evidence": ["run"]}
    d.cite_stage2_review(doc)
    assert doc["evidence"] == ["run"] and "reviewed_by" not in doc
    doc["value"]["criterion_commit"] = d.STAGE2_RULE
    runs = [{"input_size": size, "r7_approval_ref": ref, "repo_git_sha": d.STAGE2_RULE,
             "config": {"schedule": {"epochs": 35}}} for size, ref in [(512, "30cb80f885844d9262dc776a2d659aa45ed6059e"), (640, "e885465")]]
    with pytest.raises(d.Refused):
        d.cite_stage2_review(doc, runs[1])
    d.cite_stage2_review(doc, *runs[:2 if decision_id == "D16" else 1])
    assert doc["reviewed_by"] == "p4"
    assert doc["evidence"] == ["run", "docs/team_decisions_2026-12-11.md", "docs/p3_stage2_review.md",
                              "artifacts/p3/det/stage2_handoff.json"]
