"""R4 run_case wiring from the environment: fail closed without config, real providers with it,
and temperature / triage thresholds only from locked decision records (D22, D23)."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from p1_app.view import SCORE_ONLY_HEADLINE, summarise
from p4_pipeline import api
from p4_pipeline.orchestrator import TriagePipelineOrchestrator
from tbcore.enums import CaseStatus
from tbcore.paths import get_decisions_dir


NAMES = ("p4_temperature.json", "p4_triage_thresholds.json")


def lock_record(root, name, **value):
    """Lock one record the way a reviewer would: reviewer, time, 40-hex commit, evidence on disk."""
    path = root / "decisions" / name
    record = json.loads(path.read_text(encoding="utf-8"))
    record.update(locked=True, locked_at="2026-12-12", git_sha="a" * 40, reviewed_by="p3")
    record["value"].update(value)
    for ref in record["evidence"]:
        (root / ref).parent.mkdir(parents=True, exist_ok=True)
        (root / ref).write_text("evidence", encoding="utf-8")
    path.write_text(json.dumps(record), encoding="utf-8")
    return record


@pytest.fixture
def decisions(tmp_path, monkeypatch):
    """Copies of the D22 / D23 records under a temporary repo root; set_lock(True/False) edits them."""
    root = tmp_path / "repo"
    d = root / "decisions"
    d.mkdir(parents=True)
    for name in NAMES:
        (d / name).write_text((get_decisions_dir() / name).read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.setattr(api, "get_decisions_dir", lambda: d)
    monkeypatch.setattr(api, "get_repo_root", lambda: root)

    def set_lock(locked, temperature=None, t_lower=None, t_upper=None):
        if locked:
            lock_record(root, NAMES[0], temperature=temperature)
            lock_record(root, NAMES[1], t_lower=t_lower, t_upper=t_upper)
    set_lock.root = root
    return set_lock


@pytest.fixture
def configured(tmp_path, monkeypatch):
    monkeypatch.delenv("TB_MOCK", raising=False)
    monkeypatch.setenv("TB_P2_BUNDLE_V2", str(tmp_path / "cls_bundle"))
    monkeypatch.setenv("TB_P2_GATE_BUNDLE", str(tmp_path / "gate_bundle"))
    monkeypatch.setenv("TB_P2_GATE_BUNDLE_SHA256", "1" * 64)
    monkeypatch.setenv("TB_P2_GATE_BANK_SHA256", "2" * 64)
    return tmp_path


def fake_case(tmp_path):
    path = tmp_path / "case.png"
    path.write_bytes(b"fixture")
    return path, {
        "r1_module": SimpleNamespace(standardise=lambda _: SimpleNamespace(
            img512=np.full((512, 512), 100, np.uint8), status="OK")),
        "r2_gate_module": SimpleNamespace(gate=lambda _: SimpleNamespace(
            quality_pass=True, gate_pass=True, ood_score=0.1, ood_threshold=0.2)),
        "r2_cls_module": SimpleNamespace(classify=lambda _: SimpleNamespace(
            model_id="fixture-classifier", p_tb_raw=0.65)),
    }


ALL_VARS = {"TB_P2_BUNDLE_V2": "x", "TB_P2_GATE_BUNDLE": "x",
            "TB_P2_GATE_BUNDLE_SHA256": "1" * 64, "TB_P2_GATE_BANK_SHA256": "2" * 64}


@pytest.mark.parametrize("env", [{}, {"TB_MOCK": "1"}, {"TB_P2_BUNDLE_V2": "x"}, {"TB_P2_GATE_BUNDLE": "x"}]
                         + [{k: v for k, v in ALL_VARS.items() if k != gone} for gone in ALL_VARS])
def test_no_config_fails_closed(tmp_path, monkeypatch, env):
    for k in list(ALL_VARS) + ["TB_MOCK"]:
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    assert api.configured_providers() == {}
    monkeypatch.setattr(api, "_default_orchestrator", None)
    path, _ = fake_case(tmp_path)
    result = api.run_case(path)
    assert result.status == CaseStatus.UNREADABLE
    assert "R1 standardisation provider is not configured" in result.input.error


def test_configured_providers_are_passed_through(configured, decisions, monkeypatch):
    from p1_data import api as r1
    from p2_cls import api_v2
    from p2_gate import api as gate_api

    seen = {}
    monkeypatch.setattr(gate_api, "gate", lambda img, bundle_dir=None, sha256=None:
                        seen.update(bundle_dir=bundle_dir, sha256=sha256))
    monkeypatch.setattr(api, "_default_orchestrator", None)
    orch = api.get_default_orchestrator()
    assert orch.r1 is r1 and orch.r2_cls is api_v2
    assert orch.r3_det is None and orch.r3_xai is None      # no locked detector: none is wired
    orch.r2_gate.gate(np.zeros((512, 512), np.uint8))
    assert seen["bundle_dir"] == str(configured / "gate_bundle")
    assert seen["sha256"] == {"bundle.json": "1" * 64, "bank.npz": "2" * 64}


def test_unlocked_thresholds_give_a_score_and_no_category(configured, decisions, tmp_path):
    decisions(False)
    kwargs = api.configured_providers()
    assert (kwargs["temperature"], kwargs["t_lower"], kwargs["t_upper"]) == (1.0, None, None)

    path, fakes = fake_case(tmp_path)
    kwargs.update(fakes)
    result = TriagePipelineOrchestrator(**kwargs).process_file(path)
    assert result.status == CaseStatus.ANALYSED
    assert result.triage is None and result.detector is None
    assert result.classifier.p_tb_raw == result.classifier.p_tb_cal == 0.65

    v = summarise(result)
    assert v.category is None and v.probability is None and v.thresholds is None
    assert v.headline == SCORE_ONLY_HEADLINE
    assert "TB score (model output, not calibrated): 65.0% (model fixture-classifier)" in v.details
    stages = {s["name"]: s for s in v.stages}
    assert stages["Classifier"]["note"] == "65.0% score, not calibrated"
    assert stages["Detector"]["note"] == "not available"
    assert stages["Triage"]["note"] == "thresholds not locked"


def test_temperature_alone_does_not_unlock_triage(configured, decisions, tmp_path):
    lock_record(decisions.root, NAMES[0], temperature=1.5)
    kwargs = api.configured_providers()
    assert kwargs["temperature"] == 1.5 and kwargs["t_lower"] is None and kwargs["t_upper"] is None


def test_thresholds_alone_do_not_unlock_triage(configured, decisions, tmp_path):
    lock_record(decisions.root, NAMES[1], t_lower=0.3, t_upper=0.7)
    kwargs = api.configured_providers()
    assert (kwargs["temperature"], kwargs["t_lower"], kwargs["t_upper"]) == (1.0, None, None)


@pytest.mark.parametrize("hole", ["reviewed_by", "git_sha", "locked_at", "evidence"])
def test_a_locked_flag_without_the_rest_is_not_trusted(configured, decisions, hole):
    decisions(True, temperature=2.0, t_lower=0.3, t_upper=0.7)
    path = decisions.root / "decisions" / NAMES[1]
    record = json.loads(path.read_text(encoding="utf-8"))
    if hole == "evidence":
        for ref in record["evidence"]:
            (decisions.root / ref).unlink()
    else:
        record[hole] = "" if hole == "reviewed_by" else None if hole == "locked_at" else "c0ffee1"
    path.write_text(json.dumps(record), encoding="utf-8")
    kwargs = api.configured_providers()
    assert kwargs["t_lower"] is None and kwargs["t_upper"] is None


def _gate_bundle(d):
    import hashlib
    d.mkdir()
    (d / "bundle.json").write_text(json.dumps({"ood_threshold": 0.7, "ood_k": 1}), encoding="utf-8")
    np.savez(d / "bank.npz", bank=np.eye(4, dtype=np.float32))
    return {n: hashlib.sha256((d / n).read_bytes()).hexdigest() for n in ("bundle.json", "bank.npz")}


def test_gate_bundle_hashes_are_checked(tmp_path, monkeypatch):
    from p2_gate import api as gate_api
    monkeypatch.delenv("TB_P2_GATE_FORCE_STUB", raising=False)
    monkeypatch.setattr(gate_api, "_CACHE", {})
    good = _gate_bundle(tmp_path / "gate")
    bank, thr = gate_api._bundle(tmp_path / "gate", good)
    assert thr == 0.7
    for name in good:
        with pytest.raises(ValueError, match=name):
            gate_api._bundle(tmp_path / "gate", {**good, name: "0" * 64})
    (tmp_path / "gate" / "bank.npz").unlink()
    with pytest.raises(ValueError, match="bank.npz"):
        gate_api._bundle(tmp_path / "gate", {"bank.npz": good["bank.npz"]})


def test_locked_records_are_read(configured, decisions, tmp_path):
    decisions(True, temperature=2.0, t_lower=0.3, t_upper=0.7)
    kwargs = api.configured_providers()
    assert (kwargs["temperature"], kwargs["t_lower"], kwargs["t_upper"]) == (2.0, 0.3, 0.7)

    path, fakes = fake_case(tmp_path)
    kwargs.update(fakes)
    result = TriagePipelineOrchestrator(**kwargs).process_file(path)
    assert (result.triage.t_lower, result.triage.t_upper) == (0.3, 0.7)
    assert result.classifier.temperature == 2.0 and result.triage.category_final == "REFER"


DET_NAMES = [name for _, name in api.DETECTOR_RECORDS]


@pytest.mark.parametrize("lock_d18", [False, True])
def test_detector_is_wired_only_when_d16_to_d18_pass(configured, decisions, lock_d18):
    from p3_det import api as r3_det
    d = decisions.root / "decisions"
    for name in DET_NAMES:
        (d / name).write_text((get_decisions_dir() / name).read_text(encoding="utf-8"), encoding="utf-8")
    lock_record(decisions.root, DET_NAMES[0])
    lock_record(decisions.root, DET_NAMES[1])
    if lock_d18:
        record = json.loads((d / DET_NAMES[2]).read_text(encoding="utf-8"))
        record["evidence"] = ["artifacts/p3/det/d18_fixture.json"]
        (d / DET_NAMES[2]).write_text(json.dumps(record), encoding="utf-8")
        lock_record(decisions.root, DET_NAMES[2], conf_threshold=0.011)
    kwargs = api.configured_providers()
    if not lock_d18:
        assert "r3_det_module" not in kwargs and "r3_detector_input_provider" not in kwargs
        return
    assert kwargs["r3_det_module"] is r3_det
    img = np.zeros((512, 512), np.uint8)
    out, crop = kwargs["r3_detector_input_provider"](img)   # D24: full image, CLAHE off
    assert out is img and crop == [0, 0, 512, 512]


@pytest.mark.parametrize("lock_d19", [False, True])
def test_gradcam_is_wired_only_when_d19_passes(configured, decisions, lock_d19):
    from p3_xai import api as r3_xai
    name = "p3_gradcam_config.json"
    path = decisions.root / "decisions" / name
    record = json.loads((get_decisions_dir() / name).read_text(encoding="utf-8"))
    record["locked"] = False
    path.write_text(json.dumps(record), encoding="utf-8")
    if lock_d19:
        lock_record(decisions.root, name)
    kwargs = api.configured_providers()
    if not lock_d19:
        assert "r3_xai_module" not in kwargs
        return
    assert kwargs["r3_xai_module"] is r3_xai
