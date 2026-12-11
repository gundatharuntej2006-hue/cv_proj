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


@pytest.fixture
def decisions(tmp_path, monkeypatch):
    """Copies of the D22 / D23 records in a temporary folder; set_lock(True/False) edits them."""
    d = tmp_path / "decisions"
    d.mkdir()
    names = ("p4_temperature.json", "p4_triage_thresholds.json")
    for name in names:
        (d / name).write_text((get_decisions_dir() / name).read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.setattr(api, "get_decisions_dir", lambda: d)

    def set_lock(locked, temperature=None, t_lower=None, t_upper=None):
        for name, value in zip(names, ({"temperature": temperature},
                                       {"t_lower": t_lower, "t_upper": t_upper})):
            record = json.loads((d / name).read_text(encoding="utf-8"))
            record["locked"] = locked
            record["value"].update({k: v for k, v in value.items() if v is not None})
            (d / name).write_text(json.dumps(record), encoding="utf-8")
    return set_lock


@pytest.fixture
def configured(tmp_path, monkeypatch):
    monkeypatch.delenv("TB_MOCK", raising=False)
    monkeypatch.setenv("TB_P2_BUNDLE_V2", str(tmp_path / "cls_bundle"))
    monkeypatch.setenv("TB_P2_GATE_BUNDLE", str(tmp_path / "gate_bundle"))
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


@pytest.mark.parametrize("env", [{}, {"TB_P2_BUNDLE_V2": "x"}, {"TB_P2_GATE_BUNDLE": "x"}])
def test_no_config_fails_closed(tmp_path, monkeypatch, env):
    monkeypatch.delenv("TB_P2_BUNDLE_V2", raising=False)
    monkeypatch.delenv("TB_P2_GATE_BUNDLE", raising=False)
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
    monkeypatch.setattr(gate_api, "gate", lambda img, bundle_dir=None: seen.setdefault("bundle_dir", bundle_dir))
    monkeypatch.setattr(api, "_default_orchestrator", None)
    orch = api.get_default_orchestrator()
    assert orch.r1 is r1 and orch.r2_cls is api_v2
    assert orch.r3_det is None and orch.r3_xai is None      # no locked detector: none is wired
    orch.r2_gate.gate(np.zeros((512, 512), np.uint8))
    assert seen["bundle_dir"] == str(configured / "gate_bundle")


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
    decisions(False)
    record = json.loads((api.get_decisions_dir() / "p4_temperature.json").read_text(encoding="utf-8"))
    record["locked"] = True
    (api.get_decisions_dir() / "p4_temperature.json").write_text(json.dumps(record), encoding="utf-8")
    kwargs = api.configured_providers()
    assert kwargs["temperature"] == record["value"]["temperature"] and kwargs["t_lower"] is None


def test_locked_records_are_read(configured, decisions, tmp_path):
    decisions(True, temperature=2.0, t_lower=0.3, t_upper=0.7)
    kwargs = api.configured_providers()
    assert (kwargs["temperature"], kwargs["t_lower"], kwargs["t_upper"]) == (2.0, 0.3, 0.7)

    path, fakes = fake_case(tmp_path)
    kwargs.update(fakes)
    result = TriagePipelineOrchestrator(**kwargs).process_file(path)
    assert (result.triage.t_lower, result.triage.t_upper) == (0.3, 0.7)
    assert result.classifier.temperature == 2.0 and result.triage.category_final == "REFER"
