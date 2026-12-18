from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from p3_det.result import DetResult
from p3_ops import latency
from p4_pipeline.orchestrator import TriagePipelineOrchestrator


def test_pipeline_uses_full_image_scores_and_real_heatmap(tmp_path, monkeypatch, r2_providers):
    monkeypatch.setenv("TB_RUNS_DIR", str(tmp_path / "runs"))
    path = tmp_path / "case.png"
    path.write_bytes(b"fixture")
    image = np.full((512, 512), 100, np.uint8)
    heatmap = np.full((512, 512), 0.5, np.float16)
    seen = {}

    def detect(img, crop):
        assert img.shape == (512, 512)
        assert crop == [10, 20, 400, 450]
        return DetResult(np.array([[20, 30, 50, 70]], np.float32), np.array([0.8], np.float32), 1)

    def overlay(img, heat, boxes):
        assert heat is heatmap
        assert len(boxes) == 1 and boxes[0]["score"] > 0.7
        seen["overlay"] = True
        return str(tmp_path / "overlay.png")

    r1 = SimpleNamespace(standardise=lambda p: SimpleNamespace(img512=image, status="ok"),
                         lung_roi=lambda img: SimpleNamespace(crop_box=[10, 20, 400, 450]))
    det = SimpleNamespace(detect=detect, detector_info=lambda: {"model_id": "real", "conf_threshold": 0.5})
    r2_providers["r2_cls_module"].REQUIRES_FULL_FRAME = True
    xai = SimpleNamespace(explain=Mock(return_value=heatmap), render_overlay=overlay)
    orch = TriagePipelineOrchestrator(
        r1_module=r1, r3_det_module=det, r3_xai_module=xai, **r2_providers,
    )
    result = orch.process_file(path)
    assert result.detector.n_lesions == 1
    assert seen["overlay"]
    assert r2_providers["r2_cls_module"].classify.call_args.args[0].shape == (512, 512)
    assert xai.explain.call_args.args[1] == [0, 0, 512, 512]
    assert Path(result.explainability.heatmap_path).is_file()
    assert np.array_equal(np.load(result.explainability.heatmap_path), heatmap)


@pytest.fixture
def analysed_case_input(tmp_path, monkeypatch):
    monkeypatch.setenv("TB_RUNS_DIR", str(tmp_path / "runs"))
    path = tmp_path / "case.png"
    path.write_bytes(b"fixture")
    image = np.full((512, 512), 100, np.uint8)
    reader = SimpleNamespace(
        standardise=lambda _: SimpleNamespace(img512=image, status="ok"),
    )
    return path, reader


@pytest.fixture
def r2_providers(monkeypatch):
    monkeypatch.delenv("TB_MOCK", raising=False)
    return {
        "r2_gate_module": SimpleNamespace(gate=Mock(return_value=SimpleNamespace(
            quality_pass=True, gate_pass=True, ood_score=0.1, ood_threshold=0.2,
        ))),
        "r2_cls_module": SimpleNamespace(classify=Mock(return_value=SimpleNamespace(
            model_id="fixture-classifier", p_tb_raw=0.65,
        ))),
    }


@pytest.mark.parametrize("fault", ["missing", "exception", "missing_fields", "invalid_number", "stub"])
@pytest.mark.parametrize(("provider", "method", "label"), [
    ("r2_gate_module", "gate", "quality/OOD gate"),
    ("r2_cls_module", "classify", "classifier"),
])
def test_production_rejects_missing_or_invalid_r2(
    analysed_case_input, r2_providers, provider, method, label, fault,
):
    path, reader = analysed_case_input
    call = getattr(r2_providers[provider], method)
    if fault == "missing":
        r2_providers[provider] = None
    elif fault == "exception":
        call.side_effect = RuntimeError("Provider failed")
    elif fault == "missing_fields":
        call.return_value = SimpleNamespace()
    elif fault == "stub":
        call.return_value.is_stub = True
    elif method == "gate":
        call.return_value.ood_score = float("nan")
    else:
        call.return_value.p_tb_raw = 1.2

    detector = Mock()
    explainer = Mock()
    result = TriagePipelineOrchestrator(
        r1_module=reader,
        r3_det_module=SimpleNamespace(detect=detector),
        r3_xai_module=SimpleNamespace(explain=explainer),
        **r2_providers,
    ).process_file(path)

    assert result.status.value == "REJECTED_GATE"
    assert result.input.error == f"R2 {label} provider unavailable or invalid"
    assert result.classifier is result.triage is result.detector is result.explainability is None
    detector.assert_not_called()
    explainer.assert_not_called()
    if method == "gate":
        r2_providers["r2_cls_module"].classify.assert_not_called()


@pytest.mark.parametrize(("probabilities", "expected"), [
    ([0.1, 0.2, 0.7], {"healthy": 0.1, "sick_non_tb": 0.2, "tb": 0.7}),
    (SimpleNamespace(healthy=0.3, sick_non_tb=0.2, tb=0.5), {"healthy": 0.3, "sick_non_tb": 0.2, "tb": 0.5}),
    ([0.1, 0.9], None),
    ([0.1, 0.2, 0.3, 0.4], None),
    ([float("nan"), 0.2, 0.7], None),
    ([0.1, -0.2, 0.7], None),
    ([0.1, 0.2, 1.2], None),
])
def test_production_validates_r2_three_class_probabilities(
    analysed_case_input, r2_providers, probabilities, expected,
):
    path, reader = analysed_case_input
    r2_providers["r2_cls_module"].classify.return_value.three_class = probabilities
    result = TriagePipelineOrchestrator(r1_module=reader, **r2_providers).process_file(path)
    if expected is None:
        assert result.status.value == "REJECTED_GATE"
        assert result.classifier is result.triage is None
    else:
        assert result.status.value == "ANALYSED"
        assert result.classifier.three_class.model_dump() == expected


def test_stub_r2_results_are_allowed_in_explicit_mock(analysed_case_input, r2_providers, monkeypatch):
    path, reader = analysed_case_input
    monkeypatch.setenv("TB_MOCK", "1")
    r2_providers["r2_gate_module"].gate.return_value.is_stub = True
    r2_providers["r2_cls_module"].classify.return_value.is_stub = True
    result = TriagePipelineOrchestrator(r1_module=reader, **r2_providers).process_file(path)
    assert result.status.value == "ANALYSED"
    assert result.classifier.p_tb_raw == 0.65


def test_placeholder_r2_requires_explicit_mock(analysed_case_input, monkeypatch):
    path, reader = analysed_case_input
    monkeypatch.setenv("TB_MOCK", "1")
    result = TriagePipelineOrchestrator(r1_module=reader).process_file(path)
    assert result.status.value == "ANALYSED"
    assert result.classifier.p_tb_raw == 0.71


def test_failed_detector_does_not_leave_fabricated_boxes(analysed_case_input, r2_providers):
    path, reader = analysed_case_input
    calls = []

    def broken(*args):
        calls.append(args)
        raise RuntimeError("Missing checkpoint")

    result = TriagePipelineOrchestrator(
        r1_module=reader, r3_det_module=SimpleNamespace(detect=broken), **r2_providers,
        det_conf_threshold=0.42, t_lower=0.18, t_upper=0.83,  # test values; the orchestrator has none built in
    ).process_file(path)
    assert len(calls) == 1
    assert result.detector is None
    assert result.triage.link_fired is False
    assert result.explainability is None


def test_latency_accepts_nested_pydantic_case_result(analysed_case_input, r2_providers):
    path, reader = analysed_case_input
    result = TriagePipelineOrchestrator(r1_module=reader, **r2_providers).process_file(path)
    rows = latency.measure([path], lambda paths: [result], n_warmup=0)
    assert len(rows) == 1
    assert rows[0]["status"] == "ANALYSED"
    assert result.classifier.p_tb_raw == 0.65
    assert result.classifier.three_class is None
    assert isinstance(rows[0]["total"], (float, int))


def test_actual_c14_can_be_exported_and_logged_with_real_tbcore(tmp_path, monkeypatch):
    import json
    from pypdf import PdfReader
    from p3_ops import api, _tbcore_adapter
    monkeypatch.setenv("TB_RUN_ID", "integration")
    monkeypatch.setenv("TB_LOG_PATH", str(tmp_path / "predictions.jsonl"))
    path = tmp_path / "case.png"
    path.write_bytes(b"synthetic fixture")
    result = TriagePipelineOrchestrator().process_file(path)
    output = api.make_pdf_with_original(result, out_path=tmp_path / "case.pdf")
    text = PdfReader(output).pages[0].extract_text()
    disclaimer, _ = _tbcore_adapter.disclaimer_texts()
    assert " ".join(disclaimer.split()) in " ".join(text.split())
    api.log_case(result, "locked_default")
    record = json.loads((tmp_path / "predictions.jsonl").read_text())
    assert record["run_id"] == "integration"
    assert record["case_id"] == result.case_id
    assert _tbcore_adapter.validate("C15", tmp_path / "predictions.jsonl")


def test_development_reports_exports_one_pdf_and_log_row(tmp_path, monkeypatch):
    import json
    from pypdf import PdfReader
    from p3_ops import development_reports

    source = tmp_path / "unreadable.png"
    source.touch()
    monkeypatch.delenv("TB_DET_ALLOW_UNLOCKED", raising=False)
    monkeypatch.setattr(development_reports, "development_inputs", lambda *args, **kwargs: [source])
    monkeypatch.setattr(development_reports, "_p4_run_batch",
                        lambda factory: TriagePipelineOrchestrator().process_batch)
    output = development_reports.export(tmp_path / "reports", orchestrator_factory="fixture:factory")
    record = json.loads((output / "predictions.jsonl").read_text(encoding="utf-8"))
    assert record["status"] == "UNREADABLE"
    assert len(PdfReader(output / f"{record['case_id']}.pdf").pages) == 1
    with pytest.raises(FileExistsError):
        development_reports.export(output, orchestrator_factory="fixture:factory")


@pytest.mark.parametrize("unscored", [float("nan"), None])
def test_quality_rejection_keeps_gate_block(analysed_case_input, r2_providers, unscored):
    """A quality-failed image is not scored; R4 still reports why it was rejected."""
    path, reader = analysed_case_input
    r2_providers["r2_gate_module"].gate.return_value = SimpleNamespace(
        quality_pass=False, gate_pass=False, ood_score=unscored, ood_threshold=0.2,
        reasons=["underexposed"],
    )
    result = TriagePipelineOrchestrator(r1_module=reader, **r2_providers).process_file(path)

    assert result.status.value == "REJECTED_GATE"
    assert result.input.error is None
    assert result.gate is not None
    assert result.gate.quality_pass is False and result.gate.gate_pass is False
    assert result.gate.quality_reasons == ["underexposed"]
    assert result.gate.ood_score is None
    assert result.classifier is result.triage is None
    r2_providers["r2_cls_module"].classify.assert_not_called()


def test_quality_passed_image_still_needs_a_real_ood_score(analysed_case_input, r2_providers):
    path, reader = analysed_case_input
    r2_providers["r2_gate_module"].gate.return_value.ood_score = None
    result = TriagePipelineOrchestrator(r1_module=reader, **r2_providers).process_file(path)

    assert result.status.value == "REJECTED_GATE"
    assert result.input.error == "R2 quality/OOD gate provider unavailable or invalid"
