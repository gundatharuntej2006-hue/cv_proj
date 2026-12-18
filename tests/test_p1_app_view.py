"""P1 dashboard on R4: view model (p1_app.view), dashboard wiring and R1 fit with the orchestrator."""

from __future__ import annotations

import inspect
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from p1_app import view
from p1_app.view import summarise
from tbcore.disclaimer import DISCLAIMER_TEXT
from tbcore.enums import CaseStatus
from tbcore.schemas import (CaseResult, ClassifierBlock, DetectedBox, DetectorBlock, ExplainabilityBlock,
                            GateBlock, InputBlock, SegmentationBlock, TriageBlock, VersionsBlock)


def case(status=CaseStatus.ANALYSED, **blocks):
    return CaseResult(case_id="c_test", status=status, input=blocks.pop("input", InputBlock()),
                      versions=VersionsBlock(model_version="m1", split_version="v1", decisions_hash="sha256:x",
                                             git_sha="abc1234"), **blocks)


def analysed(category="TB", link=False, boxes=()):
    return case(classifier=ClassifierBlock(model_id="cls", p_tb_raw=0.9, p_tb_cal=0.876),
                detector=DetectorBlock(model_id="det", n_lesions=len(boxes),
                                       boxes=[DetectedBox(xyxy=list(b), score=0.8) for b in boxes]),
                triage=TriageBlock(t_lower=0.2, t_upper=0.8, category_pre_link="REFER" if link else category,
                                   link_fired=link, category_final=category),
                segmentation=SegmentationBlock(fallback_full=True),
                explainability=ExplainabilityBlock(overlay_path="x.png"))


@pytest.mark.parametrize("category, level", [("TB", "error"), ("REFER", "warning"), ("NOT_TB", "success")])
def test_verdict_comes_from_the_pipeline_category(category, level):
    v = summarise(analysed(category))
    assert v.level == level and v.headline.startswith({"TB": "TB", "REFER": "REFER", "NOT_TB": "NOT TB"}[category])
    assert "Calibrated TB probability: 87.6% (model cls)" in v.details
    assert any("locked, read-only" in d and "0.20" in d and "0.80" in d for d in v.details)
    assert "Lung crop fell back to the full image" in v.details
    assert v.overlay_path == "x.png" and v.disclaimer == DISCLAIMER_TEXT
    assert v.provenance["split_version"] == "v1" and v.provenance["git_sha"] == "abc1234"


def test_link_rule_and_boxes_are_shown_as_returned():
    v = summarise(analysed("TB", link=True, boxes=[(1, 2, 30, 40)]))
    assert any("from REFER to TB" in d for d in v.details)
    assert v.boxes == [{"xyxy": [1, 2, 30, 40], "score": 0.8}]


def test_rejected_and_unreadable_cases_show_no_verdict():
    rejected = summarise(case(CaseStatus.REJECTED_GATE,
                              gate=GateBlock(quality_pass=False, quality_reasons=["blur"], gate_pass=False,
                                             ood_score=0.5, ood_threshold=0.241)))
    assert rejected.level == "info" and "no triage verdict" in rejected.headline
    assert "Quality: blur" in rejected.details and any("0.500" in d for d in rejected.details)
    assert summarise(case(CaseStatus.REJECTED_GATE)).details == ["The gate rejected this image."]
    unreadable = summarise(case(CaseStatus.UNREADABLE, input=InputBlock(error="bad header")))
    assert unreadable.level == "info" and unreadable.details == ["Reason: bad header"]


def test_rejected_case_without_an_ood_score_shows_no_ood_line():
    # R4 may reject on quality alone and leave ood_score None; the view must not format None
    gate = GateBlock.model_construct(**{**GateBlock().model_dump(), "quality_pass": False,
                                        "quality_reasons": ["blur"], "gate_pass": False, "ood_score": None})
    v = summarise(case(CaseStatus.REJECTED_GATE, gate=gate))
    assert v.details == ["Quality: blur"] and not any("Out-of-distribution" in d for d in v.details)
    gate_stage = next(s for s in v.stages if s["name"] == "Quality and OOD gate")
    assert gate_stage["state"] == "fail" and gate_stage["note"] == "blur"


def test_missing_triage_or_unknown_category_is_not_presented_as_a_verdict():
    assert summarise(case()).level == "info"
    v = summarise(analysed("MAYBE"))
    assert v.level == "info" and "Unrecognised" in v.headline


def test_dashboard_uses_only_r4_and_the_only_threshold_control_is_the_what_if_page():
    from p1_app import dashboard
    source = inspect.getsource(dashboard)
    assert "from p4_pipeline.api import run_case" in source
    assert "triage_orchestrator" not in source and "orchestrator" not in source.split('"""', 2)[2]
    # P1-14: one slider, on the Operating point page only; run_case never receives a threshold
    assert source.count("st.slider(") == 1 and "st.slider(" in inspect.getsource(dashboard.thresholds_page)
    assert "run_case(tmp)" in inspect.getsource(dashboard.analyse)
    assert view.PROVIDERS_REVIEWED is False  # banner stays until P4 reviews the providers


def test_upload_goes_through_run_case_in_a_temporary_file_that_is_removed(monkeypatch):
    from p1_app import dashboard
    seen = {}

    def fake_run_case(path):
        seen["path"] = path
        with open(path, "rb") as stream:
            seen["data"] = stream.read()
        return case(CaseStatus.UNREADABLE, input=InputBlock(error="test"))

    monkeypatch.setattr(dashboard, "run_case", fake_run_case)
    result = dashboard.analyse(b"bytes", "scan.PNG")
    assert seen["data"] == b"bytes" and seen["path"].endswith(".png")
    assert result.status == CaseStatus.UNREADABLE
    import os
    assert not os.path.exists(seen["path"])


def test_r1_fits_the_r4_orchestrator(tmp_path, monkeypatch):
    """P1's R1 (p1_data.api) plugged into the R4 orchestrator standardises a synthetic image."""
    from p1_data import api as r1
    from p4_pipeline.orchestrator import TriagePipelineOrchestrator
    path = tmp_path / "synthetic.png"
    Image.fromarray((np.random.default_rng(0).random((600, 500)) * 255).astype("uint8")).save(path)
    monkeypatch.delenv("TB_MOCK", raising=False)
    gate = SimpleNamespace(gate=lambda _: GateBlock(ood_score=0.1, ood_threshold=0.2))
    classifier = SimpleNamespace(
        classify=lambda _: SimpleNamespace(model_id="fixture-classifier", p_tb_raw=0.65),
    )
    result = TriagePipelineOrchestrator(
        r1_module=r1, r2_gate_module=gate, r2_cls_module=classifier,
    ).process_file(path)
    assert result.status == CaseStatus.ANALYSED and result.input.error is None
    assert result.segmentation is not None


def test_dashboard_page_renders_with_the_not_reviewed_banner():
    from pathlib import Path
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "src" / "p1_app" / "dashboard.py"),
                            default_timeout=120)
    app.run()
    assert not app.exception
    shown = " ".join(m.value for m in app.markdown)
    assert view.NOT_REVIEWED_BANNER in shown and "Not for clinical or study use" in shown
    assert "Add chest X-rays" in shown and "Upload chest radiographs" in shown
    assert app.session_state["page"] == "upload"
    results_nav = next(b for b in app.button if b.key == "go-results")
    assert results_nav.disabled  # nothing to show until a case is analysed


def _batch_script():
    import io

    import numpy as np
    from PIL import Image
    from streamlit.runtime.uploaded_file_manager import UploadedFile, UploadedFileRec

    import p1_app.dashboard as d
    from tbcore.enums import CaseStatus
    from tbcore.schemas import (CaseResult, ClassifierBlock, DetectorBlock, InputBlock, TriageBlock,
                                VersionsBlock)

    def fake(path):
        n = len(open(path, "rb").read())
        p = {0: 0.9, 1: 0.5, 2: 0.1}.get(n % 3)
        cat = "TB" if p > 0.8 else "REFER" if p > 0.2 else "NOT_TB"
        return CaseResult(case_id=f"c{n}", input=InputBlock(), versions=VersionsBlock(),
                          classifier=ClassifierBlock(model_id="m", p_tb_raw=p, p_tb_cal=p),
                          detector=DetectorBlock(model_id="det"),
                          triage=TriageBlock(t_lower=0.2, t_upper=0.8, category_pre_link=cat,
                                             category_final=cat))

    def png(size):
        buf = io.BytesIO()
        Image.fromarray(np.zeros((size, size), dtype="uint8")).save(buf, format="PNG")
        return buf.getvalue()

    files = []
    for i, size in enumerate((40, 41, 42, 43, 44, 45)):
        data = png(size)
        files.append(UploadedFile(UploadedFileRec(file_id=str(i), name=f"f{i}.png", type="image/png",
                                                  data=data), None))
    saved = d.run_case, d.uploader
    d.run_case, d.uploader = fake, lambda: files
    try:
        d.main()
    finally:
        d.run_case, d.uploader = saved


def test_batch_upload_builds_a_worklist_then_opens_a_case():
    """Headless run with R4 replaced by a fake: upload -> Results (counts, strip, worklist) -> Case."""
    import re
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_function(_batch_script, default_timeout=120)
    app.run()
    assert not app.exception
    assert app.session_state["page"] == "results"
    shown = " ".join(m.value for m in app.markdown)
    assert 'class="tb-counts' in shown and 'class="tb-strip"' in shown and "Research prototype" in shown
    order = re.findall(r'<div class="tb-row[^"]*" data-priority="(\w+)"', shown)
    assert len(order) == 6 and order == sorted(order, key=["tb", "refer", "nottb"].index)
    assert "slider" not in shown.lower()

    first = next(b for b in app.button if b.key and b.key.startswith("open-"))
    first.click().run()
    assert not app.exception and app.session_state["page"] == "case"
    shown = " ".join(m.value for m in app.markdown)
    assert "tb-verdict" in shown and 'class="tb-trace"' in shown and 'aria-label="Workflow"' in shown
    assert "Case 1 of 6" in shown and 'aria-label="Key findings"' in shown
    assert next(b for b in app.button if b.key == "prev").disabled

    next(b for b in app.button if b.key == "next").click().run()
    assert "Case 2 of 6" in " ".join(m.value for m in app.markdown)

    next(b for b in app.button if b.key == "go-about").click().run()
    shown = " ".join(m.value for m in app.markdown)
    assert app.session_state["page"] == "about" and "Review status" in shown
    assert "0.20" in shown and "0.80" in shown  # thresholds exactly as returned by R4


def test_worklist_puts_the_most_urgent_first_and_counts_every_case():
    tb_low, tb_high = summarise(analysed("TB")), summarise(analysed("TB"))
    tb_high.probability = 0.95
    refer, not_tb = summarise(analysed("REFER")), summarise(analysed("NOT_TB"))
    unreadable = summarise(case(CaseStatus.UNREADABLE, input=InputBlock(error="bad")))
    cases = [("u", unreadable), ("n", not_tb), ("r", refer), ("t1", tb_low), ("t2", tb_high)]
    rows = view.worklist(cases)
    assert [r["File"] for r in rows] == ["t2", "t1", "r", "n", "u"]
    assert [r["#"] for r in rows] == [1, 2, 3, 4, 5] and rows[0]["key"] == 4
    assert rows[-1]["Result"].endswith("Unreadable") and rows[-1]["TB probability"] is None
    assert view.counts([v for _, v in cases]) == {"TB": 2, "REFER": 1, "NOT_TB": 1, "NONE": 1}


def test_category_style_and_labels_never_rely_on_colour_alone():
    for key, style in view.STATUS.items():
        assert style["icon"] and style["badge"] and style["label"] and style["color"].startswith("#")
    v = summarise(analysed("REFER"))
    assert v.category == "REFER" and v.thresholds == (0.2, 0.8) and v.probability == pytest.approx(0.876)
    assert view.result_label(v).endswith("Refer")
    unknown = summarise(analysed("MAYBE"))
    assert unknown.category is None and view.result_label(unknown).endswith("No verdict")
    rejected = summarise(case(CaseStatus.REJECTED_GATE))
    assert view.result_label(rejected).endswith("Rejected by gate") and rejected.style is view.NOT_ANALYSED


def test_pipeline_stages_come_only_from_returned_blocks():
    full = summarise(analysed("TB", boxes=[(1, 2, 3, 4)]))
    states = {s["name"]: s["state"] for s in full.stages}
    assert states == {"Read input": "ok", "Quality and OOD gate": "missing", "Lung crop": "warn",
                      "Classifier": "ok", "Detector": "ok", "Triage": "ok"}
    assert next(s for s in full.stages if s["name"] == "Classifier")["note"] == "87.6% calibrated"

    unreadable = summarise(case(CaseStatus.UNREADABLE, input=InputBlock(error="bad header")))
    assert [s["state"] for s in unreadable.stages] == ["fail"] + ["skipped"] * 5
    assert unreadable.stages[0]["note"] == "bad header"

    rejected = summarise(case(CaseStatus.REJECTED_GATE, gate=GateBlock(gate_pass=False, ood_score=0.5,
                                                                       ood_threshold=0.241)))
    assert [s["state"] for s in rejected.stages] == ["ok", "fail"] + ["skipped"] * 4
    assert "0.500" in rejected.stages[1]["note"]

    bare = summarise(case())
    assert [s["state"] for s in bare.stages][2:] == ["missing"] * 4
    assert summarise(analysed("MAYBE")).stages[-1]["state"] == "warn"
    assert all(s["state"] in view.STAGE_STATES for s in full.stages + unreadable.stages)


@pytest.mark.parametrize("status, error, stopped_at", [
    (CaseStatus.UNREADABLE, "Unreadable input: R1 standardisation provider is not configured", "Read input"),
    (CaseStatus.REJECTED_GATE, "R2 quality/OOD gate provider unavailable or invalid", "Quality and OOD gate"),
    (CaseStatus.REJECTED_GATE, "R2 classifier provider unavailable or invalid", "Classifier"),
])
def test_r4_missing_provider_is_not_blamed_on_the_image(status, error, stopped_at):
    """R4 on main (PR #9) fails closed when a provider is missing; these are its exact errors. The
    dashboard must not call the file unreadable or say the gate rejected it."""
    v = summarise(case(status, input=InputBlock(error=error)))
    assert v.headline == view.PROVIDER_HEADLINE and f"Reason: {error}" in v.details
    assert not any("gate rejected" in d.lower() for d in [v.headline, *v.details])
    assert view.result_label(v).endswith("Not analysed") and v.category is None
    states = {s["name"]: s["state"] for s in v.stages}
    assert states[stopped_at] == "fail" and states["Triage"] == "skipped"
    if stopped_at == "Classifier":  # the gate ran but R4 did not return its block
        assert states["Quality and OOD gate"] == "missing"
    assert all(s["state"] in view.STAGE_STATES for s in v.stages)


def test_image_problems_are_still_reported_as_such():
    gate = GateBlock(gate_pass=False, ood_score=0.5, ood_threshold=0.241)
    real = summarise(case(CaseStatus.REJECTED_GATE, input=InputBlock(error="x provider"), gate=gate))
    assert real.headline.startswith("Rejected by the input gate")
    bad = summarise(case(CaseStatus.UNREADABLE, input=InputBlock(error="Unreadable input: bad header")))
    assert bad.headline.startswith("Unreadable input") and view.result_label(bad).endswith("Unreadable")


def test_thresholds_are_shown_only_as_returned():
    assert view.locked_thresholds([summarise(case(CaseStatus.UNREADABLE))]) is None
    assert view.locked_thresholds([summarise(case(CaseStatus.UNREADABLE)), summarise(analysed("TB"))]) == (0.2, 0.8)


def test_page_escapes_file_names_and_keeps_text_contrast():
    from p1_app import dashboard
    v = summarise(analysed("REFER"))
    row = view.worklist([("<img src=x onerror=1>.png", v)])[0]
    html_ = dashboard.worklist_row(row, v)
    assert "<img src=x" not in html_ and "&lt;img src=x onerror=1&gt;.png" in html_
    for style in [*view.STATUS.values(), view.NOT_ANALYSED]:
        assert _contrast(style["ink"], style["tint"]) >= 4.5 and _contrast(style["ink"], "#ffffff") >= 4.5


def _contrast(a, b):
    def lum(h):
        r, g, b_ = (int(h[i:i + 2], 16) / 255 for i in (1, 3, 5))
        f = lambda c: c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4  # noqa: E731
        return 0.2126 * f(r) + 0.7152 * f(g) + 0.0722 * f(b_)
    hi, lo = sorted((lum(a), lum(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def test_selected_row_is_highlighted_and_marks_use_category_colours():
    from p1_app import dashboard
    tb, nt = summarise(analysed("TB")), summarise(analysed("NOT_TB"))
    rows = view.worklist([("a.png", nt), ("b.png", tb)])
    plain = dashboard.worklist_row(rows[1], nt)
    picked = dashboard.worklist_row(rows[1], nt, selected=True)
    assert "is-selected" not in plain and 'class="tb-row is-selected" data-priority="nottb"' in picked
    assert 'aria-current="true"' in picked
    strip = dashboard.batch_strip([nt, tb])
    assert f'--c:{view.STATUS["TB"]["color"]}' in strip and f'--c:{view.STATUS["NOT_TB"]["color"]}' in strip
    assert "Nothing to plot yet" in dashboard.batch_strip([summarise(case(CaseStatus.UNREADABLE))])


def test_no_verdict_case_shows_why_and_no_probability():
    from p1_app import dashboard
    v = summarise(case(CaseStatus.REJECTED_GATE, gate=GateBlock(gate_pass=False, ood_score=0.5,
                                                                ood_threshold=0.241)))
    card = dashboard.verdict_card(v)
    assert "Rejected by gate" in card and "%" not in card and "tb-meter" not in card
    assert "No verdict" in dashboard.workflow_card(1, v)


def test_loading_card_shows_progress_but_no_result_values():
    from p1_app import dashboard
    card = dashboard.loading_card(3)
    assert 'role="status"' in card and 'aria-busy="true"' in card and "Analysing 3 radiographs" in card
    assert all(t not in card.lower() for t in ("probability", "tb:", "lesion(s)", "refer", "not tb"))


def test_probability_ring_marks_the_locked_thresholds_as_returned():
    from p1_app import dashboard
    v = summarise(analysed("TB"))
    card = dashboard.verdict_card(v)
    assert 'class="tb-ring"' in card and card.count('class="tick"') == 2
    assert f"{v.probability * 100:.1f}%" in card
    assert f"locked thresholds {v.thresholds[0]:.2f} and {v.thresholds[1]:.2f}" in card
    assert 'data-priority="tb"' in card


def test_heatmap_path_is_passed_through_and_read_only_when_valid(tmp_path):
    from p1_app import dashboard
    r = analysed("TB")
    r.explainability = ExplainabilityBlock(heatmap_path="cam.npy", overlay_path="x.png")
    assert summarise(r).heatmap_path == "cam.npy"
    good, bad = tmp_path / "cam.npy", tmp_path / "bad.npy"
    np.save(good, np.outer(np.arange(8.0), np.arange(8.0)))
    np.save(bad, np.zeros((2, 3, 4, 5)))
    img = dashboard.heatmap_image(str(good))
    assert img is not None and img.size == (8, 8)
    assert dashboard.heatmap_image(str(bad)) is None
    assert dashboard.heatmap_image(str(tmp_path / "missing.npy")) is None


def test_processing_view_shows_the_file_but_never_a_finished_stage():
    from p1_app import dashboard
    buf = __import__("io").BytesIO()
    Image.new("L", (32, 32), 128).save(buf, format="PNG")
    card = dashboard.loading_card(2, (1, "a<b>.png", buf.getvalue()))
    assert "File 1 of 2" in card and "a&lt;b&gt;.png" in card and "<b>.png" not in card
    assert "is-done" not in card and "data:image/png;base64," in card
    assert all(t not in card.lower() for t in ("probability", "tb:", "refer", "not tb"))


def score_only():
    """R4 while D22/D23 are unlocked: a classifier block but no triage block."""
    return case(classifier=ClassifierBlock(model_id="cls", p_tb_raw=0.704, p_tb_cal=0.95))


def test_score_only_case_shows_the_uncalibrated_score_but_no_category():
    from p1_app import dashboard
    v = summarise(score_only())
    assert v.category is None and v.probability is None and v.thresholds is None and v.score == 0.704
    row = view.worklist([("a.png", v)])[0]
    assert row["TB probability"] is None and row["Score (not calibrated)"] == 0.704
    assert row["Result"].endswith("Score only")
    html = dashboard.worklist_row(row, v)
    assert "70.4%" in html and "not calibrated" in html and "95.0%" not in html
    assert dashboard.result_text(v) == "Score only"
    figs = dashboard.figures_card(v)
    assert "TB score (not calibrated)" in figs and "70.4%" in figs and "TB probability (calibrated)" not in figs
    card = dashboard.verdict_card(v)
    assert "tb-ring" not in card and "tb-meter" not in card and "%" not in card


def test_score_only_case_still_shows_the_detector_boxes():
    # R3 detector is on (D18 locked at 0.011) while D22/D23 are not: boxes come back with no triage block
    from p1_app import dashboard
    det = DetectorBlock(model_id="det", conf_threshold=0.011, n_lesions=2,
                        boxes=[DetectedBox(xyxy=[1, 2, 30, 40], score=0.0412),
                               DetectedBox(xyxy=[5, 6, 70, 80], score=0.9)])
    v = summarise(case(classifier=ClassifierBlock(model_id="cls", p_tb_raw=0.704, p_tb_cal=0.95), detector=det))
    assert v.category is None and v.score == 0.704 and v.headline == view.SCORE_ONLY_HEADLINE
    assert v.n_lesions == 2
    assert v.boxes == [{"xyxy": [1, 2, 30, 40], "score": 0.041}, {"xyxy": [5, 6, 70, 80], "score": 0.9}]
    assert "Detector det: 2 lesion(s) at confidence >= 0.011" in v.details
    assert view.worklist([("a.png", v)])[0]["Lesions"] == 2
    assert '<div class="k">Lesions detected</div><div class="v">2</div>' in dashboard.figures_card(v)
    assert summarise(score_only()).n_lesions is None and summarise(score_only()).boxes == []


def test_boxes_are_drawn_on_the_upload_in_the_d24_frame():
    # D24: xyxy in the full image resized to 512 x 512 (no aspect kept), so x scales by W/512, y by H/512
    img = Image.fromarray(np.zeros((768, 1024), dtype=np.uint8))            # H 768, W 1024
    out = np.asarray(view.draw_boxes(img, [{"xyxy": [128, 128, 256, 384], "score": 0.9}]))
    assert out.shape == (768, 1024, 3)
    cyan = (out == view.BOX_COLOUR).all(axis=-1)
    ys, xs = np.nonzero(cyan)
    assert cyan[400, 256] and cyan[400, 512]                                # left / right edges: x 128*2, 256*2
    assert cyan[192, 300] and cyan[576, 300]                                # top / bottom edges: y 128*1.5, 384*1.5
    assert not cyan[400, 384] and xs.max() <= 512 + 4 and ys.max() <= 576 + 4   # inside empty, nothing beyond
    assert (np.asarray(img) == 0).all()                                     # the upload itself is not changed


def test_viewer_applies_exif_rotation_like_the_detector_input(tmp_path):
    # A phone photo stored landscape with EXIF orientation 6 (rotate 90 degrees clockwise to view): the
    # viewer, the regions tab and the PDF must show it as standardise() hands it to R4, or boxes land wrong.
    import io

    from p1_app import dashboard
    from p1_data.ingest import standardise

    a = np.full((100, 200), 20, dtype=np.uint8)
    a[10:40, 10:60] = 240                                        # bright block, top-left as stored
    exif = Image.Exif()
    exif[0x0112] = 6
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, format="JPEG", quality=95, exif=exif.tobytes())
    (tmp_path / "phone.jpg").write_bytes(buf.getvalue())

    shown = dashboard.original_image("phone.jpg", buf.getvalue())
    assert shown.size == (100, 200)                              # upright: 100 wide, 200 tall
    seen = np.asarray(shown.convert("L").resize((512, 512), Image.Resampling.BILINEAR), dtype=float)
    std = standardise(tmp_path / "phone.jpg")
    assert std.status == "OK"
    model = std.img512.astype(float)
    assert np.corrcoef(seen.ravel(), model.ravel())[0, 1] > 0.95  # same orientation as the detector input
    assert dashboard.preview_src("phone.jpg", buf.getvalue()) is not None


def test_box_drawing_clips_to_the_image_and_draws_nothing_without_boxes():
    img = Image.fromarray(np.full((100, 200), 50, dtype=np.uint8))
    out = np.asarray(view.draw_boxes(img, [{"xyxy": [-20, 400, 600, 700], "score": 0.5}]))
    assert out.shape == (100, 200, 3) and (out == view.BOX_COLOUR).all(axis=-1).any()
    assert (np.asarray(view.draw_boxes(img, [])) == 50).all()


def test_no_score_without_a_classifier_block_and_none_for_triaged_cases():
    assert summarise(case()).score is None            # ANALYSED but nothing returned
    assert summarise(analysed("TB")).score is None    # calibrated probability, so no raw score shown


def _score_only_script():
    import io

    import numpy as np
    from PIL import Image
    from streamlit.runtime.uploaded_file_manager import UploadedFile, UploadedFileRec

    import p1_app.dashboard as d
    from tbcore.schemas import CaseResult, ClassifierBlock, InputBlock, VersionsBlock

    def fake(path):
        return CaseResult(case_id="s1", input=InputBlock(), versions=VersionsBlock(),
                          classifier=ClassifierBlock(model_id="m", p_tb_raw=0.704, p_tb_cal=0.704))

    buf = io.BytesIO()
    Image.fromarray(np.zeros((40, 40), dtype="uint8")).save(buf, format="PNG")
    files = [UploadedFile(UploadedFileRec(file_id="0", name="s.png", type="image/png", data=buf.getvalue()), None)]
    saved = d.run_case, d.uploader
    d.run_case, d.uploader = fake, lambda: files
    try:
        d.main()
    finally:
        d.run_case, d.uploader = saved


def test_score_only_batch_lists_the_score_and_about_shows_no_thresholds_tile():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_function(_score_only_script, default_timeout=120)
    app.run()
    assert not app.exception and app.session_state["page"] == "results"
    shown = " ".join(m.value for m in app.markdown)
    assert "70.4%" in shown and "not calibrated" in shown and "Nothing to plot yet" in shown

    next(b for b in app.button if b.key == "go-about").click().run()
    shown = " ".join(m.value for m in app.markdown)
    assert "No thresholds returned" in shown and "Thresholds locked" not in shown
    assert "D22 and D23" in shown
