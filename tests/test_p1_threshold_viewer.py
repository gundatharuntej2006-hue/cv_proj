"""P1-14 operating point viewer: D23 default, C13 figures, what-if never changes a stored result,
overrides are logged to C15 as user_override (synthetic D23/C13 records and fake R4 results only)."""

import json

import numpy as np
import pytest

from p1_app import view
from p1_app.view import summarise
from tbcore.schemas import (CaseResult, ClassifierBlock, DetectorBlock, InputBlock, TriageBlock,
                            VersionsBlock)

LOWER, UPPER = 0.1929, 0.7996


def _record(root, locked=True, lower=LOWER, upper=UPPER,
            curve="artifacts/p4/calibration/operating_curve_calibration_v1.parquet"):
    path = root / view.D23_RECORD
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"decision_id": "D23", "locked": locked,
                                "value": {"t_lower": lower, "t_upper": upper},
                                "evidence": [curve, "artifacts/p4/calibration/metrics.json"]}), encoding="utf-8")
    return curve


def _curve(root, rel):
    from p4_stats.triage import generate_operating_curve
    rng = np.random.default_rng(0)
    y = np.r_[np.ones(97), np.zeros(772)].astype(int)
    p = np.clip(np.where(y == 1, rng.beta(5, 2, y.size), rng.beta(2, 5, y.size)), 0, 1)
    out = root / rel
    out.parent.mkdir(parents=True, exist_ok=True)
    generate_operating_curve(p, y, UPPER, LOWER).to_parquet(out, index=False)


@pytest.fixture()
def locked(tmp_path):
    _curve(tmp_path, _record(tmp_path))
    return tmp_path


def triaged(p, n_lesions=0, case_id="c1"):
    from p4_stats.triage import triage_case
    tr = triage_case(p, n_lesions, LOWER, UPPER)
    return CaseResult(case_id=case_id, input=InputBlock(),
                      versions=VersionsBlock(model_version="m1", split_version="v1", decisions_hash="sha256:x",
                                             git_sha="abc1234"),
                      classifier=ClassifierBlock(model_id="cls", p_tb_raw=p, p_tb_cal=p),
                      detector=DetectorBlock(model_id="det", n_lesions=n_lesions),
                      triage=TriageBlock(t_lower=LOWER, t_upper=UPPER, category_pre_link=tr["category_pre_link"],
                                         link_fired=tr["link_fired"], category_final=tr["category_final"],
                                         screen_positive=tr["screen_positive"]))


def test_no_operating_point_until_d23_is_locked(tmp_path):
    _record(tmp_path, locked=False)
    assert view.locked_operating_point(tmp_path) is None
    _record(tmp_path, locked=True, lower=None)
    assert view.locked_operating_point(tmp_path) is None
    assert view.locked_operating_point(tmp_path / "missing") is None


def test_repository_d23_record_is_read_as_it_stands():
    op = view.locked_operating_point()
    record = json.loads((view.REPO / view.D23_RECORD).read_text(encoding="utf-8"))
    if record.get("locked") and record["value"].get("t_lower") is not None:
        assert (op.t_lower, op.t_upper) == (record["value"]["t_lower"], record["value"]["t_upper"])
    else:
        assert op is None


def test_default_equals_d23_exactly_and_c13_is_read_at_the_locked_row(locked):
    op = view.locked_operating_point(locked)
    assert (op.t_lower, op.t_upper) == (LOWER, UPPER)
    assert op.curve_path == "artifacts/p4/calibration/operating_curve_calibration_v1.parquet"
    curve = view.load_curve(op, locked)
    at = view.curve_at(curve, op.t_lower)
    assert at["t_lower"] == pytest.approx(LOWER, abs=1e-12)
    assert bool(curve.loc[curve.t_lower.sub(LOWER).abs().idxmin(), "is_locked_default"]) is True
    assert (at["n_tb"], at["n_non_tb"]) == (97, 772)
    assert view.curve_at(curve, 0.5)["sensitivity"] <= at["sensitivity"]


def test_missing_curve_is_reported_as_missing(tmp_path):
    _record(tmp_path)
    assert view.load_curve(view.locked_operating_point(tmp_path), tmp_path) is None


def test_what_if_uses_r4_rule_and_never_changes_the_stored_result():
    v = summarise(triaged(0.3))
    before = json.dumps(v.result, sort_keys=True)
    assert v.category == "REFER"
    assert view.what_if(v, LOWER, UPPER) == "REFER"      # at the locked value: as stored
    assert view.what_if(v, 0.35, UPPER) == "NOT_TB"
    assert view.what_if(summarise(triaged(0.3, n_lesions=2)), 0.35, UPPER) == "REFER"  # link rule kept
    record = view.override_record(v, 0.35, UPPER)
    assert record["triage"]["category_final"] == "NOT_TB" and record["triage"]["operating_point"] == "user_override"
    assert record["triage"]["t_lower"] == 0.35
    assert json.dumps(v.result, sort_keys=True) == before and v.category == "REFER"
    assert v.result["triage"]["operating_point"] == "locked_default"


def test_no_what_if_without_a_category():
    score_only = CaseResult(case_id="s", input=InputBlock(), versions=VersionsBlock(),
                            classifier=ClassifierBlock(model_id="m", p_tb_raw=0.4, p_tb_cal=0.4))
    v = summarise(score_only)
    assert view.what_if(v, 0.3, UPPER) is None
    with pytest.raises(ValueError):
        view.override_record(v, 0.3, UPPER)


def test_override_is_written_to_c15_as_user_override(tmp_path, monkeypatch):
    from p3_ops.api import log_case
    log = tmp_path / "predictions.jsonl"
    monkeypatch.setenv("TB_LOG_PATH", str(log))
    log_case(view.override_record(summarise(triaged(0.3)), 0.35, UPPER), "user_override")
    line = json.loads(log.read_text(encoding="utf-8").strip())
    assert line["operating_point"] == "user_override" and line["t_lower"] == 0.35
    assert line["category_final"] == "NOT_TB" and line["case_id"] == "c1"


def _page_script():
    import io
    import os
    from pathlib import Path

    import numpy as np
    from PIL import Image
    from streamlit.runtime.uploaded_file_manager import UploadedFile, UploadedFileRec

    import p1_app.dashboard as d
    from p4_stats.triage import triage_case
    from tbcore.schemas import (CaseResult, ClassifierBlock, DetectorBlock, InputBlock, TriageBlock,
                                VersionsBlock)

    def fake(path):
        n = len(open(path, "rb").read())
        p = {0: 0.9, 1: 0.3, 2: 0.1}[n % 3]
        tr = triage_case(p, 0, 0.1929, 0.7996)
        return CaseResult(case_id=f"c{n}", input=InputBlock(),
                          versions=VersionsBlock(model_version="m1", split_version="v1",
                                                 decisions_hash="sha256:x", git_sha="abc1234"),
                          classifier=ClassifierBlock(model_id="m", p_tb_raw=p, p_tb_cal=p),
                          detector=DetectorBlock(model_id="det"),
                          triage=TriageBlock(t_lower=0.1929, t_upper=0.7996, category_pre_link=tr["category_pre_link"],
                                             category_final=tr["category_final"]))

    def png(size):
        buf = io.BytesIO()
        Image.fromarray(np.zeros((size, size), dtype="uint8")).save(buf, format="PNG")
        return buf.getvalue()

    files = [UploadedFile(UploadedFileRec(file_id=str(i), name=f"f{i}.png", type="image/png", data=png(s)), None)
             for i, s in enumerate((40, 41, 42))]
    saved = d.run_case, d.uploader, d.OP_ROOT
    d.run_case, d.uploader, d.OP_ROOT = fake, lambda: files, Path(os.environ["P1_TEST_OP_ROOT"])
    try:
        d.main()
    finally:
        d.run_case, d.uploader, d.OP_ROOT = saved


def _open_thresholds(app):
    app.run()
    next(b for b in app.button if b.key == "go-thresholds").click().run()
    assert not app.exception and app.session_state["page"] == "thresholds"
    return app


def test_page_defaults_to_d23_and_logs_an_override_without_touching_stored_results(locked, tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    log = tmp_path / "predictions.jsonl"
    monkeypatch.setenv("P1_TEST_OP_ROOT", str(locked))
    monkeypatch.setenv("TB_LOG_PATH", str(log))
    app = _open_thresholds(AppTest.from_function(_page_script, default_timeout=120))
    slider = app.slider(key="thr-lower")
    assert slider.value == LOWER                                   # default equals D23 exactly
    shown = " ".join(m.value for m in app.markdown)
    assert "0.1929" in shown and "0.7996" in shown and "Sensitivity at locked" in shown
    assert next(b for b in app.button if b.key == "thr-log").disabled  # nothing to log at the locked value
    stored = {k: v.category for k, (_, v, _) in app.session_state["results"].items()}

    slider.set_value(0.35).run()
    assert not app.exception
    table = app.dataframe[0].value
    assert list(table["What-if category"]) .count("Not TB") == 2 and "yes" in list(table["Changes"])
    next(b for b in app.button if b.key == "thr-log").click().run()
    lines = [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 3 and {x["operating_point"] for x in lines} == {"user_override"}
    assert {x["t_lower"] for x in lines} == {0.35}
    assert {k: v.category for k, (_, v, _) in app.session_state["results"].items()} == stored
    assert any("Override logged for 3 cases" in s.value for s in app.success)


def test_page_says_so_when_d23_is_not_locked(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    _record(tmp_path, locked=False)
    monkeypatch.setenv("P1_TEST_OP_ROOT", str(tmp_path))
    app = _open_thresholds(AppTest.from_function(_page_script, default_timeout=120))
    assert not app.slider
    assert "No locked operating point yet" in " ".join(m.value for m in app.markdown)
