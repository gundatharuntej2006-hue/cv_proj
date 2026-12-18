"""P1-15: the decision-support banner and the scope-honesty text are on every dashboard page
(headless AppTest; R4 replaced by a fake that returns triaged synthetic results)."""

import html

import pytest

from tbcore.disclaimer import DISCLAIMER_TEXT, SCOPE_HONESTY_TEXT


def _script():
    import io

    import numpy as np
    from PIL import Image
    from streamlit.runtime.uploaded_file_manager import UploadedFile, UploadedFileRec

    import p1_app.dashboard as d
    from tbcore.schemas import (CaseResult, ClassifierBlock, DetectedBox, DetectorBlock, InputBlock, TriageBlock,
                                VersionsBlock)

    def fake(path):
        n = len(open(path, "rb").read())
        p = {0: 0.9, 1: 0.5, 2: 0.1}[n % 3]
        cat = "TB" if p > 0.8 else "REFER" if p > 0.2 else "NOT_TB"
        return CaseResult(case_id=f"c{n}", input=InputBlock(), versions=VersionsBlock(),
                          classifier=ClassifierBlock(model_id="m", p_tb_raw=p, p_tb_cal=p),
                          detector=DetectorBlock(model_id="det", n_lesions=1,
                                                 boxes=[DetectedBox(xyxy=[1, 2, 30, 40], score=0.5)]),
                          triage=TriageBlock(t_lower=0.2, t_upper=0.8, category_pre_link=cat, category_final=cat))

    def png(size):
        buf = io.BytesIO()
        Image.fromarray(np.zeros((size, size), dtype="uint8")).save(buf, format="PNG")
        return buf.getvalue()

    files = [UploadedFile(UploadedFileRec(file_id=str(i), name=f"f{i}.png", type="image/png", data=png(s)), None)
             for i, s in enumerate((40, 41, 42))]
    saved = d.run_case, d.uploader
    d.run_case, d.uploader = fake, lambda: files
    try:
        d.main()
    finally:
        d.run_case, d.uploader = saved


def _shown(app):
    return " ".join(m.value for m in app.markdown)


def _assert_banners(app, page):
    assert not app.exception, page
    assert app.session_state["page"] == page
    shown = _shown(app)
    assert "Decision support only" in shown and DISCLAIMER_TEXT in shown, page
    assert html.escape(SCOPE_HONESTY_TEXT) in shown, page


@pytest.fixture(scope="module")
def app():
    from streamlit.testing.v1 import AppTest
    a = AppTest.from_function(_script, default_timeout=120)
    a.run()
    return a


def test_banner_and_scope_on_every_page(app):
    from p1_app import dashboard
    _assert_banners(app, "results")                       # the batch lands on Results
    next(b for b in app.button if b.key.startswith("open-")).click().run()
    _assert_banners(app, "case")
    for key in dashboard.PAGES:                           # every sidebar page
        next(b for b in app.button if b.key == f"go-{key}").click().run()
        _assert_banners(app, key)


@pytest.mark.parametrize("fixture", ["01_tb_positive", "04_link_fired", "05_rejected_gate", "06_unreadable"])
def test_case_pdf_is_built_by_r3_for_every_outcome(fixture):
    """upload -> worklist -> PDF: the case page offers R3's one-page report (P3 make_pdf_with_original)."""
    import io
    import json
    from pathlib import Path

    import numpy as np
    from PIL import Image

    from p1_app import dashboard
    from p1_app.view import summarise
    from tbcore.schemas import CaseResult

    repo = Path(__file__).resolve().parents[1]
    data = json.loads((repo / "mock/fixtures/case_results" / f"{fixture}.json").read_text(encoding="utf-8"))
    v = summarise(CaseResult.model_validate(data))
    buf = io.BytesIO()
    Image.fromarray(np.full((600, 500), 90, dtype="uint8")).save(buf, format="PNG")
    pdf = dashboard.build_pdf("x.png", buf.getvalue(), v)
    assert pdf is not None and pdf.startswith(b"%PDF")
    assert dashboard.build_pdf("scan.dcm", b"not a dicom", v).startswith(b"%PDF")  # no preview: overlay-only


def test_footer_uses_the_single_source_text():
    from p1_app import dashboard
    out = dashboard.footer(DISCLAIMER_TEXT)
    assert DISCLAIMER_TEXT in out and html.escape(SCOPE_HONESTY_TEXT) in out
