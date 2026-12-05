"""P1 clinician triage dashboard (Streamlit), built on the R4 runtime API.

    streamlit run src/p1_app/dashboard.py

Every case goes through ``p4_pipeline.api.run_case`` (R4), and the dashboard shows the returned
``CaseResult`` (C14) through ``p1_app.view``. It never calls pipeline internals, and it does not let the
user change thresholds: those come from the locked decisions and are shown read-only.
Results are only as real as the R4 providers behind ``run_case`` (P4 review pending).
"""

from __future__ import annotations

import hashlib
import html
import os
import tempfile
from pathlib import Path

import streamlit as st
from PIL import Image

from p1_app.view import NOT_REVIEWED_BANNER, PROVIDERS_REVIEWED, STATUS, CaseView, counts, summarise, worklist
from p4_pipeline.api import run_case
from tbcore.disclaimer import SCOPE_HONESTY_TEXT, WHO_TARGET_INFO

ALLOWED = ["png", "jpg", "jpeg", "dcm"]

CSS = """
<style>
:root { --ink: #191919; --ink-2: #666666; --line: #e7e7e7; --card: #ffffff; --wash: #f6f7f9; }
.block-container { padding-top: 3.4rem; max-width: 1280px; }
header[data-testid="stHeader"] { background: transparent; }
h4 { margin-top: .6rem !important; }
.tb-header { display: flex; justify-content: space-between; align-items: flex-end; gap: 1rem;
             border-bottom: 1px solid var(--line); padding-bottom: .9rem; margin-bottom: 1rem; }
.tb-title { font-size: 1.75rem; line-height: 1.2; font-weight: 650; color: var(--ink); letter-spacing: -.01em; margin: 0; }
.tb-sub { color: var(--ink-2); font-size: .92rem; margin-top: .2rem; }
.tb-pill { display: inline-block; border: 1px solid var(--line); border-radius: 999px; padding: .18rem .7rem;
           font-size: .78rem; color: var(--ink-2); background: var(--card); margin-left: .35rem; white-space: nowrap; }
.tb-pill b { color: var(--ink); font-weight: 600; }
.tb-banner { border: 1px solid #f3c2c2; background: #fdf2f2; color: #8a1f1f; border-radius: 10px;
             padding: .7rem 1rem; font-size: .9rem; margin-bottom: 1rem; }
.tb-banner b { color: #6e1414; }
.tb-card { background: var(--card); border: 1px solid var(--line); border-radius: 12px; padding: 1rem 1.15rem; }
.tb-tiles { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: .75rem; margin: .4rem 0 1.1rem; }
.tb-tile { background: var(--card); border: 1px solid var(--line); border-radius: 12px; padding: .8rem 1rem; }
.tb-tile .lab { color: var(--ink-2); font-size: .8rem; display: flex; align-items: center; gap: .4rem; }
.tb-tile .val { color: var(--ink); font-size: 1.7rem; font-weight: 600; line-height: 1.2; margin-top: .15rem; }
.tb-dot { width: .6rem; height: .6rem; border-radius: 50%; display: inline-block; }
.tb-verdict { border-left: 6px solid var(--accent); }
.tb-chip { display: inline-flex; align-items: center; gap: .4rem; font-weight: 650; font-size: 1.05rem;
           color: var(--ink); }
.tb-chip .sw { color: var(--accent); font-size: 1.1rem; }
.tb-headline { color: var(--ink-2); font-size: .9rem; margin-top: .15rem; }
.tb-hero { font-size: 2.6rem; font-weight: 650; color: var(--ink); line-height: 1; margin-top: .9rem; }
.tb-hero-lab { color: var(--ink-2); font-size: .8rem; margin-top: .25rem; }
.tb-meter { position: relative; height: 10px; border-radius: 999px; margin: 1.2rem 0 .35rem; display: flex;
            gap: 2px; }
.tb-meter span { height: 100%; }
.tb-meter span:first-child { border-radius: 999px 0 0 999px; }
.tb-meter span:last-child { border-radius: 0 999px 999px 0; }
.tb-marker { position: absolute; top: -5px; width: 4px; height: 20px; border-radius: 2px; background: var(--ink);
             box-shadow: 0 0 0 2px #fff; transform: translateX(-2px); }
.tb-scale { position: relative; height: 1.1rem; color: var(--ink-2); font-size: .74rem; }
.tb-scale span { position: absolute; transform: translateX(-50%); white-space: nowrap; }
.tb-zones { display: flex; justify-content: space-between; color: var(--ink-2); font-size: .74rem;
            margin-top: .1rem; }
.tb-list { margin: .9rem 0 0; padding-left: 1.05rem; color: var(--ink); font-size: .88rem; }
.tb-list li { margin: .18rem 0; }
.tb-empty { text-align: left; }
.tb-steps { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: .75rem; margin-top: .8rem; }
.tb-step .n { color: var(--ink-2); font-size: .78rem; }
.tb-step .t { color: var(--ink); font-weight: 600; margin: .15rem 0 .2rem; }
.tb-step .d { color: var(--ink-2); font-size: .85rem; }
.tb-legend { display: flex; gap: 1.1rem; flex-wrap: wrap; color: var(--ink-2); font-size: .82rem; margin-top: .9rem; }
.tb-legend span { display: inline-flex; align-items: center; gap: .35rem; }
.tb-foot { border-top: 1px solid var(--line); margin-top: 1.6rem; padding-top: .8rem; color: var(--ink-2);
           font-size: .8rem; }
.tb-foot b { color: var(--ink); }
.tb-placeholder { background: var(--wash); border: 1px dashed #cfd3d8; border-radius: 12px; padding: 2.2rem 1rem;
                  text-align: center; color: var(--ink-2); font-size: .88rem; }
</style>
"""


def analyse(data: bytes, name: str):
    """Write the upload to a private temporary file, run R4 on it and remove the file afterwards."""
    suffix = Path(name).suffix.lower() or ".png"
    fd, tmp = tempfile.mkstemp(suffix=suffix, prefix="p1_dashboard_")
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
        return run_case(tmp)
    finally:
        Path(tmp).unlink(missing_ok=True)


def uploader():
    return st.file_uploader("Chest radiographs (PNG, JPEG or DICOM)", type=ALLOWED, accept_multiple_files=True)


def _html(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


def header() -> None:
    state = "reviewed" if PROVIDERS_REVIEWED else "not reviewed"
    _html(f"""
<div class="tb-header">
  <div><div class="tb-title">TB screening &amp; triage</div>
       <div class="tb-sub">Chest X-ray decision support · every case runs through the R4 pipeline</div></div>
  <div><span class="tb-pill">Thresholds <b>locked</b></span>
       <span class="tb-pill">R4 providers <b>{state}</b></span>
       <span class="tb-pill">Decision support <b>only</b></span></div>
</div>""")
    if not PROVIDERS_REVIEWED:
        _html(f'<div class="tb-banner"><b>Not for clinical or study use.</b> {html.escape(NOT_REVIEWED_BANNER)}</div>')


def legend() -> str:
    items = "".join(f'<span><span style="color:{s["color"]}">{s["icon"]}</span>{s["label"]}</span>'
                    for s in STATUS.values())
    return f'<div class="tb-legend">{items}<span><span style="color:#8a8a8a">○</span>Not analysed ' \
           f'(unreadable or rejected by the gate)</span></div>'


def empty_state() -> None:
    _html(f"""
<div class="tb-card tb-empty">
  <div class="tb-chip">Upload chest radiographs to build a worklist</div>
  <div class="tb-headline">PNG, JPEG or DICOM. One file or a whole batch: use the panel on the left.</div>
  <div class="tb-steps">
    <div class="tb-card tb-step"><div class="n">1</div><div class="t">Upload</div>
      <div class="d">Files are written to a private temporary file and deleted right after analysis.</div></div>
    <div class="tb-card tb-step"><div class="n">2</div><div class="t">R4 pipeline</div>
      <div class="d">Standardise, quality and OOD gate, lung crop, classifier, detector, triage.</div></div>
    <div class="tb-card tb-step"><div class="n">3</div><div class="t">Worklist</div>
      <div class="d">Most urgent first: TB, then Refer, then Not TB. Open any case for details.</div></div>
  </div>
  {legend()}
</div>""")


def tiles(views: list[CaseView]) -> None:
    c = counts(views)
    cells = [("Cases", len(views), None)]
    cells += [(s["label"], c[k], s["color"]) for k, s in STATUS.items()]
    cells += [("Not analysed", c["NONE"], "#8a8a8a")]
    body = "".join(
        f'<div class="tb-tile"><div class="lab">'
        f'{f"<span class=tb-dot style=background:{color}></span>" if color else ""}{label}</div>'
        f'<div class="val">{value:,}</div></div>' for label, value, color in cells)
    _html(f'<div class="tb-tiles">{body}</div>')


def meter(v: CaseView) -> str:
    """Probability bar: the three locked zones, with a marker at the returned calibrated probability."""
    lo, hi = v.thresholds or (0.0, 1.0)
    zones = [(lo, STATUS["NOT_TB"]["color"]), (hi - lo, STATUS["REFER"]["color"]), (1 - hi, STATUS["TB"]["color"])]
    bars = "".join(f'<span style="flex:{max(w, 0):.4f};background:{c};opacity:.35"></span>' for w, c in zones)
    marker = ""
    if v.probability is not None:
        p = min(max(v.probability, 0.0), 1.0) * 100
        marker = f'<div class="tb-marker" style="left:{p:.2f}%"></div>'
    return (f'<div class="tb-meter">{bars}{marker}</div>'
            f'<div class="tb-scale"><span style="left:0;transform:none">0</span>'
            f'<span style="left:{lo * 100:.2f}%">{lo:.2f}</span><span style="left:{hi * 100:.2f}%">{hi:.2f}</span>'
            f'<span style="left:100%;transform:translateX(-100%)">1</span></div>'
            f'<div class="tb-zones"><span>Not TB below {lo:.2f}</span><span>Refer between</span>'
            f'<span>TB at or above {hi:.2f}</span></div>')


def verdict_card(v: CaseView) -> None:
    s = v.style
    details = [d for d in v.details if not d.startswith(("Calibrated TB probability", "Operating thresholds"))]
    hero = ""
    if v.probability is not None:
        hero = (f'<div class="tb-hero">{v.probability * 100:.1f}%</div>'
                f'<div class="tb-hero-lab">Calibrated TB probability, as returned by the pipeline</div>{meter(v)}')
    items = "".join(f"<li>{html.escape(d)}</li>" for d in details)
    _html(f"""
<div class="tb-card tb-verdict" style="--accent:{s['color']}">
  <div class="tb-chip"><span class="sw">{s['icon']}</span>{html.escape(str(s['label']))}</div>
  <div class="tb-headline">{html.escape(v.headline)}</div>
  {hero}
  {f'<ul class="tb-list">{items}</ul>' if items else ''}
</div>""")


def case_detail(name: str, data: bytes, v: CaseView) -> None:
    left, right = st.columns([1.05, 1], gap="large")
    with left:
        is_dicom = Path(name).suffix.lower() == ".dcm"
        has_overlay = bool(v.overlay_path and Path(v.overlay_path).exists())
        tabs = st.tabs(["Radiograph", "Explanation overlay"] if has_overlay else ["Radiograph"])
        with tabs[0]:
            if is_dicom:
                _html('<div class="tb-placeholder">DICOM preview is not shown in the browser.<br>'
                      'The pipeline read the file directly.</div>')
            else:
                try:
                    from io import BytesIO
                    st.image(Image.open(BytesIO(data)), caption=name, use_container_width=True)
                except Exception:  # an unreadable upload has no preview; the verdict card says why
                    _html('<div class="tb-placeholder">No preview: the file could not be opened as an image.</div>')
        if has_overlay:
            with tabs[1]:
                st.image(v.overlay_path, use_container_width=True)
    with right:
        verdict_card(v)
        if v.boxes:
            st.markdown("**Detected lesions** (box coordinates as returned by the detector)")
            st.dataframe([{"x1": b["xyxy"][0], "y1": b["xyxy"][1], "x2": b["xyxy"][2], "y2": b["xyxy"][3],
                           "score": b["score"]} for b in v.boxes], hide_index=True, use_container_width=True)
        with st.expander("Provenance and timing"):
            st.dataframe([{"field": k, "value": str(val)} for k, val in
                          {"case_id": v.case_id, "status": v.status, **v.provenance}.items()],
                         hide_index=True, use_container_width=True)
            st.dataframe([{"step": k, "ms": val} for k, val in v.timing_ms.items()], hide_index=True,
                         use_container_width=True)


def main() -> None:
    st.set_page_config(page_title="TB triage decision support", page_icon="\U0001fa7b", layout="wide")
    _html(CSS)

    with st.sidebar:
        st.markdown("### Cases")
        uploads = uploader()
        if st.button("Clear results", use_container_width=True):
            st.session_state.pop("results", None)
        st.caption("Operating thresholds come from the locked decisions and cannot be changed here.")
        st.caption(WHO_TARGET_INFO)

    header()
    if not uploads:
        empty_state()
        _html(f'<div class="tb-foot">{html.escape(SCOPE_HONESTY_TEXT)}</div>')
        return

    # Each file is analysed once per session (keyed by its SHA-256), so reruns do not repeat the pipeline.
    results: dict[str, tuple[str, CaseView]] = st.session_state.setdefault("results", {})
    files = [(u.name, u.getvalue()) for u in uploads]
    keys = [hashlib.sha256(data).hexdigest() for _, data in files]
    todo = [(k, f) for k, f in zip(keys, files) if k not in results]
    if todo:
        progress = st.progress(0.0, text="Running the triage pipeline (R4)...")
        for n, (k, (name, data)) in enumerate(todo, start=1):
            results[k] = (name, summarise(analyse(data, name)))
            progress.progress(n / len(todo), text=f"Analysed {n} of {len(todo)}")
        progress.empty()

    cases = [results[k] for k in keys]
    tiles([v for _, v in cases])

    st.markdown("#### Worklist")
    rows = worklist(cases)
    st.dataframe(rows, hide_index=True, use_container_width=True,
                 column_order=["#", "Result", "File", "TB probability", "Lesions", "Time (ms)"],
                 column_config={
                     "#": st.column_config.NumberColumn(width="small"),
                     "TB probability": st.column_config.ProgressColumn(
                         "TB probability", min_value=0.0, max_value=1.0, format="percent"),
                     "Lesions": st.column_config.NumberColumn(format="%d"),
                 })

    st.markdown("#### Case")
    labels = [f'{r["#"]}. {r["Result"]} · {r["File"]}' for r in rows]
    pick = st.selectbox("Open a case", range(len(rows)), format_func=lambda i: labels[i],
                        label_visibility="collapsed")
    chosen = rows[pick]["key"]
    name, v = cases[chosen]
    case_detail(name, files[chosen][1], v)

    _html(f'<div class="tb-foot"><b>{html.escape(v.disclaimer)}</b><br>{html.escape(SCOPE_HONESTY_TEXT)}</div>')


if __name__ == "__main__":
    main()
