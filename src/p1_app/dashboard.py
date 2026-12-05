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
from io import BytesIO
from pathlib import Path

import streamlit as st
from PIL import Image

from p1_app.styles import CSS
from p1_app.view import (NOT_ANALYSED, NOT_REVIEWED_BANNER, PROVIDERS_REVIEWED, STATUS, CaseView, counts,
                         locked_thresholds, summarise, worklist)
from p4_pipeline.api import run_case
from tbcore.disclaimer import DISCLAIMER_TEXT, SCOPE_HONESTY_TEXT, WHO_TARGET_INFO

ALLOWED = ["png", "jpg", "jpeg", "dcm"]
STAGE_GLYPH = {"ok": "✓", "warn": "!", "fail": "✕", "skipped": "–", "missing": "?"}
STAGE_WORD = {"ok": "returned", "warn": "check", "fail": "stopped here", "skipped": "not reached",
              "missing": "not reported"}
NO_VERDICT = {"UNREADABLE": "Unreadable", "REJECTED_GATE": "Rejected by gate"}
WARN_ICON = ('<svg width="20" height="20" viewBox="0 0 24 24" aria-hidden="true" fill="none" '
             'stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
             '<path d="M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"/>'
             '<path d="M12 9v4"/><path d="M12 17h.01"/></svg>')
MARK = '<div class="tb-mark" aria-hidden="true"><i></i></div>'
DASH = '<span class="tb-dash">—</span>'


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
    return st.file_uploader("Add chest radiographs", type=ALLOWED, accept_multiple_files=True,
                            help="PNG, JPEG or DICOM. Each file is analysed once per session.")


def _html(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


def esc(value: object) -> str:
    return html.escape(str(value))


def section(title: str, note: str) -> str:
    return (f'<div class="tb-section"><div class="h" role="heading" aria-level="2">{esc(title)}</div>'
            f'<span>{esc(note)}</span></div>')


def chip(style: dict[str, object], label: str | None = None) -> str:
    """Triage label: icon (shape colour) plus text (accessible ink) on a tint."""
    return (f'<span class="tb-chip" style="background:{style["tint"]};color:{style["ink"]};--chip-l:{style["line"]}">'
            f'<span class="tb-glyph" style="color:{style["color"]}" aria-hidden="true">{style["icon"]}</span>'
            f'{esc(label or style["label"])}</span>')


def result_text(v: CaseView) -> str:
    """The chip text: the category if the pipeline returned one, otherwise why there is none."""
    return str(v.style["label"]) if v.category is not None else NO_VERDICT.get(v.status, "No verdict")


# ---------------------------------------------------------------------------- page sections

def header() -> None:
    providers = ('<span class="tb-pill is-ok"><span class="d"></span>R4 providers <b>reviewed</b></span>'
                 if PROVIDERS_REVIEWED else
                 '<span class="tb-pill is-alert"><span class="d"></span>R4 providers <b>not reviewed</b></span>')
    _html(f"""
<header class="tb-header">
  <div class="tb-brand">{MARK}
    <div><h1 class="tb-product">TB screening &amp; triage</h1>
      <div class="tb-tagline">Chest X-ray decision support. Every case runs through the R4 pipeline.</div></div>
  </div>
  <div class="tb-pills">{providers}
    <span class="tb-pill is-teal"><span class="d"></span>Thresholds <b>locked</b></span>
    <span class="tb-pill is-sky"><span class="d"></span>Decision support <b>only</b></span></div>
</header>""")
    if not PROVIDERS_REVIEWED:
        _html(f'<div class="tb-alert" role="note" aria-label="Safety notice">{WARN_ICON}<div>'
              f'<strong>Not for clinical or study use.</strong><span>{esc(NOT_REVIEWED_BANNER)}</span></div></div>')


def process(n_files: int, views: list[CaseView], running: bool) -> str:
    """Three connected steps (upload, R4 analysis, worklist review), each with its current state."""
    analysed = sum(v.category is not None for v in views)
    if n_files == 0:
        steps = [("is-active", "1", "Upload", "Add one or more radiographs"),
                 ("", "2", "Analyse with R4", "Waiting for files"),
                 ("", "3", "Review worklist", "Most urgent first")]
    else:
        files = f"{n_files} file{'s' if n_files != 1 else ''} added"
        if running:
            second = ("is-active", "2", "Analyse with R4", "Running the pipeline")
        elif analysed == 0:
            second = ("is-attention", "!", "Analyse with R4", "No case returned a verdict")
        else:
            second = ("is-done", "✓", "Analyse with R4", f"{analysed} of {len(views)} with a verdict")
        listed = f"{len(views)} case{'s' if len(views) != 1 else ''} listed"
        third = ("is-active" if views and not running else "", "3", "Review worklist",
                 listed if views else "Most urgent first")
        steps = [("is-done", "✓", "Upload", files), second, third]
    items = "".join(f'<li class="tb-step {cls}"><span class="tb-node" aria-hidden="true">{node}</span>'
                    f'<div class="tb-step-body"><div class="tb-step-title">{esc(title)}</div>'
                    f'<div class="tb-step-note">{esc(note)}</div></div></li>'
                    for cls, node, title, note in steps)
    return f'<ol class="tb-steps" aria-label="Workflow">{items}</ol>'


def empty_state() -> None:
    rows = "".join(f'<div style="--lg-c:{s["color"]}">{chip(s)}<span>{esc(desc)}</span></div>' for s, desc in [
        (STATUS["TB"], "high priority for confirmatory testing"),
        (STATUS["REFER"], "indeterminate, needs expert review"),
        (STATUS["NOT_TB"], "screened out"),
        (NOT_ANALYSED, "unreadable or rejected by the input gate")])
    _html(f"""
<div class="tb-card"><div class="tb-empty">
  <div class="tb-empty-info"><div class="h" role="heading" aria-level="2">No cases yet</div>
    <p>Upload chest radiographs in the area above. A batch is analysed file by file and listed most urgent
       first.</p>
    <p>Uploads are written to a private temporary file and deleted as soon as the pipeline returns.</p></div>
  <div class="tb-legend" aria-label="Triage categories">{rows}</div>
</div></div>""")


def tiles(views: list[CaseView]) -> str:
    c = counts(views)
    cells = [f'<div class="tb-tile is-total"><div class="lab">Cases</div><div class="val">{len(views):,}</div></div>']
    for key, style in [*STATUS.items(), ("NONE", NOT_ANALYSED)]:
        cells.append(f'<div class="tb-tile" style="--tile-c:{style["color"]};--tile-t:{style["tint"]}">'
                     f'<div class="lab"><span class="ic" aria-hidden="true">{style["icon"]}</span>'
                     f'{esc(style["label"])}</div>'
                     f'<div class="val">{c[key]:,}</div></div>')
    return f'<div class="tb-tiles">{"".join(cells)}</div>'


def worklist_table(rows: list[dict[str, object]], views: list[CaseView], selected: int | None = None) -> str:
    """Semantic worklist table. ``selected`` is the row position of the case open below (highlighted)."""
    body = []
    for pos, r in enumerate(rows):
        v = views[int(r["key"])]
        s = v.style
        p = r["TB probability"]
        prob = DASH if p is None else (
            f'<div class="tb-prob"><div class="bar"><i style="width:{float(p) * 100:.1f}%;--bar-c:{s["color"]}">'
            f'</i></div>'
            f'<span class="v">{float(p) * 100:.1f}%</span></div>')
        lesions = DASH if r["Lesions"] is None else str(r["Lesions"])
        ms = r["Time (ms)"]
        time = DASH if ms is None else f"{int(ms):,} ms"
        is_sel = pos == selected
        tag = '<span class="tb-selected-tag">Open</span>' if is_sel else ""
        body.append(f'<tr data-priority="{s["key"]}"{" class=is-selected aria-current=true" if is_sel else ""}>'
                    f'<td class="rank" style="--stripe:{s["color"]}">{r["#"]}</td>'
                    f'<td>{chip(s, result_text(v))}</td>'
                    f'<td class="file" title="{esc(r["File"])}">{esc(r["File"])}{tag}</td>'
                    f'<td>{prob}</td><td class="num opt">{lesions}</td><td class="num opt">{time}</td></tr>')
    return ('<div class="tb-table-wrap" role="region" aria-label="Worklist" tabindex="0"><table class="tb-table">'
            '<caption class="tb-sr">Worklist, most urgent first</caption><thead><tr>'
            '<th scope="col">#</th><th scope="col">Result</th><th scope="col">File</th>'
            '<th scope="col">TB probability</th><th scope="col" class="num opt">Lesions</th>'
            f'<th scope="col" class="num opt">Time</th></tr></thead><tbody>{"".join(body)}</tbody></table></div>')


def meter(v: CaseView) -> str:
    """The three locked zones as returned, with a marker at the returned calibrated probability."""
    lo, hi = v.thresholds or (0.0, 1.0)
    zones = [(lo, STATUS["NOT_TB"]["color"]), (hi - lo, STATUS["REFER"]["color"]),
             (1 - hi, STATUS["TB"]["color"])]
    bars = "".join(f'<span style="flex:{max(w, 0):.4f};background:{c};opacity:.32"></span>' for w, c in zones)
    marker, label = "", f"Not TB below {lo:.2f}, TB at or above {hi:.2f}"
    if v.probability is not None:
        p = min(max(v.probability, 0.0), 1.0) * 100
        marker = f'<div class="tb-marker" style="left:{p:.2f}%"></div>'
        label = f"Calibrated probability {v.probability * 100:.1f} percent; {label}"
    return (f'<div class="tb-meter" role="img" aria-label="{esc(label)}">{bars}{marker}</div>'
            f'<div class="tb-scale" aria-hidden="true"><span style="left:0;transform:none">0</span>'
            f'<span style="left:{lo * 100:.2f}%">{lo:.2f}</span><span style="left:{hi * 100:.2f}%">{hi:.2f}</span>'
            f'<span style="left:100%;transform:translateX(-100%)">1</span></div>'
            f'<div class="tb-zones" aria-hidden="true"><span class="z-nottb">Not TB &lt; {lo:.2f}</span>'
            f'<span class="z-refer">Refer</span><span class="z-tb">TB ≥ {hi:.2f}</span></div>')


def verdict_card(v: CaseView) -> str:
    s = v.style
    hero = ""
    if v.probability is not None:
        hero = (f'<div class="tb-hero"><span class="v">{v.probability * 100:.1f}%</span>'
                f'<span class="l">calibrated TB probability, as returned by the pipeline</span></div>{meter(v)}')
    notes = [d for d in v.details if not d.startswith(("Calibrated TB probability", "Operating thresholds"))]
    items = "".join(f"<li>{esc(d)}</li>" for d in notes)
    return (f'<section class="tb-card tb-verdict" style="--accent-c:{s["color"]};--accent-t:{s["tint"]};'
            f'--accent-i:{s["ink"]}" aria-label="Triage result">'
            f'<div class="head">{chip(s, result_text(v))}<span class="case-id">{esc(v.case_id)}</span></div>'
            f'<div class="headline">{esc(v.headline)}</div>{hero}'
            f'{f"<ul class=tb-notes>{items}</ul>" if items else ""}</section>')


def trace_card(v: CaseView) -> str:
    items = "".join(
        f'<li class="is-{s["state"]}"><span class="n" aria-hidden="true">{STAGE_GLYPH[s["state"]]}</span>'
        f'<span class="t">{esc(s["name"])}<span class="tb-sr">: {STAGE_WORD[s["state"]]}</span></span>'
        f'<span class="s">{esc(s["note"] or STAGE_WORD[s["state"]])}</span></li>' for s in v.stages)
    return (f'<section class="tb-card" aria-label="Pipeline stages"><h4>Pipeline stages</h4>'
            f'<ol class="tb-trace">{items}</ol></section>')


def case_detail(name: str, data: bytes, v: CaseView) -> None:
    left, right = st.columns([1.05, 1], gap="large")
    with left:
        has_overlay = bool(v.overlay_path and Path(v.overlay_path).exists())
        tabs = st.tabs(["Radiograph", "Explanation overlay"] if has_overlay else ["Radiograph"])
        with tabs[0]:
            if Path(name).suffix.lower() == ".dcm":
                _html('<div class="tb-placeholder"><div><b>DICOM preview not shown</b><br>'
                      'The pipeline read the file directly.</div></div>')
            else:
                try:
                    st.image(Image.open(BytesIO(data)), use_container_width=True)
                except Exception:  # unreadable uploads have no preview; the result card says why
                    _html('<div class="tb-placeholder"><div><b>No preview</b><br>'
                          'The file could not be opened as an image.</div></div>')
            _html(f'<div class="tb-figure-cap"><code>{esc(name)}</code><span>{len(data) / 1024:,.0f} KB</span></div>')
        if has_overlay:
            with tabs[1]:
                st.image(v.overlay_path, use_container_width=True)
    with right:
        _html(verdict_card(v))
        _html(trace_card(v))
        if v.boxes:
            st.markdown("**Detected lesions** · box coordinates as returned by the detector")
            st.dataframe([{"x1": b["xyxy"][0], "y1": b["xyxy"][1], "x2": b["xyxy"][2], "y2": b["xyxy"][3],
                           "score": b["score"]} for b in v.boxes], hide_index=True, use_container_width=True)
        with st.expander("Provenance and timing"):
            st.dataframe([{"field": k, "value": str(val)} for k, val in
                          {"case_id": v.case_id, "status": v.status, **v.provenance}.items()],
                         hide_index=True, use_container_width=True)
            st.dataframe([{"step": k, "ms": val} for k, val in v.timing_ms.items()], hide_index=True,
                         use_container_width=True)


def sidebar(views: list[CaseView]) -> None:
    with st.sidebar:
        _html(f'<div class="tb-side-brand">{MARK}<div><b>TB triage</b><span>BAI506 mini project</span></div></div>')
        c = counts(views)
        _html('<div class="tb-side"><h5>Session</h5><div class="tb-panel"><dl class="tb-kv">'
              f'<dt>Cases</dt><dd>{len(views)}</dd><dt>TB priority</dt><dd class="is-tb">{c["TB"]}</dd>'
              f'<dt>With a verdict</dt><dd class="is-ok">{len(views) - c["NONE"]}</dd>'
              f'<dt>Not analysed</dt><dd class="is-none">{c["NONE"]}</dd></dl></div></div>')
        if st.button("Clear results", use_container_width=True, disabled=not views,
                     help="Forget this session's results. Files in the upload area are analysed again."):
            st.session_state.pop("results", None)
            st.rerun()
        lo_hi = locked_thresholds(views)
        thresholds = (f'<dl class="tb-kv"><dt>Lower (Not TB below)</dt><dd>{lo_hi[0]:.2f}</dd>'
                      f'<dt>Upper (TB at or above)</dt><dd>{lo_hi[1]:.2f}</dd></dl>' if lo_hi else
                      '<p>Shown once a case returns a verdict.</p>')
        _html(f'<div class="tb-side"><h5>Operating thresholds</h5><div class="tb-panel">{thresholds}'
              '<span class="tb-lock">🔒 Locked, read-only</span></div>'
              '<p>From the locked decisions, as returned by the pipeline. They cannot be changed here.</p>'
              f'<h5>Intended use</h5><p>{esc(WHO_TARGET_INFO)}</p></div>')


def main() -> None:
    st.set_page_config(page_title="TB triage decision support", page_icon="\U0001fa7b", layout="wide")
    _html(CSS)

    results: dict[str, tuple[str, CaseView]] = st.session_state.setdefault("results", {})
    header()
    stepper = st.empty()
    uploads = uploader() or []

    # Each distinct file is analysed once per session (keyed by its SHA-256), so reruns do not repeat R4.
    files: dict[str, tuple[str, bytes]] = {}
    for u in uploads:
        data = u.getvalue()
        files.setdefault(hashlib.sha256(data).hexdigest(), (u.name, data))
    todo = [(k, f) for k, f in files.items() if k not in results]
    if todo:
        stepper.markdown(process(len(files), [results[k][1] for k in files if k in results], True),
                         unsafe_allow_html=True)
        progress = st.progress(0.0, text=f"Analysing 1 of {len(todo)}: {todo[0][1][0]}")
        for n, (k, (name, data)) in enumerate(todo, start=1):
            progress.progress((n - 1) / len(todo), text=f"Analysing {n} of {len(todo)}: {name}")
            results[k] = (name, summarise(analyse(data, name)))
        progress.empty()

    keys = list(files)
    cases = [results[k] for k in keys]
    views = [v for _, v in cases]
    stepper.markdown(process(len(files), views, False), unsafe_allow_html=True)
    sidebar(views)

    if not cases:
        empty_state()
    else:
        _html(tiles(views))
        rows = worklist(cases)
        # The open case is read before the table is drawn so its row can be highlighted; changing the
        # selection reruns the page.
        current = st.session_state.get("open_case", 0)
        current = current if isinstance(current, int) and 0 <= current < len(rows) else 0
        st.session_state["open_case"] = current
        _html(section("Worklist", "Most urgent first: TB, Refer, Not TB, then cases without a verdict")
              + worklist_table(rows, views, selected=current))
        _html(section("Case review", "Choose a case from the worklist"))
        labels = [f'{r["#"]}. {result_text(views[int(r["key"])])} · {r["File"]}' for r in rows]
        pick = st.selectbox("Open case", range(len(rows)), format_func=lambda i: labels[i], key="open_case")
        chosen = int(rows[pick]["key"])
        name, v = cases[chosen]
        case_detail(name, files[keys[chosen]][1], v)

    disclaimer = views[0].disclaimer if views else DISCLAIMER_TEXT
    _html(f'<footer class="tb-foot"><strong>{esc(disclaimer)}</strong><span>{esc(SCOPE_HONESTY_TEXT)}</span></footer>')


if __name__ == "__main__":
    main()
