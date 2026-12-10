"""P1 clinician triage dashboard (Streamlit), built on the R4 runtime API.

    streamlit run src/p1_app/dashboard.py

Every case goes through ``p4_pipeline.api.run_case`` (R4), and the dashboard shows the returned
``CaseResult`` (C14) through ``p1_app.view``. It never calls pipeline internals, and it does not let the
user change thresholds: those come from the locked decisions and are shown read-only.
Results are only as real as the R4 providers behind ``run_case`` (P4 review pending). Panels for outputs
that R4 does not return (a lung mask image, an explanation overlay) say so; they never show an example.
"""

from __future__ import annotations

import base64
import hashlib
import html
import json
import os
import re
import tempfile
from io import BytesIO
from pathlib import Path

import streamlit as st
from PIL import Image

from p1_app.styles import CSS
from p1_app.view import (NOT_ANALYSED, NOT_REVIEWED_BANNER, PROVIDER_HEADLINE, PROVIDERS_REVIEWED, STATUS,
                         CaseView, counts, locked_thresholds, summarise, worklist)
from tbcore.disclaimer import DISCLAIMER_TEXT, SCOPE_HONESTY_TEXT, WHO_TARGET_INFO


def run_case(path):
    """Call R4 ``p4_pipeline.api.run_case``. The import is deferred to the first analysis because
    it pulls in scipy via p4_stats (about 20 s cold); a module-level import kept the page blank
    until it finished."""
    from p4_pipeline.api import run_case as r4_run_case
    return r4_run_case(path)


ALLOWED = ["png", "jpg", "jpeg", "dcm"]
STAGE_GLYPH = {"ok": "✓", "warn": "!", "fail": "✕", "skipped": "–", "missing": "?"}
STAGE_WORD = {"ok": "returned", "warn": "check", "fail": "stopped here", "skipped": "not reached",
              "missing": "not reported"}
NO_VERDICT = {"UNREADABLE": "Unreadable", "REJECTED_GATE": "Rejected by gate"}
# Short badge beside the category: a paraphrase of the locked VERDICTS text in p1_app.view.
BADGE = {"TB": "High priority", "REFER": "Expert review", "NOT_TB": "Screened out"}
DASH = '<span class="tb-dash">—</span>'

# Line icons (24px grid, stroke = currentColor). Decorative: always paired with visible text.
ICONS = {
    "upload": '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><path d="m17 8-5-5-5 5"/><path d="M12 3v12"/>',
    "list": '<path d="M8 6h13M8 12h13M8 18h13M3.5 6h.01M3.5 12h.01M3.5 18h.01"/>',
    "file": '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><path d="M14 2v6h6M16 13H8M16 17H8M10 9H8"/>',
    "shield": '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><path d="m9 12 2 2 4-4"/>',
    "target": '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/><circle cx="12" cy="12" r="1.5"/>',
    "scan": '<path d="M3 7V5a2 2 0 0 1 2-2h2M17 3h2a2 2 0 0 1 2 2v2M21 17v2a2 2 0 0 1-2 2h-2M7 21H5a2 2 0 0 1-2-2v-2"/>'
            '<circle cx="12" cy="12" r="3.5"/>',
    "zap": '<path d="M13 2 3 14h9l-1 8 10-12h-9l1-8z"/>',
    "lock": '<rect x="4" y="11" width="16" height="10" rx="2"/><path d="M8 11V7a4 4 0 0 1 8 0v4"/>',
    "image": '<rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="9" cy="9" r="2"/>'
             '<path d="m21 15-3.1-3.1a2 2 0 0 0-2.8 0L6 21"/>',
    "gauge": '<path d="m12 14 4-4"/><path d="M3.3 19a10 10 0 1 1 17.4 0"/>',
    "lungs": '<path d="M9.5 6.5C6.5 6 3 9.5 3 15c0 3 1 5 3 5 2.5 0 3.5-1.5 3.5-4z"/>'
             '<path d="M14.5 6.5c3-.5 6.5 3 6.5 8.5 0 3-1 5-3 5-2.5 0-3.5-1.5-3.5-4z"/><path d="M12 3v7m0 0-2.5 2.5M12 10l2.5 2.5"/>',
    "clipboard": '<rect x="8" y="2" width="8" height="4" rx="1"/>'
                 '<path d="M16 4h2a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2h2"/><path d="M12 11v6M9 14h6"/>',
    "link": '<path d="M10 13a5 5 0 0 0 7.5.5l3-3a5 5 0 0 0-7-7l-1.7 1.7"/><path d="M14 11a5 5 0 0 0-7.5-.5l-3 3a5 5 0 0 0 7 7l1.7-1.7"/>',
    "info": '<circle cx="12" cy="12" r="10"/><path d="M12 16v-4M12 8h.01"/>',
    "flask": '<path d="M9 3h6M10 3v6L4.2 19.5A1 1 0 0 0 5.1 21h13.8a1 1 0 0 0 .9-1.5L14 9V3"/><path d="M7 15h10"/>',
    "alert": '<path d="M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"/>'
             '<path d="M12 9v4"/><path d="M12 17h.01"/>',
}

# Sidebar illustration: a local image asset only (never a remote URL). Place one file named
# ``sidebar_lungs.<ext>`` in src/p1_app/assets/ (see the README there); until then a labelled placeholder shows.
ASSET_DIR = Path(__file__).resolve().parent / "assets"
ANATOMY_TYPES = {".svg": "image/svg+xml", ".webp": "image/webp", ".png": "image/png", ".jpg": "image/jpeg",
                 ".jpeg": "image/jpeg"}


def anatomy_asset() -> Path | None:
    for ext in ANATOMY_TYPES:
        candidate = ASSET_DIR / f"sidebar_lungs{ext}"
        if candidate.is_file():
            return candidate
    return None


def anatomy_html() -> str:
    asset = anatomy_asset()
    if asset is None:
        return ('<figure class="tb-anatomy is-missing" aria-label="Lung illustration placeholder">'
                f'{icon("image", 26)}<b>Lung illustration</b>'
                '<span>Add <code>src/p1_app/assets/sidebar_lungs.png</code> (see the README there).</span></figure>')
    data = base64.b64encode(asset.read_bytes()).decode("ascii")
    return (f'<figure class="tb-anatomy"><img src="data:{ANATOMY_TYPES[asset.suffix.lower()]};base64,{data}" '
            'alt="Anatomical illustration of the human lungs"></figure>')


def icon(name: str, size: int = 20) -> str:
    return (f'<svg class="tb-ic" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
            f'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">{ICONS[name]}</svg>')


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
                            label_visibility="collapsed",
                            help="PNG, JPEG or DICOM. Each file is analysed once per session.")


def _html(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


def esc(value: object) -> str:
    return html.escape(str(value))


def section(title: str, note: str, anchor: str = "") -> str:
    ident = f' id="{anchor}"' if anchor else ""
    return (f'<div class="tb-section"{ident}><div class="h" role="heading" aria-level="2">{esc(title)}</div>'
            f'<span>{esc(note)}</span></div>')


def chip(style: dict[str, object], label: str | None = None) -> str:
    """Triage label: icon (shape colour) plus text (accessible ink) on a tint."""
    return (f'<span class="tb-chip" style="background:{style["tint"]};color:{style["ink"]};--chip-l:{style["line"]}">'
            f'<span class="tb-glyph" style="color:{style["color"]}" aria-hidden="true">{style["icon"]}</span>'
            f'{esc(label or style["label"])}</span>')


def result_text(v: CaseView) -> str:
    """The chip text: the category if the pipeline returned one, otherwise why there is none."""
    if v.category is not None:
        return str(v.style["label"])
    if v.headline == PROVIDER_HEADLINE:  # R4 stopped because a model is unavailable, not the gate
        return "Not analysed"
    return NO_VERDICT.get(v.status, "No verdict")


def accent(v: CaseView) -> str:
    s = v.style
    return f'--accent-c:{s["color"]};--accent-t:{s["tint"]};--accent-i:{s["ink"]};--accent-l:{s["line"]}'


def stage_map(v: CaseView) -> dict[str, dict[str, str]]:
    return {s["name"]: s for s in v.stages}


def stage_text(s: dict[str, str] | None) -> str:
    if s is None:
        return "not reported"
    return s["note"] or STAGE_WORD[s["state"]]


# ---------------------------------------------------------------------------- page sections

def header() -> None:
    providers = ('<span class="tb-pill is-ok"><span class="d"></span>R4 providers <b>reviewed</b></span>'
                 if PROVIDERS_REVIEWED else
                 '<span class="tb-pill is-alert"><span class="d"></span>R4 providers <b>not reviewed</b></span>')
    _html(f"""
<header class="tb-header" id="analysis">
  <div><h1 class="tb-product">New X-ray analysis</h1>
    <div class="tb-tagline">Upload chest X-rays to screen for TB. Each one runs through the R4 pipeline: quality gate,
      lung crop, classification, lesion detection and a triage category.</div></div>
  <div class="tb-pills">{providers}
    <span class="tb-pill is-teal"><span class="d"></span>Thresholds <b>locked</b></span>
    <span class="tb-pill is-sky"><span class="d"></span>Decision support <b>only</b></span></div>
</header>""")
    if not PROVIDERS_REVIEWED:
        _html(f'<div class="tb-alert" role="note" aria-label="Safety notice">{icon("alert", 22)}<div>'
              f'<strong>Not for clinical or study use.</strong><span>{esc(NOT_REVIEWED_BANNER)}</span></div></div>')


STEPS = [("Upload X-ray", ()),
         ("Preprocess", ("Quality and OOD gate", "Lung crop")),
         ("AI analysis", ("Classifier", "Detector")),
         ("Results", ("Triage",))]
STEP_NOTES = ["PNG, JPEG or DICOM", "Quality gate and lung crop", "Classification and detection", "Triage category"]


def _step_from_stages(v: CaseView, names: tuple[str, ...]) -> tuple[str, str]:
    """Combine the R4 stage states behind one step: stopped (fail), check (warn / not reported), done."""
    found = [s for s in v.stages if s["name"] in names]
    kinds = {s["state"] for s in found}
    if not found or kinds <= {"skipped"}:
        return "", "Not reached"
    for bad in ("fail", "warn", "missing"):
        hit = next((s for s in found if s["state"] == bad), None)
        if hit is not None:
            return "is-attention", f'{hit["name"]}: {stage_text(hit)}'
    return "is-done", " · ".join(stage_text(s) for s in found)


def process(n_files: int, v: CaseView | None, running: bool, open_name: str | None = None) -> str:
    """Four connected steps. With a batch, steps 2–4 show what R4 returned for the open case."""
    if n_files == 0:
        steps = [("is-active", "1", STEPS[0][0], "Add one or more radiographs")]
        steps += [("", str(i + 1), STEPS[i][0], STEP_NOTES[i]) for i in (1, 2, 3)]
    else:
        files = f"{n_files} file{'s' if n_files != 1 else ''} added"
        steps = [("is-done", "✓", STEPS[0][0], files)]
        if running or v is None:
            steps += [("is-active", "2", STEPS[1][0], "Running R4"), ("is-active", "3", STEPS[2][0], "Running R4"),
                      ("", "4", STEPS[3][0], STEP_NOTES[3])]
        else:
            for i in (1, 2):
                cls, note = _step_from_stages(v, STEPS[i][1])
                steps.append((cls, {"is-done": "✓", "is-attention": "!"}.get(cls, str(i + 1)), STEPS[i][0], note))
            if v.category is not None:
                steps.append(("is-done", "✓", STEPS[3][0], f"Triage: {result_text(v)}"))
            else:
                steps.append(("is-attention", "!", STEPS[3][0], f"No verdict: {result_text(v)}"))
    items = "".join(f'<li class="tb-step {cls}"><span class="tb-node" aria-hidden="true">{node}</span>'
                    f'<div class="tb-step-body"><div class="tb-step-title">{esc(title)}</div>'
                    f'<div class="tb-step-note" title="{esc(note)}">{esc(note)}</div></div></li>'
                    for cls, node, title, note in steps)
    cap = (f'<div class="tb-steps-cap">Pipeline for the open case: <code>{esc(open_name)}</code></div>'
           if open_name and not running else "")
    state = " is-running" if running else ""
    return (f'<div class="tb-steps-card{state}" aria-busy="{str(running).lower()}"><ol class="tb-steps" '
            f'aria-label="Workflow">{items}</ol>{cap}</div>')


def loading_card(n: int) -> str:
    """Shown only while R4 runs: the layout of the results card, without any values."""
    bars = "".join(f'<i style="width:{w}%"></i>' for w in (62, 88, 74))
    return (f'<div class="tb-loading" role="status" aria-live="polite"><div class="tb-loading-h">'
            f'<span class="tb-spinner" aria-hidden="true"></span><div><b>Analysing {n} radiograph'
            f'{"s" if n != 1 else ""} with R4</b><span>Quality gate, lung crop, classification, detection and '
            f'triage run for each file in turn.</span></div></div><div class="tb-skel" aria-hidden="true">'
            f'<div class="img"></div><div class="img"></div><div class="img"></div>'
            f'<div class="side">{bars}</div></div></div>')


def upload_heading() -> None:
    _html(f'<div class="tb-card-h"><span class="tb-card-ic">{icon("upload", 22)}</span><div>'
          '<div class="h" role="heading" aria-level="2">Upload chest radiographs</div>'
          '<span>PNG, JPEG or DICOM, one or many. Each file goes to a private temporary file that is deleted as '
          'soon as R4 returns.</span></div></div>')


def empty_state() -> None:
    rows = "".join(f'<div style="--lg-c:{s["color"]}">{chip(s)}<span>{esc(desc)}</span></div>' for s, desc in [
        (STATUS["TB"], "high priority for confirmatory testing"),
        (STATUS["REFER"], "indeterminate, needs expert review"),
        (STATUS["NOT_TB"], "screened out"),
        (NOT_ANALYSED, "unreadable or rejected by the input gate")])
    _html(f"""
<div class="tb-card tb-empty-card"><div class="tb-empty">
  <div class="tb-empty-info"><div class="h" role="heading" aria-level="2">No cases yet</div>
    <p>Add radiographs above. A batch is analysed file by file, listed most urgent first, and each case opens in
       an analysis view with the radiograph, the triage category and what every pipeline stage returned.</p></div>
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
    bars = "".join(f'<span style="flex:{max(w, 0):.4f};background:{c};opacity:.38"></span>' for w, c in zones)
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
    """Triage category card: category, badge, calibrated probability on the locked zones."""
    s = v.style
    badge = BADGE.get(v.category or "", "No verdict")
    score = ""
    if v.probability is not None:
        score = (f'<div class="tb-score"><div class="tb-score-l">TB probability <span>calibrated, as returned</span></div>'
                 f'<div class="tb-hero"><span class="v">{v.probability * 100:.1f}%</span></div>{meter(v)}</div>')
    return (f'<section class="tb-card tb-verdict" style="{accent(v)}" aria-label="Triage result">'
            f'<div class="tb-v-top"><span class="tb-v-icon">{icon("lungs", 28)}</span><div class="tb-v-body">'
            f'<div class="tb-v-lab">Triage category</div><div class="tb-v-row">'
            f'<span class="tb-v-cat"><span class="tb-glyph" aria-hidden="true">{s["icon"]}</span>{esc(result_text(v))}</span>'
            f'<span class="tb-badge">{esc(badge)}</span></div></div></div>{score}'
            f'<div class="tb-v-foot"><span>Case ID</span><code>{esc(v.case_id)}</code></div></section>')


def action_card(v: CaseView) -> str:
    return (f'<div class="tb-action"><span class="tb-card-ic">{icon("clipboard", 22)}</span><div>'
            f'<b>Triage action</b><span>{esc(v.headline)}</span></div></div>')


def findings_card(v: CaseView) -> str:
    """Key findings, one row per R4 stage, read from the returned blocks only."""
    st_ = stage_map(v)
    rows = [("scan", "Suspicious regions", st_.get("Detector")),
            ("image", "Image quality gate", st_.get("Quality and OOD gate")),
            ("lungs", "Lung crop", st_.get("Lung crop")),
            ("gauge", "Classifier", st_.get("Classifier")),
            ("file", "Input file", st_.get("Read input"))]
    out = []
    for ic, label, s in rows:
        state = s["state"] if s else "missing"
        out.append(f'<li class="is-{state}">{icon(ic, 18)}<span class="k">{esc(label)}</span>'
                   f'<span class="v">{esc(stage_text(s))}</span></li>')
    if any(d.startswith("Lesion link rule") for d in v.details):
        out.append(f'<li class="is-warn">{icon("link", 18)}<span class="k">Lesion link rule</span>'
                   f'<span class="v">changed the category</span></li>')
    return (f'<section class="tb-card tb-find" aria-label="Key findings"><h4>Key findings</h4>'
            f'<ul>{"".join(out)}</ul></section>')


def trace_card(v: CaseView) -> str:
    items = "".join(
        f'<li class="is-{s["state"]}"><span class="n" aria-hidden="true">{STAGE_GLYPH[s["state"]]}</span>'
        f'<span class="t">{esc(s["name"])}<span class="tb-sr">: {STAGE_WORD[s["state"]]}</span></span>'
        f'<span class="s">{esc(s["note"] or STAGE_WORD[s["state"]])}</span></li>' for s in v.stages)
    return (f'<section class="tb-card" aria-label="Pipeline stages"><h4>Pipeline stages</h4>'
            f'<ol class="tb-trace">{items}</ol></section>')


def case_tiles(v: CaseView) -> str:
    """This case's own figures (not model performance: no evaluated metrics are available here)."""
    total = v.timing_ms.get("total") if v.timing_ms else None
    lo_hi = v.thresholds
    cells = [("target", "—" if v.probability is None else f"{v.probability * 100:.1f}%", "TB probability (calibrated)"),
             ("scan", "—" if v.n_lesions is None else str(v.n_lesions), "Lesions detected"),
             ("zap", f"{int(total):,} ms" if total else "—", "Processing time (R4)"),
             ("lock", f"{lo_hi[0]:.2f} / {lo_hi[1]:.2f}" if lo_hi else "—", "Thresholds (locked)")]
    return '<div class="tb-mtiles">' + "".join(
        f'<div class="tb-mtile">{icon(ic, 26)}<div><div class="v">{esc(val)}</div><div class="l">{esc(lab)}</div></div></div>'
        for ic, val, lab in cells) + "</div>"


def placeholder(title: str, note: str) -> None:
    _html(f'<div class="tb-ph">{icon("image", 30)}<b>{esc(title)}</b><span>{esc(note)}</span></div>')


def visual_panels(name: str, data: bytes, v: CaseView) -> None:
    cols = st.columns(3, gap="small")
    with cols[0]:
        _html('<div class="tb-panel-h">Original chest X-ray</div>')
        if Path(name).suffix.lower() == ".dcm":
            placeholder("DICOM preview not shown", "R4 read the file directly.")
        else:
            try:
                st.image(Image.open(BytesIO(data)), width="stretch")
            except Exception:  # unreadable uploads have no preview; the result card says why
                placeholder("No preview", "The file could not be opened as an image.")
    with cols[1]:
        _html('<div class="tb-panel-h">Lung segmentation</div>')
        placeholder("No mask image in the R4 result", f"Lung crop stage: {stage_text(stage_map(v).get('Lung crop'))}.")
    with cols[2]:
        _html('<div class="tb-panel-h">Explanation overlay</div>')
        if v.overlay_path and Path(v.overlay_path).exists():
            st.image(v.overlay_path, width="stretch")
        else:
            placeholder("No overlay returned", "R4 returned no explanation image for this case.")
    _html(f'<div class="tb-figure-cap"><code>{esc(name)}</code><span>{len(data) / 1024:,.0f} KB</span></div>')


def regions_tab(v: CaseView) -> None:
    if v.boxes:
        _html('<p class="tb-muted">Box coordinates as returned by the detector. They are listed, not drawn, because '
              'the C14 schema does not fix their coordinate frame.</p>')
        st.dataframe([{"x1": b["xyxy"][0], "y1": b["xyxy"][1], "x2": b["xyxy"][2], "y2": b["xyxy"][3],
                       "score": b["score"]} for b in v.boxes], hide_index=True, width="stretch")
    else:
        _html(f'<div class="tb-soft">{icon("scan", 22)}<div><b>No lesion boxes returned</b>'
              f'<span>Detector stage: {esc(stage_text(stage_map(v).get("Detector")))}.</span></div></div>')


def details_tab(v: CaseView) -> None:
    _html(trace_card(v))
    if v.details:
        _html('<ul class="tb-notes">' + "".join(f"<li>{esc(d)}</li>" for d in v.details) + "</ul>")
    with st.expander("Provenance and timing"):
        st.dataframe([{"field": k, "value": str(val)} for k, val in
                      {"case_id": v.case_id, "status": v.status, **v.provenance}.items()],
                     hide_index=True, width="stretch")
        st.dataframe([{"step": k, "ms": val} for k, val in v.timing_ms.items()], hide_index=True, width="stretch")


def result_json(v: CaseView) -> str:
    """This case's dashboard view as JSON (no file name, no image). Not a clinical report."""
    return json.dumps({
        "note": "Export of the P1 dashboard view of one R4 result. Not a clinical report.",
        "providers_reviewed": PROVIDERS_REVIEWED,
        **({} if PROVIDERS_REVIEWED else {"warning": NOT_REVIEWED_BANNER}),
        "case_id": v.case_id, "status": v.status, "category": v.category, "headline": v.headline,
        "p_tb_calibrated": v.probability, "thresholds_locked": list(v.thresholds) if v.thresholds else None,
        "n_lesions": v.n_lesions, "boxes": v.boxes, "stages": v.stages, "notes": v.details,
        "timing_ms": v.timing_ms, "provenance": v.provenance, "disclaimer": v.disclaimer}, indent=2)


def results_panel(name: str, data: bytes, v: CaseView, position: int, total: int) -> None:
    _html('<div id="results" class="tb-anchor"></div>')
    with st.container(key="tb-results"):
        head, act = st.columns([2.1, 1], gap="large", vertical_alignment="center")
        with head:
            _html(f'<div class="tb-res-head"><div class="h" role="heading" aria-level="2">Analysis results</div>'
                  f'<div class="tb-meta"><span>Case ID: <b>{esc(v.case_id)}</b></span>'
                  f'<span>Worklist position {position} of {total}</span></div></div>')
        with act:
            safe = re.sub(r"[^A-Za-z0-9_.-]", "_", v.case_id) or "case"
            st.download_button("Download result (JSON)", data=result_json(v), file_name=f"{safe}.json",
                               mime="application/json", icon=":material/download:", width="stretch",
                               help="This case's dashboard view as JSON. Not a clinical report.")
        left, right = st.columns([2.1, 1], gap="large")
        with left:
            tabs = st.tabs(["Visual analysis", f"Detected regions ({len(v.boxes)})", "Pipeline details"])
            with tabs[0]:
                visual_panels(name, data, v)
            with tabs[1]:
                regions_tab(v)
            with tabs[2]:
                details_tab(v)
            _html(case_tiles(v))
        with right:
            _html(verdict_card(v))
            _html(action_card(v))
            _html(findings_card(v))


def safety_section(views: list[CaseView]) -> None:
    lo_hi = locked_thresholds(views)
    thresholds = (f"Lower {lo_hi[0]:.2f} (Not TB below), upper {lo_hi[1]:.2f} (TB at or above). From the locked "
                  "decisions, as returned by R4; they cannot be changed here." if lo_hi else
                  "Shown once a case returns a verdict. They come from the locked decisions and cannot be changed here.")
    review = ("R4 providers reviewed by P4." if PROVIDERS_REVIEWED else NOT_REVIEWED_BANNER)
    _html(section("About & safety", "What this tool is for, and what it is not", "safety")
          + '<div class="tb-card tb-about">'
          f'<div>{icon("shield", 22)}<h4>Intended use</h4><p>{esc(WHO_TARGET_INFO)}</p></div>'
          f'<div>{icon("lock", 22)}<h4>Operating thresholds</h4><p>{esc(thresholds)}</p></div>'
          f'<div>{icon("alert", 22)}<h4>Review status</h4><p>{esc(review)}</p></div></div>')


def sidebar(views: list[CaseView]) -> None:
    has = bool(views)
    nav = [("upload", "New analysis", "#analysis", True, True), ("list", "Worklist", "#worklist", has, False),
           ("file", "Case results", "#results", has, False), ("shield", "About & safety", "#safety", True, False)]
    links = "".join(
        (f'<a class="tb-nav-i{" is-active" if active else ""}" href="{href}" target="_self"'
         f'{" aria-current=page" if active else ""}>{icon(ic)}<span>{esc(label)}</span></a>') if on else
        (f'<span class="tb-nav-i is-off" aria-disabled="true" title="Available once a case is analysed">'
         f'{icon(ic)}<span>{esc(label)}</span></span>')
        for ic, label, href, on, active in nav)
    with st.sidebar:
        _html('<div class="tb-side-brand"><span class="tb-mark" aria-hidden="true">TB</span>'
              '<div><b>TB-Triage</b><span>AI-assisted TB screening</span></div></div>'
              f'{anatomy_html()}<nav class="tb-nav" aria-label="Sections">{links}</nav>')
        c = counts(views)
        _html('<div class="tb-side"><h5>This session</h5><div class="tb-panel"><dl class="tb-kv">'
              f'<dt>Cases</dt><dd>{len(views)}</dd><dt>TB priority</dt><dd class="is-tb">{c["TB"]}</dd>'
              f'<dt>With a verdict</dt><dd class="is-ok">{len(views) - c["NONE"]}</dd>'
              f'<dt>Not analysed</dt><dd class="is-none">{c["NONE"]}</dd></dl></div></div>')
        if st.button("Clear results", width="stretch", disabled=not views,
                     help="Forget this session's results. Files in the upload area are analysed again."):
            st.session_state.pop("results", None)
            st.rerun()
        lo_hi = locked_thresholds(views)
        thresholds = (f'<dl class="tb-kv"><dt>Lower (Not TB below)</dt><dd>{lo_hi[0]:.2f}</dd>'
                      f'<dt>Upper (TB at or above)</dt><dd>{lo_hi[1]:.2f}</dd></dl>' if lo_hi else
                      '<p>Shown once a case returns a verdict.</p>')
        _html(f'<div class="tb-side"><h5>Operating thresholds</h5><div class="tb-panel">{thresholds}'
              f'<span class="tb-lock">{icon("lock", 13)}Locked, read-only</span></div></div>'
              f'<div class="tb-proto">{icon("flask", 22)}<div><b>Research prototype</b>'
              '<span>For screening and triage only. Not a standalone diagnosis.</span></div></div>')


def main() -> None:
    st.set_page_config(page_title="TB-Triage · X-ray analysis", page_icon="\U0001fa7b", layout="wide")
    _html(CSS)

    results: dict[str, tuple[str, CaseView]] = st.session_state.setdefault("results", {})
    header()
    stepper = st.empty()
    with st.container(key="tb-upload"):
        upload_heading()
        uploads = uploader() or []

    # Each distinct file is analysed once per session (keyed by its SHA-256), so reruns do not repeat R4.
    files: dict[str, tuple[str, bytes]] = {}
    for u in uploads:
        data = u.getvalue()
        files.setdefault(hashlib.sha256(data).hexdigest(), (u.name, data))
    todo = [(k, f) for k, f in files.items() if k not in results]
    if todo:
        stepper.markdown(process(len(files), None, True), unsafe_allow_html=True)
        progress = st.progress(0.0, text=f"Analysing 1 of {len(todo)}: {todo[0][1][0]}")
        loading = st.empty()
        loading.markdown(loading_card(len(todo)), unsafe_allow_html=True)
        for n, (k, (name, data)) in enumerate(todo, start=1):
            progress.progress((n - 1) / len(todo), text=f"Analysing {n} of {len(todo)}: {name}")
            results[k] = (name, summarise(analyse(data, name)))
        progress.empty()
        loading.empty()

    keys = list(files)
    cases = [results[k] for k in keys]
    views = [v for _, v in cases]
    sidebar(views)

    if not cases:
        stepper.markdown(process(0, None, False), unsafe_allow_html=True)
        empty_state()
    else:
        rows = worklist(cases)
        # The open case is read before the table is drawn so its row can be highlighted; changing the
        # selection reruns the page.
        current = st.session_state.get("open_case", 0)
        current = current if isinstance(current, int) and 0 <= current < len(rows) else 0
        st.session_state["open_case"] = current
        _html(section("Worklist", "Most urgent first: TB, Refer, Not TB, then cases without a verdict", "worklist")
              + tiles(views) + worklist_table(rows, views, selected=current))
        labels = [f'{r["#"]}. {result_text(views[int(r["key"])])} · {r["File"]}' for r in rows]
        pick = st.selectbox("Open case", range(len(rows)), format_func=lambda i: labels[i], key="open_case")
        chosen = int(rows[pick]["key"])
        name, v = cases[chosen]
        stepper.markdown(process(len(files), v, False, name), unsafe_allow_html=True)
        results_panel(name, files[keys[chosen]][1], v, pick + 1, len(rows))

    safety_section(views)
    disclaimer = views[0].disclaimer if views else DISCLAIMER_TEXT
    _html(f'<footer class="tb-foot">{icon("info", 22)}<div><strong>Note: {esc(disclaimer)}</strong>'
          f'<span>{esc(SCOPE_HONESTY_TEXT)}</span></div></footer>')


if __name__ == "__main__":
    main()
