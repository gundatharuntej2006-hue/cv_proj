"""P1 clinician triage dashboard (Streamlit), built on the R4 runtime API.

    streamlit run src/p1_app/dashboard.py

Every case goes through ``p4_pipeline.api.run_case`` (R4), and the dashboard shows the returned
``CaseResult`` (C14) through ``p1_app.view``. It never calls pipeline internals. Thresholds come from the
locked decisions and are shown read-only; the Operating point page (P1-14) previews a different lower
threshold with R4's own triage rule and can log that as a ``user_override`` (R3 ``log_case``), but it never
changes a stored result.
Results are only as real as the R4 providers behind ``run_case`` (P4 review pending). Panels for outputs
that R4 does not return (a lung mask image, an explanation overlay) say so; they never show an example.

Layout ("Clinic"): a sidebar with pages, each with one job: Upload -> Results -> Case -> Operating point ->
About & safety.
The 3D lungs on the Upload page (``web/lung3d.html``) are a procedural illustration, never patient data, and
``web/fx.html`` only adds pointer tilt and lighting; neither touches results.
"""

from __future__ import annotations

import base64
import hashlib
import html
import json
import math
import os
import re
import tempfile
from io import BytesIO
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, ImageOps

from p1_app.styles import CSS
from p1_app.view import (CURVE_NOTE, NOT_ANALYSED, NOT_LOCKED_NOTE, NOT_REVIEWED_BANNER, PROVIDER_HEADLINE,
                         PROVIDERS_REVIEWED, REPO, SCORE_ONLY_HEADLINE, STATUS,
                         CaseView, OperatingPoint, counts, curve_at, draw_boxes, load_curve, locked_operating_point,
                         locked_thresholds, override_record, summarise, what_if, worklist)
from tbcore.disclaimer import DISCLAIMER_TEXT, SCOPE_HONESTY_TEXT, WHO_TARGET_INFO


def run_case(path):
    """Call R4 ``p4_pipeline.api.run_case``. The import is deferred to the first analysis because
    it pulls in scipy via p4_stats (about 20 s cold); a module-level import kept the page blank
    until it finished."""
    from p4_pipeline.api import run_case as r4_run_case
    return r4_run_case(path)


ALLOWED = ["png", "jpg", "jpeg", "dcm"]
STAGE_WORD = {"ok": "returned", "warn": "check", "fail": "stopped here", "skipped": "not reached",
              "missing": "not reported"}
STAGE_GLYPH = {"ok": "✓", "warn": "!", "fail": "✕", "skipped": "–", "missing": "?"}
NO_VERDICT = {"UNREADABLE": "Unreadable", "REJECTED_GATE": "Rejected by gate"}
PAGES = {"upload": ("Upload", ":material/upload:"), "results": ("Results", ":material/checklist:"),
         "thresholds": ("Operating point", ":material/tune:"), "about": ("About & safety", ":material/verified_user:")}
ROW_COLS = "36px minmax(0,1fr) 128px 130px 78px 92px 22px"
DASH = "—"
LOGO = ('<svg width="22" height="22" viewBox="0 0 24 24" fill="#fff" aria-hidden="true"><path d="M11 3v7.5c0 '
        '.9-.4 1.7-1.1 2.3L8 14.5V9a2 2 0 0 0-2-2c-1.9 0-3.4 1.4-3.8 3.3l-1.1 6.2C.8 18.6 2.4 21 4.6 21H6a3 3 0 '
        '0 0 3-3v-1.6l2-1.6zm2 0v11.8l2 1.6V18a3 3 0 0 0 3 3h1.4c2.2 0 3.8-2.4 3.5-4.5l-1.1-6.2C21.4 8.4 19.9 7 '
        '18 7a2 2 0 0 0-2 2v5.5l-1.9-1.7c-.7-.6-1.1-1.4-1.1-2.3z"/></svg>')
WEB = Path(__file__).with_name("web")
GLYPH = {"tb": "!", "refer": "?", "nottb": "✓", "none": "–"}
RING_C = 2 * math.pi * 52  # circumference of the probability ring (r = 52 in a 132 viewBox)
LOCK = ('<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
        'aria-hidden="true"><rect x="4" y="11" width="16" height="10" rx="2"/><path d="M8 11V7a4 4 0 0 1 8 0v4"/></svg>')


# ---------------------------------------------------------------------------- R4 call, state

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
                            label_visibility="collapsed", key=f"uploads-{st.session_state.get('upload_gen', 0)}",
                            help="PNG, JPEG or DICOM. Each file is analysed once per session.")


Store = dict[str, tuple[str, CaseView, bytes]]


def store() -> Store:
    """This session's results, keyed by the SHA-256 of the file: (name, view, bytes), in upload order."""
    return st.session_state.setdefault("results", {})


def go(page: str, case: str | None = None) -> None:
    if st.session_state.get("page") != page or case is not None:
        # P1-15: Streamlit keeps the scroll position across pages, so a case opened from far down the
        # worklist used to open below its verdict card. Ask for one scroll to the top.
        st.session_state["scroll_req"] = st.session_state.get("scroll_req", 0) + 1
    st.session_state["page"] = page
    if case is not None:
        st.session_state["open_case"] = case


def scroll_to_top() -> None:
    """Run once per page change: scroll the main area back to the top (same-origin script, no network)."""
    n = st.session_state.get("scroll_req", 0)
    if n == st.session_state.get("scroll_done", 0):
        return
    st.session_state["scroll_done"] = n
    from streamlit.components.v1 import html as component_html
    with st.container(key="tb-fx-scroll"):
        component_html(f"<script>/* {n} */ try {{ const m = window.parent.document.querySelector("
                       "'[data-testid=\"stMain\"]'); if (m) m.scrollTo({top: 0}); } catch (e) {}</script>", height=0)


def clear() -> None:
    store().clear()
    st.session_state.pop("thumbs", None)
    st.session_state.pop("pdfs", None)
    st.session_state["open_case"] = None
    st.session_state["upload_gen"] = st.session_state.get("upload_gen", 0) + 1
    go("upload")


def ordered(s: Store) -> tuple[list[str], list[dict[str, object]]]:
    """Keys in upload order and the worklist rows (most urgent first) built from them."""
    keys = list(s)
    return keys, worklist([(s[k][0], s[k][1]) for k in keys])


# ---------------------------------------------------------------------------- small markup helpers

def _html(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


def counter(n: int) -> str:
    """A number that counts up on screen; the real value is in the text for assistive technology."""
    return f'<span class="tb-sr">{n:,}</span><span class="tb-num" aria-hidden="true" style="--to:{int(n)}"></span>'


def ring(p: float, style: dict[str, object], marks: tuple[float, ...] = (), big: str = "", small: str = "",
         label: str = "", sm: bool = False) -> str:
    """Circular gauge: an arc for ``p`` (0..1) with optional tick marks (e.g. the locked thresholds)."""
    p = min(max(p, 0.0), 1.0)
    ticks = ""
    for t in marks:
        a = 2 * math.pi * t
        ticks += (f'<line class="tick" x1="{66 + 48 * math.cos(a):.2f}" y1="{66 + 48 * math.sin(a):.2f}" '
                  f'x2="{66 + 61 * math.cos(a):.2f}" y2="{66 + 61 * math.sin(a):.2f}"/>')
    return (f'<div class="tb-ring{" is-sm" if sm else ""}" style="{tone(style)}" role="img" aria-label="{esc(label)}">'
            f'<svg viewBox="0 0 132 132" aria-hidden="true"><circle class="trk" cx="66" cy="66" r="52"/>'
            f'<circle class="val" cx="66" cy="66" r="52" style="stroke-dashoffset:{RING_C * (1 - p):.2f}"/>{ticks}</svg>'
            f'<div class="mid" aria-hidden="true"><b>{esc(big)}</b><span>{esc(small)}</span></div></div>')


def esc(value: object) -> str:
    return html.escape(str(value))


def plural(n: int, one: str, many: str | None = None) -> str:
    return f"{n} {one if n == 1 else (many or one + 's')}"


def tone(style: dict[str, object]) -> str:
    return f'--c:{style["color"]};--t:{style["tint"]};--i:{style["ink"]}'


def pill(style: dict[str, object], label: str | None = None) -> str:
    """Category label: tinted pill with the category text (never colour alone)."""
    return f'<span class="tb-pill" style="{tone(style)}">{esc(label or style["label"])}</span>'


def result_text(v: CaseView) -> str:
    """The category if the pipeline returned one, otherwise why there is none."""
    if v.category is not None:
        return str(v.style["label"])
    if v.headline == PROVIDER_HEADLINE:  # R4 stopped because a model is unavailable, not the gate
        return "Not analysed"
    if v.headline == SCORE_ONLY_HEADLINE:  # D22/D23 not locked: a score but no category
        return "Score only"
    return NO_VERDICT.get(v.status, "No verdict")


def stage_map(v: CaseView) -> dict[str, dict[str, str]]:
    return {s["name"]: s for s in v.stages}


def stage_text(s: dict[str, str] | None) -> str:
    if s is None:
        return "not reported"
    return s["note"] or STAGE_WORD[s["state"]]


def tick(state: str) -> str:
    return f'<span class="tb-tick is-{state}" aria-hidden="true">{STAGE_GLYPH[state]}</span>'


def thumb(key: str, name: str, data: bytes) -> str:
    """Worklist thumbnail from the uploaded bytes (cached per session). DICOM and unreadable files get a tile."""
    cache = st.session_state.setdefault("thumbs", {})
    if key not in cache:
        markup = '<span class="tb-thumb is-dcm" aria-hidden="true">DCM</span>'
        if Path(name).suffix.lower() != ".dcm":
            try:
                img = open_upload(data).convert("L")
                img.thumbnail((112, 112))
                buf = BytesIO()
                img.save(buf, format="PNG")
                markup = (f'<img class="tb-thumb" alt="" src="data:image/png;base64,'
                          f'{base64.b64encode(buf.getvalue()).decode("ascii")}">')
            except Exception:  # unreadable upload: no preview; the result says why
                markup = f'<span class="tb-thumb is-dcm" aria-hidden="true">{DASH}</span>'
        cache[key] = markup
    return cache[key]


# ---------------------------------------------------------------------------- sidebar

def sidebar(page: str, n_cases: int) -> None:
    with st.sidebar:
        _html(f'<div class="tb-brand"><span class="tb-logo">{LOGO}</span><div><b>TB-Triage</b>'
              '<span>Chest X-ray triage</span></div></div><div class="tb-nav-label">Workspace</div>')
        for key, (label, ic) in PAGES.items():
            active = page == key or (key == "results" and page == "case")
            with st.container(key=f"nav-{key}"):
                st.button(label, key=f"go-{key}", icon=ic, width="stretch", on_click=go, args=(key,),
                          type="primary" if active else "secondary",
                          disabled=key == "results" and n_cases == 0)
                if key == "results" and n_cases:
                    _html(f'<span class="tb-nav-badge" aria-label="{plural(n_cases, "case")}">{n_cases}</span>')
        status = "not reviewed" if not PROVIDERS_REVIEWED else "providers reviewed"
        _html(f'<div class="tb-side-foot" role="note"><span class="tb-pulse" aria-hidden="true"></span><div>'
              f'<b>Research prototype</b>{esc(status)}</div></div>')


# ---------------------------------------------------------------------------- upload page

def page_head(title: str, sub: str, eyebrow: str = "") -> str:
    top = f'<div class="tb-eyebrow">{esc(eyebrow)}</div>' if eyebrow else ""
    return f'<div class="tb-page-h">{top}<h1>{esc(title)}</h1><p>{esc(sub)}</p></div>'


def review_note() -> str:
    if PROVIDERS_REVIEWED:
        return ""
    return (f'<div class="tb-review" role="note"><span class="ic" aria-hidden="true">!</span><div>'
            f'<b>Not for clinical or study use.</b>{esc(NOT_REVIEWED_BANNER)}</div></div>')


PIPE = ["Input check & quality gate", "Lung crop", "Classifier", "Lesion detector", "Triage decision"]


def preview_src(name: str, data: bytes, size: int = 640) -> str | None:
    """A small greyscale PNG data URI of the upload for on-screen preview, or None (DICOM / unreadable)."""
    if Path(name).suffix.lower() == ".dcm":
        return None
    try:
        img = open_upload(data).convert("L")
        img.thumbnail((size, size))
        buf = BytesIO()
        img.save(buf, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:  # unreadable upload: no preview; the result says why
        return None


def scan_frame(name: str, data: bytes, i: int, n: int) -> str:
    """The file being analysed, in a viewer frame with a scan line. Purely visual: it shows no result."""
    src = preview_src(name, data)
    body = (f'<img src="{src}" alt="Preview of {esc(name)}">' if src else
            '<div class="tb-dcm"><b>DCM</b>Preview not shown; R4 reads the file directly.</div>')
    return (f'<div class="tb-scan">{body}<span class="grid" aria-hidden="true"></span><span class="beam" '
            f'aria-hidden="true"></span><div class="tb-corners" aria-hidden="true"><span></span><span></span><span>'
            f'</span><span></span><span class="tb-hud tl">R4 · FILE {i} / {n}</span><span class="tb-hud bl">'
            f'{esc(name)}</span></div></div>')


def loading_card(n: int, current: tuple[int, str, bytes] | None = None) -> str:
    """Shown only while R4 runs: the file in a scanning frame and the stages R4 runs, without any values.
    R4 reports its stages together when it returns, so no stage is shown as finished here."""
    rail = "".join(f'<li><span class="tb-node" aria-hidden="true">{i}</span>{esc(t)}</li>'
                   for i, t in enumerate(PIPE, start=1))
    now = ""
    if current is not None:
        i, name, _ = current
        now = f'<span>File {i} of {n}: <b style="display:inline;font-size:inherit">{esc(name)}</b></span>'
    status = (f'<div class="tb-card tb-loading"><div class="tb-loading-h"><span class="tb-spinner" aria-hidden="true">'
              f'</span><div><b>Analysing {plural(n, "radiograph")} with R4</b>{now}</div></div>'
              f'<ol class="tb-rail" aria-label="Stages R4 runs for each file">{rail}</ol><div class="tb-rail-note">'
              f'R4 runs these stages for each file in turn and reports them together when it returns.</div></div>')
    frame = scan_frame(*current[1:], current[0], n) if current is not None else ""
    one = "" if frame else ' style="grid-template-columns:1fr"'
    return (f'<div class="tb-proc" role="status" aria-live="polite" aria-busy="true"{one}>'
            f'{frame}{status}</div>')


def legend() -> str:
    items = [(STATUS["TB"], "high priority for confirmatory testing"),
             (STATUS["REFER"], "indeterminate, needs expert review"),
             (STATUS["NOT_TB"], "screened out"),
             (NOT_ANALYSED, "unreadable, not analysed or rejected by the input gate")]
    cells = "".join(f'<div class="tb-tilt" style="{tone(s)}">{pill(s, "No verdict" if s is NOT_ANALYSED else None)}'
                    f'<span>{esc(d)}</span></div>' for s, d in items)
    return (f'<hr class="tb-rule"><div class="tb-eyebrow">What you\'ll get</div>'
            f'<div class="tb-legend tb-stagger" role="list" aria-label="Triage categories">{cells}</div>')


def hero() -> None:
    """Upload page header: title and review status on the left, the illustrative 3D lungs on the right."""
    text, art = st.columns([1.1, 1], gap="large", vertical_alignment="center")
    with text:
        chips = "".join(f'<span class="tb-chipline"><i aria-hidden="true">{g}</i>{esc(t)}</span>' for g, t in
                        [("4", "triage outcomes"), ("↧", "most urgent first"), ("⌫", "files deleted after analysis")])
        _html(page_head("Add chest X-rays", "Drop a batch of radiographs. Each is checked, scored and sorted, "
                        "most urgent first.", eyebrow="TB screening triage")
              + f'<div class="tb-hero-meta">{chips}</div>' + review_note())
    with art:
        with st.container(key="tb-lung"):
            st.iframe(WEB / "lung3d.html", height=380)  # bundled page, no network


def upload_page() -> None:
    s = store()
    hero()
    with st.container(key="tb-upload"):
        with st.container(key="tb-drop"):
            uploads = uploader() or []
        _html(f'<p class="tb-privacy">{LOCK}<span>Upload chest radiographs: each file goes to a private temporary '
              f'file that is deleted as soon as R4 returns.</span></p>')

        # Each distinct file is analysed once per session (keyed by its SHA-256), so reruns do not repeat R4.
        files: dict[str, tuple[str, bytes]] = {}
        for u in uploads:
            data = u.getvalue()
            files.setdefault(hashlib.sha256(data).hexdigest(), (u.name, data))
        todo = [(k, f) for k, f in files.items() if k not in s]
        if todo:
            progress = st.progress(0.0, text=f"Analysing 1 of {len(todo)}: {todo[0][1][0]}")
            loading = st.empty()
            for n, (k, (name, data)) in enumerate(todo, start=1):
                progress.progress((n - 1) / len(todo), text=f"Analysing {n} of {len(todo)}: {name}")
                loading.markdown(loading_card(len(todo), (n, name, data)), unsafe_allow_html=True)
                s[k] = (name, summarise(analyse(data, name)), data)
            progress.empty()
            loading.empty()
            st.session_state["upload_gen"] = st.session_state.get("upload_gen", 0) + 1
            go("results")
            st.rerun()

        _html(legend())
        if s:
            with st.container(key="tb-have"):
                left, right = st.columns([3, 1], vertical_alignment="center")
                left.markdown(f"**You have {plural(len(s), 'result')}**")
                right.button("View results", key="view-results", icon=":material/arrow_forward:",
                             icon_position="right", type="tertiary", on_click=go, args=("results",))


# ---------------------------------------------------------------------------- results page

def summary_line(views: list[CaseView]) -> str:
    c = counts(views)
    n = len(views)
    parts = [f"{c['TB']} of {plural(n, 'radiograph')} {'is' if c['TB'] == 1 else 'are'} TB priority"]
    if c["REFER"]:
        parts.append(f"{c['REFER']} {'needs' if c['REFER'] == 1 else 'need'} expert review")
    if c["NONE"]:
        parts.append(f"{c['NONE']} without a verdict")
    return " · ".join(parts)


def tiles(views: list[CaseView]) -> str:
    """The four count cards: TB, Refer, Not TB, and cases without a verdict."""
    c = counts(views)
    total = max(len(views), 1)
    cells = []
    for key, style, label in [("TB", STATUS["TB"], "TB"), ("REFER", STATUS["REFER"], "Refer"),
                              ("NOT_TB", STATUS["NOT_TB"], "Not TB"), ("NONE", NOT_ANALYSED, "No verdict")]:
        share = c[key] / total * 100
        cells.append(f'<div class="tb-count tb-tilt" data-priority="{style["key"]}" data-live="{int(c[key] > 0)}" '
                     f'style="{tone(style)}"><div class="k"><span class="tb-dot" aria-hidden="true"></span>{esc(label)}'
                     f'</div><div class="n">{counter(c[key])}</div><div class="d">{esc(style["note"])}</div>'
                     f'<div class="bar" aria-hidden="true"><i style="width:{share:.1f}%"></i></div></div>')
    return f'<div class="tb-counts tb-stagger" role="group" aria-label="Case counts">{"".join(cells)}</div>'


def zone_bars(lo: float, hi: float) -> str:
    zones = [(lo, STATUS["NOT_TB"]["tint"]), (hi - lo, STATUS["REFER"]["tint"]), (1 - hi, STATUS["TB"]["tint"])]
    return "".join(f'<span style="flex:{max(w, 0):.4f};background:{c}"></span>' for w, c in zones)


def batch_strip(views: list[CaseView]) -> str:
    """One dot per case at its returned calibrated probability, on the locked zones as returned."""
    lo_hi = locked_thresholds(views)
    head = ('<div class="tb-card" style="margin-bottom:1.4rem"><h3>Where this batch falls</h3><div class="sub">One '
            'dot per X-ray on the TB probability scale, coloured by its returned category.</div>')
    if lo_hi is None:
        return head + ('<div class="tb-soft" style="margin-top:1rem"><div><b>Nothing to plot yet</b>No case in this '
                       'batch returned a verdict, so the locked thresholds were not returned either.</div></div></div>')
    lo, hi = lo_hi
    dots, unplotted = [], 0
    for i, v in enumerate(views):
        if v.probability is None:
            unplotted += 1
            continue
        p = min(max(v.probability, 0.0), 1.0) * 100
        dots.append(f'<span class="pt" style="left:{p:.2f}%;top:{(34, 52, 68)[i % 3]}%;--c:{v.style["color"]};'
                    f'animation-delay:{.15 + .06 * len(dots):.2f}s" title="{v.probability * 100:.1f}%"></span>')
    label = (f"{len(dots)} cases plotted; Not TB below {lo:.2f}, TB at or above {hi:.2f}; "
             f"{unplotted} without a probability")
    zl = (f'<div class="tb-strip-zones" aria-hidden="true"><span style="left:4px;color:{STATUS["NOT_TB"]["ink"]}">'
          f'Not TB</span><span style="left:calc({lo * 100:.2f}% + 6px);color:{STATUS["REFER"]["ink"]}">Refer</span>'
          f'<span style="left:calc({hi * 100:.2f}% + 6px);color:{STATUS["TB"]["ink"]}">TB</span></div>')
    scale = (f'<div class="tb-strip-scale" aria-hidden="true"><span style="left:0;transform:none">0</span>'
             f'<span style="left:{lo * 100:.2f}%">{lo:.2f}</span><span style="left:{hi * 100:.2f}%">{hi:.2f}</span>'
             f'<span style="left:100%;transform:translateX(-100%)">1</span></div>')
    foot = (f'<div class="tb-strip-foot"><span class="tb-lockline">{LOCK}Thresholds {lo:.2f} / {hi:.2f} · locked'
            f'</span><span>{plural(unplotted, "case") + " without a probability, not plotted" if unplotted else ""}'
            f'</span></div>')
    return (head + zl + f'<div class="tb-strip" role="img" aria-label="{esc(label)}">{zone_bars(lo, hi)}'
            f'{"".join(dots)}</div>' + scale + foot + '</div>')


def worklist_row(r: dict[str, object], v: CaseView, thumb_html: str = "", selected: bool = False) -> str:
    """One worklist row (most urgent first). File names are escaped; the open case is highlighted."""
    s = v.style
    p = r["TB probability"]
    prob = DASH if p is None else f"{float(p) * 100:.1f}%"
    raw = r.get("Score (not calibrated)")
    if p is None and raw is not None:  # score only: shown as returned, never as a calibrated probability
        prob = f'{float(raw) * 100:.1f}%<small class="uncal">not calibrated</small>'
    lesions = DASH if r["Lesions"] is None else str(r["Lesions"])
    ms = r["Time (ms)"]
    time = DASH if ms is None else f"{int(ms):,} ms"
    sel = " is-selected" if selected else ""
    current = ' aria-current="true"' if selected else ""
    return (f'<div class="tb-row{sel}" data-priority="{s["key"]}"{current} style="--cols:{ROW_COLS};{tone(s)}">'
            f'<span class="rank">{r["#"]}</span>'
            f'<span class="file" title="{esc(r["File"])}">{thumb_html}<span>{esc(r["File"])}</span></span>'
            f'<span>{pill(s, result_text(v))}</span>'
            f'<span class="num prob">{prob}</span><span class="num muted opt">{lesions}</span>'
            f'<span class="num muted opt">{time}</span><span class="chev" aria-hidden="true">›</span></div>')


def worklist_head() -> str:
    return (f'<div class="tb-thead" style="--cols:{ROW_COLS}" aria-hidden="true"><span>#</span><span>File</span>'
            '<span>Result</span><span class="num">TB prob<span class="opt">ability</span></span><span class="num opt">Lesions</span>'
            '<span class="num opt">Time</span><span></span></div>')


def results_page() -> None:
    s = store()
    keys, rows = ordered(s)
    views = [s[k][1] for k in keys]
    head, act = st.columns([2.2, 1], vertical_alignment="bottom")
    with head:
        _html(page_head("Results", summary_line(views)))
    with act:
        a, b = st.columns(2, gap="small")
        with a.popover("Clear results", icon=":material/delete:", width="stretch"):
            st.markdown(f"Forget all {plural(len(s), 'result')} from this session?")
            st.button("Clear results", key="clear-confirm", type="primary", on_click=clear, width="stretch")
        b.button("Add more", key="add-more", icon=":material/upload:", on_click=go, args=("upload",), width="stretch")
    _html(tiles(views))
    _html(batch_strip(views))

    with st.container(key="tb-card-list"):
        h, q = st.columns([2, 1.1], vertical_alignment="center")
        h.markdown(f'<div class="tb-list-h"><h3 style="margin:0;padding:0;font-size:1.15rem">All X-rays</h3>'
                   f'<div class="tb-crumb">{plural(len(rows), "X-ray")} · most urgent first</div></div>',
                   unsafe_allow_html=True)
        query = q.text_input("Search file name", key="q", placeholder="Search file name",
                             label_visibility="collapsed", icon=":material/search:").strip().lower()
        _html(worklist_head())
        shown = [r for r in rows if query in str(r["File"]).lower()]
        if not shown:
            _html(f'<div class="tb-none"><b>No matches</b>No file name contains “{esc(query)}”.</div>')
        open_key = st.session_state.get("open_case")
        for r in shown:
            k = keys[int(r["key"])]
            name, v, data = s[k]
            with st.container(key=f"tb-row-{r['#']}"):
                _html(worklist_row(r, v, thumb(k, name, data), selected=k == open_key))
                st.button(f"Open case {r['#']}: {name}", key=f"open-{k}", on_click=go, args=("case", k))


# ---------------------------------------------------------------------------- case page

def meter(v: CaseView) -> str:
    """The three locked zones as returned, with a marker at the returned calibrated probability."""
    lo, hi = v.thresholds or (0.0, 1.0)
    marker, label = "", f"Not TB below {lo:.2f}, TB at or above {hi:.2f}"
    if v.probability is not None:
        p = min(max(v.probability, 0.0), 1.0) * 100
        marker = f'<div class="tb-marker" style="left:{p:.2f}%;--c:{v.style["color"]}"></div>'
        label = f"Calibrated probability {v.probability * 100:.1f} percent; {label}"
    zl = (f'<div class="tb-meter-z" aria-hidden="true"><span style="left:2%;color:{STATUS["NOT_TB"]["ink"]}">Not TB'
          f'</span><span style="left:{lo * 100 + 2:.1f}%;color:{STATUS["REFER"]["ink"]}">Refer</span>'
          f'<span style="left:{hi * 100 + 2:.1f}%;color:{STATUS["TB"]["ink"]}">TB</span></div>')
    return (f'<div class="tb-meter-box">{zl}<div class="tb-meter" role="img" aria-label="{esc(label)}">'
            f'{zone_bars(lo, hi)}{marker}</div><div class="tb-meter-s" aria-hidden="true">'
            f'<span style="left:0;transform:none">0</span><span style="left:{lo * 100:.2f}%">{lo:.2f}</span>'
            f'<span style="left:{hi * 100:.2f}%">{hi:.2f}</span>'
            f'<span style="left:100%;transform:translateX(-100%)">1</span></div></div>')


def verdict_card(v: CaseView) -> str:
    """Triage category, calibrated probability on the locked zones, and the R4 headline as the action."""
    s = v.style
    tag = f'<span class="tag">{esc(s["note"])}</span>' if v.category is not None else ""
    prob = ""
    if v.probability is not None:
        marks = tuple(v.thresholds) if v.thresholds else ()
        label = f"Calibrated TB probability {v.probability * 100:.1f} percent"
        if v.thresholds:
            label += f"; tick marks at the locked thresholds {v.thresholds[0]:.2f} and {v.thresholds[1]:.2f}"
        prob = ring(v.probability, s, marks, f"{v.probability * 100:.1f}%", "calibrated", label)
    glyph = f'<span class="glyph" aria-hidden="true">{GLYPH[str(s["key"])]}</span>'
    return (f'<section class="tb-verdict" data-priority="{s["key"]}" style="{tone(s)}" aria-label="Triage result">'
            f'<div class="top"><div><div class="lab">Triage category</div><div class="cat">{glyph}'
            f'{esc(result_text(v))}</div>{tag}</div>{prob}</div>'
            f'{meter(v) if v.thresholds else ""}'
            f'<div class="act">Triage action<b>{esc(v.headline)}</b></div></section>')


def findings_card(v: CaseView) -> str:
    """What each R4 stage returned, read from the returned blocks only."""
    st_ = stage_map(v)
    rows = [("Suspicious regions", st_.get("Detector")), ("Image quality gate", st_.get("Quality and OOD gate")),
            ("Lung crop", st_.get("Lung crop")), ("Classifier", st_.get("Classifier")),
            ("Input file", st_.get("Read input"))]
    items = []
    for label, s in rows:
        state = s["state"] if s else "missing"
        items.append(f'<li><span class="l">{tick(state)}{esc(label)}</span><span class="r">{esc(stage_text(s))}</span>'
                     f'<span class="tb-sr">: {STAGE_WORD[state]}</span></li>')
    if any(d.startswith("Lesion link rule") for d in v.details):
        items.append(f'<li><span class="l">{tick("warn")}Lesion link rule</span><span class="r">changed the category'
                     f'</span></li>')
    return (f'<section class="tb-card" style="margin-top:1rem" aria-label="Key findings"><h3>Key findings</h3>'
            f'<ul class="tb-list">{"".join(items)}</ul></section>')


def figures_card(v: CaseView) -> str:
    total = v.timing_ms.get("total")
    figs = [("TB score (not calibrated)", f"{v.score * 100:.1f}%") if v.probability is None and v.score is not None
            else ("TB probability (calibrated)", DASH if v.probability is None else f"{v.probability * 100:.1f}%"),
            ("Lesions detected", DASH if v.n_lesions is None else str(v.n_lesions)),
            ("Processing time (R4)", DASH if total is None else f"{int(total):,} ms"),
            ("Thresholds (locked)", DASH if v.thresholds is None else f"{v.thresholds[0]:.2f} / {v.thresholds[1]:.2f}")]
    cells = "".join(f'<div class="tb-fig tb-tilt"><div class="k">{esc(k)}</div><div class="v">{esc(val)}</div></div>'
                    for k, val in figs)
    return (f'<section class="tb-card" style="margin-top:1rem" aria-label="Figures"><h3>Figures</h3>'
            f'<div class="tb-figs">{cells}</div></section>')


STEPS = [("Upload X-ray", ()),
         ("Preprocess", ("Quality and OOD gate", "Lung crop")),
         ("AI analysis", ("Classifier", "Detector")),
         ("Results", ("Triage",))]


def _step_from_stages(v: CaseView, names: tuple[str, ...]) -> tuple[str, str]:
    """Combine the R4 stage states behind one step: stopped (fail), check (warn / not reported), done."""
    found = [s for s in v.stages if s["name"] in names]
    kinds = {s["state"] for s in found}
    if not found or kinds <= {"skipped"}:
        return "skipped", "not reached"
    for bad in ("fail", "warn", "missing"):
        hit = next((s for s in found if s["state"] == bad), None)
        if hit is not None:
            return bad, f'{hit["name"]}: {stage_text(hit)}'
    return "ok", " · ".join(stage_text(s) for s in found)


def workflow_card(n_files: int, v: CaseView) -> str:
    """The four workflow steps for the open case, from what R4 returned."""
    steps = [("ok", STEPS[0][0], f"{plural(n_files, 'file')} added")]
    for i in (1, 2):
        state, note = _step_from_stages(v, STEPS[i][1])
        steps.append((state, STEPS[i][0], note))
    steps.append(("ok", "Results", f"Triage: {result_text(v)}") if v.category is not None
                 else ("warn", "Results", f"No verdict: {result_text(v)}"))
    items = "".join(f'<li><span class="l">{tick(state)}{esc(title)}</span><span class="r">{esc(note)}</span></li>'
                    for state, title, note in steps)
    return (f'<section class="tb-card" style="margin-top:1rem"><h3>Workflow</h3>'
            f'<ol class="tb-flow" aria-label="Workflow">{items}</ol></section>')


def trace_card(v: CaseView) -> str:
    items = "".join(
        f'<li>{tick(s["state"])}<span class="t">{esc(s["name"])}<span class="tb-sr">: {STAGE_WORD[s["state"]]}'
        f'</span></span><span class="s">{esc(s["note"] or STAGE_WORD[s["state"]])}</span></li>' for s in v.stages)
    return f'<ol class="tb-trace" aria-label="Pipeline stages">{items}</ol>'


def stage_note(title: str, note: str) -> str:
    return f'<div class="tb-stage-note"><b>{esc(title)}</b>{esc(note)}</div>'


HEAT_STOPS = [(0.0, (12, 22, 60)), (0.35, (32, 140, 150)), (0.6, (240, 200, 80)), (0.8, (232, 112, 74)),
              (1.0, (255, 240, 230))]


def heatmap_image(path: str) -> Image.Image | None:
    """The returned explanation heatmap as an image: an image file as is, or a 2-D ``.npy`` array scaled to
    0..1 and coloured (dark = low, bright = high). None if it cannot be read."""
    try:
        if Path(path).suffix.lower() != ".npy":
            return Image.open(path)
        a = np.squeeze(np.load(path, allow_pickle=False)).astype(float)
        if a.ndim != 2 or not np.isfinite(a).all():
            return None
        a = (a - a.min()) / (np.ptp(a) or 1.0)
        xs = [t for t, _ in HEAT_STOPS]
        rgb = np.stack([np.interp(a, xs, [c[i] for _, c in HEAT_STOPS]) for i in range(3)], axis=-1)
        return Image.fromarray(rgb.astype(np.uint8))
    except Exception:  # unreadable or unexpected file: the view says so
        return None


def open_upload(data: bytes) -> Image.Image:
    """The upload as R4 sees it: EXIF orientation applied, as ``p1_data.ingest.standardise`` does, so a
    rotated phone photo is shown the right way up and the detector boxes (D24 frame) land where they belong."""
    return ImageOps.exif_transpose(Image.open(BytesIO(data)))


def original_image(name: str, data: bytes) -> Image.Image | None:
    if Path(name).suffix.lower() == ".dcm":
        return None
    try:
        return open_upload(data)
    except Exception:  # unreadable uploads have no preview; the result card says why
        return None


def visual_tab(name: str, data: bytes, v: CaseView) -> None:
    """Viewer: the upload, and the explanation outputs only when R4 returned them (never an example)."""
    has_overlay = bool(v.overlay_path and Path(v.overlay_path).exists())
    has_heat = bool(v.heatmap_path and Path(v.heatmap_path).exists())
    original = original_image(name, data)
    has_boxes = bool(v.boxes) and original is not None
    views = (["Original"] + (["Lesion boxes"] if has_boxes else []) + (["Grad-CAM overlay", "Compare"] if has_overlay
             else []) + (["Heatmap"] if has_heat else []))
    default = "Grad-CAM overlay" if has_overlay else "Lesion boxes" if has_boxes else "Original"
    a, b = st.columns([3, 1], vertical_alignment="center")
    mode = a.segmented_control("View", views, default=default,
                               key=f"view-{v.case_id}", label_visibility="collapsed") or "Original"
    invert = b.toggle("Invert", key="invert")
    if not (has_overlay or has_heat):
        _html('<div class="tb-viewer-note">R4 returned no Grad-CAM output for this case'
              + ('' if has_boxes else '; only the original is shown') + '. Lung mask not returned by R4.</div>')
    with st.container(key="tb-stage-inv" if invert else "tb-stage"):
        _html(f'<div class="tb-corners" aria-hidden="true"><span></span><span></span><span></span><span></span>'
              f'<span class="tb-hud tl">{esc(mode.upper())}</span><span class="tb-hud tr">R4 OUTPUT</span></div>')
        if mode == "Lesion boxes" and has_boxes:
            st.image(draw_boxes(original, v.boxes), width="stretch",
                     caption=f"{plural(len(v.boxes), 'detector box', 'detector boxes')} as returned (cyan, with score)")
        elif mode == "Compare":
            l, r = st.columns(2, gap="small")
            if original is not None:
                l.image(original, caption="Original", width="stretch")
            else:
                with l:
                    _html(stage_note("No preview", "DICOM or unreadable file."))
            r.image(str(v.overlay_path), caption="Grad-CAM overlay (as returned)", width="stretch")
        elif mode == "Grad-CAM overlay":
            st.image(str(v.overlay_path), width="stretch")
        elif mode == "Heatmap":
            heat = heatmap_image(str(v.heatmap_path))
            if heat is None:
                _html(stage_note("Heatmap not readable", "R4 returned a heatmap file this viewer cannot open."))
            else:
                st.image(heat, caption="Grad-CAM heatmap as returned (dark low, bright high)", width="stretch")
        elif original is not None:
            st.image(original, width="stretch")
        elif Path(name).suffix.lower() == ".dcm":
            _html(stage_note("DICOM preview not shown", "R4 read the file directly."))
        else:
            _html(stage_note("No preview", "The file could not be opened as an image."))
    _html(f'<div class="tb-viewer-foot"><code>{esc(name)}</code><span>{len(data) / 1024:,.0f} KB</span></div>')


def regions_tab(name: str, data: bytes, v: CaseView) -> None:
    if v.boxes:
        original = original_image(name, data)
        if original is not None:
            st.image(draw_boxes(original, v.boxes), width="stretch",
                     caption="Detector boxes as returned (cyan, with score), drawn on the upload")
        _html('<p class="tb-viewer-note">Coordinates are in the detector\'s frame: the full image resized to '
              '512 × 512 (D24), scaled here to the upload\'s size. '
              + ("" if original is not None else "No preview for this file, so the boxes are listed only. ")
              + 'These are attention aids for the reader, not diagnoses.</p>')
        st.dataframe([{"x1": b["xyxy"][0], "y1": b["xyxy"][1], "x2": b["xyxy"][2], "y2": b["xyxy"][3],
                       "score": b["score"]} for b in v.boxes], hide_index=True, width="stretch")
    else:
        _html(f'<div class="tb-soft"><div><b>No lesion boxes returned</b>Detector stage: '
              f'{esc(stage_text(stage_map(v).get("Detector")))}.</div></div>')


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


def build_pdf(name: str, data: bytes, v: CaseView) -> bytes | None:
    """The R3 one-page case report (``p3_ops.api.make_pdf_with_original``) as bytes, or None if R3 cannot
    build it. The original goes in as the 512x512 greyscale R4 reads (none for DICOM); the PDF is written to a
    temporary folder that is removed before this returns."""
    if v.result is None:
        return None
    try:
        from p3_ops.api import make_pdf_with_original
        img = original_image(name, data)
        arr = np.asarray(img.convert("L").resize((512, 512))) if img is not None else None
        with tempfile.TemporaryDirectory(prefix="p1_pdf_") as folder:
            return Path(make_pdf_with_original(v.result, image=arr, out_path=Path(folder) / "case.pdf")).read_bytes()
    except (ImportError, ValueError, OSError):
        return None


def case_pdf(k: str, name: str, data: bytes, v: CaseView) -> bytes | None:
    cache = st.session_state.setdefault("pdfs", {})
    if k not in cache:
        cache[k] = build_pdf(name, data, v)
    return cache[k]


def case_page() -> None:
    s = store()
    keys, rows = ordered(s)
    order = [keys[int(r["key"])] for r in rows]
    k = st.session_state.get("open_case")
    if k not in s:
        k = order[0]
        st.session_state["open_case"] = k
    pos = order.index(k)
    name, v, data = s[k]

    st.button("Results", key="back", icon=":material/arrow_back:", type="tertiary", on_click=go, args=("results",))
    head, act = st.columns([1.2, 1.55], vertical_alignment="bottom")
    with head:
        _html(f'<div class="tb-case-h"><h1>{esc(name)}</h1><div class="tb-crumb">Case ID <code>{esc(v.case_id)}'
              f'</code></div></div>')
    with act:
        with st.container(key="tb-pager"):
            p1, p2, p3, pdf, dl = st.columns([.42, 1, .42, 1.45, 1.05], gap="small", vertical_alignment="center")
            p1.button("", key="prev", icon=":material/chevron_left:", help="Previous case", disabled=pos == 0,
                      on_click=go, args=("case", order[max(pos - 1, 0)]))
            p2.markdown(f'<div class="tb-pos">Case {pos + 1} of {len(order)}</div>', unsafe_allow_html=True)
            p3.button("", key="next", icon=":material/chevron_right:", help="Next case",
                      disabled=pos == len(order) - 1, on_click=go, args=("case", order[min(pos + 1, len(order) - 1)]))
            safe = re.sub(r"[^A-Za-z0-9_.-]", "_", v.case_id) or "case"
            dl.download_button("JSON", data=result_json(v), file_name=f"{safe}.json",
                               mime="application/json", icon=":material/download:", width="stretch",
                               help="This case's dashboard view as JSON. Not a clinical report.")

    left, right = st.columns([1.5, 1], gap="large")
    with left:
        with st.container(key="tb-card-viewer"):
            tabs = st.tabs(["Visual analysis", f"Detected regions ({len(v.boxes)})", "Pipeline details"])
            with tabs[0]:
                visual_tab(name, data, v)
            with tabs[1]:
                regions_tab(name, data, v)
            with tabs[2]:
                details_tab(v)
    with right:
        _html(verdict_card(v) + findings_card(v) + figures_card(v) + workflow_card(len(s), v)
              + '<div class="tb-caveat">ⓘ Decision support only — not a diagnosis.</div>')
    # Filled in last so the case itself appears first; R3 builds the PDF once per case in this session.
    report = case_pdf(k, name, data, v)
    pdf.download_button("PDF report", data=report or b"", file_name=f"{safe}_report.pdf",
                        mime="application/pdf", icon=":material/picture_as_pdf:", width="stretch",
                        type="primary", key="pdf", disabled=report is None,
                        help="One-page case report (R3): result, thresholds, versions, disclaimer and scope."
                        if report else "R3 could not build a PDF for this case.")


# ---------------------------------------------------------------------------- operating point page (P1-14)

OP_ROOT = REPO  # where the D23 record and the C13 curve are read from (tests point it at a temporary folder)


def reset_lower(t_lower: float) -> None:
    st.session_state["thr-lower"] = t_lower
    st.session_state.pop("override-msg", None)


def log_overrides(views: list[CaseView], t_lower: float, t_upper: float) -> None:
    """Write one C15 line per triaged case with operating_point="user_override" (R3 log_case). Logs copies:
    the stored results and their category_final are not touched."""
    from p3_ops.api import LogError, log_case
    done = 0
    try:
        for v in views:
            if what_if(v, t_lower, t_upper) is not None:
                log_case(override_record(v, t_lower, t_upper), "user_override")
                done += 1
        st.session_state["override-msg"] = ("ok", f"Override logged for {plural(done, 'case')} at lower "
                                                  f"threshold {t_lower:.4f} (operating point: user override).")
    except (LogError, OSError, ValueError) as exc:
        st.session_state["override-msg"] = ("error", f"Override not logged after {plural(done, 'case')}: {exc}")


def curve_chart(curve, op: OperatingPoint, t: float):
    import altair as alt
    import pandas as pd
    long = curve.melt(id_vars="t_lower", value_vars=["sensitivity", "specificity"], var_name="measure",
                      value_name="value")
    lines = alt.Chart(long).mark_line(strokeWidth=2.5).encode(
        x=alt.X("t_lower:Q", title="Lower threshold"), y=alt.Y("value:Q", title="Calibration split",
                                                                 axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("measure:N", title=None, scale=alt.Scale(range=[STATUS["TB"]["color"], "#136f5f"])),
        strokeDash=alt.StrokeDash("measure:N", title=None, scale=alt.Scale(range=[[1, 0], [6, 3]])),
        tooltip=[alt.Tooltip("t_lower:Q", format=".4f"), "measure:N", alt.Tooltip("value:Q", format=".1%")])
    marks = pd.DataFrame({"t_lower": [op.t_lower, t], "label": ["Locked D23", "What-if"]})
    rules = alt.Chart(marks).mark_rule(strokeWidth=2).encode(
        x="t_lower:Q", strokeDash=alt.condition(alt.datum.label == "What-if", alt.value([4, 3]), alt.value([1, 0])),
        color=alt.value("#3f4655"), tooltip=["label:N", alt.Tooltip("t_lower:Q", format=".4f")])
    text = alt.Chart(marks).mark_text(align="left", dx=4, dy=-6, fontWeight="bold").encode(
        x="t_lower:Q", y=alt.value(12), text="label:N", color=alt.value("#3f4655"))
    return (lines + rules + text).properties(height=280)


def thresholds_page() -> None:
    s = store()
    views = [s[k][1] for k in s]
    op = locked_operating_point(OP_ROOT)
    with st.container(key="tb-narrow"):
        _html(page_head("Operating point", "The locked triage thresholds, and what moving the lower one would "
                        "change. Stored results never change here.", eyebrow="Thresholds · D23") + review_note())
        if op is None:
            _html(f'<div class="tb-soft is-light"><div><b>No locked operating point yet</b>{esc(NOT_LOCKED_NOTE)}'
                  '</div></div>')
            return
        st.session_state.setdefault("thr-lower", op.t_lower)
        with st.container(key="tb-thr-ctl"):
            t = st.slider("Lower threshold (what-if)", min_value=0.0, max_value=float(op.t_upper), step=0.0001,
                          format="%.4f", key="thr-lower",
                          help="Cases below it are Not TB, between it and the upper threshold Refer. Only a "
                               "preview: the locked value is D23.")
            changed = abs(t - op.t_lower) > 1e-9
            st.button("Back to the locked D23 value", key="thr-reset", icon=":material/lock:", on_click=reset_lower,
                      args=(op.t_lower,), disabled=not changed)
        _html(f'<div class="tb-thr tb-stagger">'
              f'<div class="tb-tilt" style="{tone(STATUS["NOT_TB"])}"><small>Locked lower · D23</small>'
              f'<b>{op.t_lower:.4f}</b>{LOCK} default</div>'
              f'<div class="tb-tilt" style="{tone(STATUS["REFER"] if changed else STATUS["NOT_TB"])}"><small>What-if lower'
              f'</small><b>{t:.4f}</b>{"preview only" if changed else "same as locked"}</div>'
              f'<div class="tb-tilt" style="{tone(STATUS["TB"])}"><small>Upper · D23</small><b>{op.t_upper:.4f}</b>'
              f'{LOCK} fixed</div></div>')

        curve = load_curve(op, OP_ROOT)
        _html('<div class="tb-h2">Calibration split (C13)</div>')
        if curve is None:
            _html(f'<div class="tb-soft is-light"><div><b>Operating curve not in the repository yet</b>D23 names '
                  f'<code>{esc(op.curve_path)}</code>; sensitivity and specificity appear once P4 commits it.'
                  '</div></div>')
        else:
            at_lock, at_t = curve_at(curve, op.t_lower), curve_at(curve, t)
            figs = [("Sensitivity at locked", at_lock["sensitivity"]), ("Specificity at locked", at_lock["specificity"]),
                    ("Sensitivity at what-if", at_t["sensitivity"]), ("Specificity at what-if", at_t["specificity"])]
            _html('<div class="tb-figs">' + "".join(
                f'<div class="tb-fig tb-tilt"><div class="k">{esc(k)}</div><div class="v">{val * 100:.1f}%</div></div>'
                for k, val in figs) + '</div>'
                  f'<p class="tb-small">{esc(CURVE_NOTE)} n = {at_lock["n_tb"]} TB and {at_lock["n_non_tb"]} not TB. '
                  f'What-if figures are read from the nearest C13 row (lower {at_t["t_lower"]:.4f}).</p>')
            st.altair_chart(curve_chart(curve, op, t), width="stretch")

        triaged = [(s[k][0], v) for k, v in zip(s, views) if what_if(v, t, op.t_upper) is not None]
        _html('<div class="tb-h2">This session</div>')
        if not triaged:
            _html('<div class="tb-soft is-light"><div><b>No triaged cases in this session</b>Analyse X-rays to see '
                  'how their category would change at the what-if threshold.</div></div>')
            return
        rows = [{"File": name, "Stored category": STATUS[v.category]["label"],
                 "What-if category": STATUS[what_if(v, t, op.t_upper)]["label"],
                 "Changes": "yes" if what_if(v, t, op.t_upper) != v.category else ""} for name, v in triaged]
        st.dataframe(rows, hide_index=True, width="stretch")
        n_changed = sum(r["Changes"] == "yes" for r in rows)
        _html(f'<p class="tb-small">{plural(n_changed, "case")} would change category. The stored categories above '
              'stay as R4 returned them.</p>')
        st.button(f"Log this override for {plural(len(triaged), 'case')}", key="thr-log", icon=":material/edit_note:",
                  disabled=not changed, on_click=log_overrides, args=([v for _, v in triaged], t, op.t_upper),
                  help="Writes one prediction-log line per case with operating point 'user override'.")
        msg = st.session_state.get("override-msg")
        if msg:
            (st.success if msg[0] == "ok" else st.error)(msg[1])


# ---------------------------------------------------------------------------- about page

def about_page() -> None:
    s = store()
    views = [s[k][1] for k in s]
    c = counts(views)
    review = ("R4 providers reviewed by P4." if PROVIDERS_REVIEWED else NOT_REVIEWED_BANNER)
    target = WHO_TARGET_INFO.split(":", 1)[-1].strip()
    goals = {k.lower(): int(n) for k, n in re.findall(r"(Sensitivity|Specificity)\s*>=\s*(\d+)%", WHO_TARGET_INFO)}
    scope = SCOPE_HONESTY_TEXT.split(":", 1)[-1].strip()
    lo_hi = locked_thresholds(views)
    if lo_hi:
        lo, hi = lo_hi
        thresholds = (f'<div class="tb-thr tb-stagger"><div class="tb-tilt" style="{tone(STATUS["NOT_TB"])}"><small>Lower</small><b>{lo:.2f}</b>'
                      f'Not TB below</div><div class="tb-tilt" style="{tone(STATUS["REFER"])}"><small>Between</small>'
                      f'<b>Refer</b>Expert review</div><div class="tb-tilt" style="{tone(STATUS["TB"])}"><small>Upper</small><b>{hi:.2f}</b>'
                      f'TB at or above</div></div><p class="tb-small" style="margin-top:.7rem">{LOCK} Locked and '
                      f'read-only: from the locked decisions, as returned by R4.</p>')
    else:
        thresholds = ('<div class="tb-soft is-light"><div><b>Shown once a case returns a verdict</b>They come from the locked '
                      'decisions, as returned by R4, and cannot be changed here.</div></div>')
    goal_cards = "".join(
        f'<div class="tb-card tb-tilt tb-target">{ring(pct / 100, STATUS["NOT_TB"], (), f"≥{pct}%", "target", f"WHO target: {k} at least {pct} percent", sm=True)}'
        f'<div class="tx"><b>{k.title()} target</b><span>WHO goal for a triage CAD tool. It is a target, not a '
        f'result measured by this dashboard.</span></div></div>' for k, pct in goals.items())
    layers = [("is-warn" if not PROVIDERS_REVIEWED else "", "!",
               f'R4 providers {"reviewed" if PROVIDERS_REVIEWED else "not reviewed"}',
               "Reviewed by P4." if PROVIDERS_REVIEWED else "Pending the P4 review."),
              ("", LOCK, "Thresholds locked", "Read-only; they come from the locked decisions.") if lo_hi else
              ("is-warn", "!", "No thresholds returned", "R4 gives a score but no category until D22 and D23 "
               "are locked."),
              ("", "✓", "Decision support only", "Never a standalone diagnosis.")]
    layer_html = "".join(f'<div class="tb-tilt {cls}"><i aria-hidden="true">{ic}</i><b>{esc(t)}</b>{esc(d)}</div>'
                         for cls, ic, t, d in layers)
    with st.container(key="tb-narrow"):
        _html(page_head("About & safety", "What this tool is for, what it is not, and the state of this session.",
                        eyebrow="Safety first")
              + f'<section class="tb-safety" role="note"><h3>Review status</h3><p>'
              f'<b>Not for clinical or study use.</b> {esc(review)}</p><div class="tb-layer tb-stagger">{layer_html}'
              f'</div></section>'
              f'<div class="tb-h2">Intended use</div><div class="tb-targets tb-stagger">{goal_cards}'
              f'<div class="tb-card tb-tilt tb-tpp"><b>Target product profile</b><span>{esc(target)}</span>'
              f'<span class="tb-small">Screening and triage of pulmonary TB on chest X-rays; prioritises cases for '
              f'confirmatory testing.</span></div></div>'
              f'<div class="tb-h2">Operating thresholds</div>{thresholds}'
              f'<div class="tb-h2">This session</div><div class="tb-stats tb-stagger">'
              f'<div class="tb-tilt"><small>Cases</small><b>{counter(len(views))}</b></div>'
              f'<div class="tb-tilt"><small>TB priority</small><b class="is-tb">{counter(c["TB"])}</b></div>'
              f'<div class="tb-tilt"><small>With a verdict</small><b>{counter(len(views) - c["NONE"])}</b></div>'
              f'<div class="tb-tilt"><small>No verdict</small><b>{counter(c["NONE"])}</b></div></div>')
        cl, note = st.columns([1, 2.4], vertical_alignment="center")
        with cl.popover("Clear results", icon=":material/delete:", disabled=not s):
            st.markdown(f"Forget all {plural(len(s), 'result')} from this session?")
            st.button("Clear results", key="clear-about", type="primary", on_click=clear, width="stretch")
        note.markdown('<span class="tb-small">Results live only in this browser tab.</span>', unsafe_allow_html=True)
        _html('<div class="tb-h2">Research prototype</div><p class="tb-p">For screening and triage only. Not a '
              'standalone diagnosis. Each file goes to a private temporary file that is deleted as soon as R4 returns; '
              'model version, split, decisions hash and timing of every case are under Pipeline details.</p>'
              f'<div class="tb-h2">Disclaimer</div><p class="tb-disc">{esc(DISCLAIMER_TEXT)}</p>'
              f'<p class="tb-p"><b>Scope &amp; limitations.</b> {esc(scope)}</p>')


# ---------------------------------------------------------------------------- app

def main() -> None:
    st.set_page_config(page_title="TB-Triage · Chest X-ray triage", layout="wide",
                       initial_sidebar_state="auto")
    _html(CSS)
    with st.container(key="tb-fx"):
        st.iframe(WEB / "fx.html", height=1)  # bundled page; container hidden
    s = store()
    page = st.session_state.setdefault("page", "upload")
    if page not in ("upload", "results", "case", "thresholds", "about") or (page in ("results", "case") and not s):
        page = st.session_state["page"] = "upload"
    sidebar(page, len(s))
    {"upload": upload_page, "results": results_page, "case": case_page, "thresholds": thresholds_page,
     "about": about_page}[page]()
    scroll_to_top()
    _html(footer(next(iter(s.values()))[1].disclaimer if s else DISCLAIMER_TEXT))


def footer(disclaimer: str) -> str:
    """Shown under every page (P1-15): the decision-support disclaimer and the scope-honesty text, both from
    the single source in tbcore.disclaimer."""
    return (f'<footer class="tb-foot" role="contentinfo"><b>Decision support only</b> · {esc(disclaimer)}'
            f'<span class="tb-scope">{esc(SCOPE_HONESTY_TEXT)}</span></footer>')


if __name__ == "__main__":
    main()
