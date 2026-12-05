"""Design system for the P1 dashboard: tokens, components and states, injected once per page.

Colour roles (each colour has one job):
- navy: sidebar, primary text, structure;
- teal: primary actions, the active step, the selected case, focus rings;
- sky blue: secondary surfaces, info panels, table headers, the upload area;
- category colours from ``p1_app.view.STATUS``: muted red (TB, and the clinical-use warning), amber (Refer and
  attention), soft green (Not TB and completed states), grey (no verdict). They always appear with an icon
  and a text label.
Every text pair meets WCAG AA (4.5:1). Fonts are local system stacks (see .streamlit/config.toml).
"""

UPLOAD_ICON = (
    "data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='22' height='22' viewBox='0 0 24 24' "
    "fill='none' stroke='%230f766e' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'>"
    "<path d='M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4'/><path d='m17 8-5-5-5 5'/><path d='M12 3v12'/></svg>")

CSS = """
<style>
:root {
  --bg: #f6f5f1; --surface: #ffffff; --surface-2: #fbfaf7; --surface-3: #f0eee9;
  --ink: #15233b; --ink-2: #4a5568; --ink-3: #5d6573;
  --line: #e4e1da; --line-strong: #d3cfc6;
  --navy: #13294b; --navy-2: #1c3866; --navy-line: #2e4a7a; --navy-ink: #eef3fa; --navy-muted: #a9bfdc;
  --navy-label: #8fc1e8;
  --teal: #0f766e; --teal-ink: #0b5a54; --teal-tint: #e2f3f1; --teal-line: #9fd3cc; --teal-ring: rgba(15, 118, 110, .30);
  --sky: #e9f2fb; --sky-2: #f3f8fd; --sky-line: #c4dbf2; --sky-ink: #1d4f80;
  --red: #c0453f; --red-ink: #8a2222; --red-tint: #fbeceb; --red-line: #efc5c2;
  --amber: #d69e2e; --amber-ink: #7a4b00; --amber-tint: #fdf3dc; --amber-line: #f1d9a6;
  --green: #2f855a; --green-ink: #1e6b41; --green-tint: #e6f4ec; --green-line: #bfe0cb;
  --r-sm: 6px; --r-md: 10px; --r-lg: 14px;
  --sh-1: 0 1px 2px rgba(19, 41, 75, .06), 0 1px 1px rgba(19, 41, 75, .03);
  --sh-2: 0 1px 2px rgba(19, 41, 75, .06), 0 10px 24px -12px rgba(19, 41, 75, .20);
  --sans: 'Segoe UI Variable Text', 'Segoe UI', system-ui, -apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif;
  --serif: 'Iowan Old Style', 'Sitka Heading', Charter, 'Bitstream Charter', Cambria, Georgia, serif;
  --mono: 'Cascadia Mono', 'SF Mono', Menlo, Consolas, 'Liberation Mono', monospace;
  --ease: cubic-bezier(.2, .7, .2, 1);
}

/* ---------- Page frame ---------- */
header[data-testid="stHeader"] { background: transparent; height: 2.5rem; }
.block-container { padding: 2.6rem 2.2rem 3rem; max-width: 1320px; }
.tb-sr { position: absolute; width: 1px; height: 1px; overflow: hidden; clip: rect(0 0 0 0); white-space: nowrap; }
.tb-num, .tb-tile .val, .tb-hero .v, .tb-kv dd, .tb-table td { font-variant-numeric: lining-nums tabular-nums !important; }

/* ---------- Sidebar: navy navigation panel ---------- */
section[data-testid="stSidebar"] { background: var(--navy); border-right: 1px solid var(--navy-line); }
section[data-testid="stSidebar"] > div { padding-top: 1.1rem; }
section[data-testid="stSidebar"] .stButton { margin-top: .75rem; }
section[data-testid="stSidebar"] .stButton > button { background: transparent; color: var(--navy-ink);
           border: 1px solid var(--navy-line); box-shadow: none; }
section[data-testid="stSidebar"] .stButton > button:hover:not(:disabled) { background: var(--teal); border-color: var(--teal);
           color: #fff; }
section[data-testid="stSidebar"] .stButton > button:disabled { color: var(--navy-muted); opacity: .55; }
section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] svg,
section[data-testid="stSidebar"] [data-testid="stSidebarHeader"] svg { color: var(--navy-ink); fill: var(--navy-ink); }
.tb-side-brand { display: flex; align-items: center; gap: .65rem; padding-bottom: 1rem; margin-bottom: .2rem;
                 border-bottom: 1px solid var(--navy-line); }
.tb-side-brand .tb-mark { width: 32px; height: 32px; border-radius: 8px; background: var(--teal); box-shadow: none; }
.tb-side-brand .tb-mark i { width: 12px; height: 12px; }
.tb-side-brand .tb-mark i::after { background: #bfeae4; }
.tb-side-brand b { font: 600 1.02rem/1.1 var(--serif); color: #fff; }
.tb-side-brand span { display: block; font-size: .74rem; color: var(--navy-muted); margin-top: .1rem; }
.tb-side h5 { font: 600 .7rem/1 var(--sans) !important; letter-spacing: .08em; text-transform: uppercase;
              color: var(--navy-label) !important; margin: 1.25rem 0 .6rem !important; padding: 0 !important; }
.tb-panel { background: var(--navy-2); border: 1px solid var(--navy-line); border-radius: var(--r-md); padding: .7rem .8rem; }
.tb-kv { display: grid; grid-template-columns: 1fr auto; gap: .3rem .8rem; margin: 0; }
.tb-kv dt, .tb-kv dd { font-size: .84rem !important; line-height: 1.45; margin: 0; }
.tb-kv dt { color: var(--navy-muted); }
.tb-kv dd { color: #fff; font-weight: 600; text-align: right; }
.tb-kv .is-tb { color: #f4b4ae; } .tb-kv .is-ok { color: #9fdcb7; } .tb-kv .is-none { color: var(--navy-muted); }
.tb-side p { font-size: .8rem !important; color: var(--navy-muted) !important; margin: .55rem 0 0 !important; line-height: 1.5; }
.tb-lock { display: inline-flex; align-items: center; gap: .35rem; font-size: .72rem; color: #bfeae4; margin-top: .55rem;
           background: rgba(95, 196, 184, .14); border: 1px solid rgba(95, 196, 184, .35); border-radius: 999px; padding: .12rem .55rem; }

/* ---------- Header ---------- */
.tb-header { display: flex; justify-content: space-between; align-items: center; gap: 1rem; flex-wrap: wrap;
             padding-bottom: 1rem; margin-bottom: 1rem; border-bottom: 1px solid var(--line); }
.tb-brand { display: flex; align-items: center; gap: .8rem; min-width: 0; }
.tb-mark { width: 40px; height: 40px; border-radius: 10px; background: var(--navy); color: #fff; flex: none;
           display: grid; place-items: center; box-shadow: var(--sh-1); }
.tb-mark i { display: block; width: 15px; height: 15px; border: 2px solid #fff; border-radius: 3px; position: relative; }
.tb-mark i::after { content: ""; position: absolute; inset: 3px; background: #5fc4b8; border-radius: 1px; }
.tb-product { font: 600 1.5rem/1.15 var(--serif) !important; color: var(--navy) !important; letter-spacing: -.005em;
              margin: 0 !important; padding: 0 !important; }
.tb-header h1 a { display: none !important; }
.tb-tagline { color: var(--ink-3); font-size: .86rem; margin-top: .12rem; }
.tb-pills { display: flex; gap: .4rem; flex-wrap: wrap; }
.tb-pill { display: inline-flex; align-items: center; gap: .4rem; border: 1px solid var(--line); background: var(--surface);
           border-radius: 999px; padding: .26rem .7rem; font-size: .76rem; color: var(--ink-2); white-space: nowrap; }
.tb-pill b { font-weight: 600; }
.tb-pill .d { width: 7px; height: 7px; border-radius: 50%; background: var(--ink-3); }
.tb-pill.is-alert { border-color: var(--red-line); background: var(--red-tint); color: var(--red-ink); }
.tb-pill.is-alert .d { background: var(--red); }
.tb-pill.is-teal { border-color: var(--teal-line); background: var(--teal-tint); color: var(--teal-ink); }
.tb-pill.is-teal .d { background: var(--teal); }
.tb-pill.is-sky { border-color: var(--sky-line); background: var(--sky); color: var(--sky-ink); }
.tb-pill.is-sky .d { background: #3b82c4; }
.tb-pill.is-ok { border-color: var(--green-line); background: var(--green-tint); color: var(--green-ink); }
.tb-pill.is-ok .d { background: var(--green); }

/* ---------- Clinical-use warning: red, always visible ---------- */
.tb-alert { display: flex; gap: .85rem; align-items: flex-start; background: var(--red-tint);
            border: 1px solid var(--red-line); border-left: 6px solid var(--red); border-radius: var(--r-md);
            padding: .85rem 1.05rem; color: var(--red-ink); margin-bottom: 1.1rem; box-shadow: var(--sh-1); }
.tb-alert svg { flex: none; margin-top: .05rem; color: var(--red); }
.tb-alert strong { display: block; font-size: .98rem; color: var(--red-ink); }
.tb-alert span { font-size: .86rem; }

/* ---------- Process indicator: done = green, active = teal, upcoming = grey ---------- */
.tb-steps { list-style: none; display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: .5rem;
            margin: 0 0 1.1rem; padding: 1rem 1.2rem .95rem; background: var(--surface); border: 1px solid var(--line);
            border-radius: var(--r-lg); box-shadow: var(--sh-1); }
.tb-steps > li { margin: 0; padding: 0; }
.tb-steps > li::before { display: none !important; }
.tb-step { position: relative; min-width: 0; padding: .2rem 0; }
.tb-step:not(:last-child)::after { content: ""; position: absolute; left: 38px; right: 10px; top: calc(.2rem + 13px);
            height: 0; border-top: 2px dashed var(--line-strong); }
.tb-step.is-done:not(:last-child)::after { border-top: 2px solid var(--green); }
.tb-node { display: grid; place-items: center; width: 28px; height: 28px; border-radius: 50%;
           font: 700 .78rem/1 var(--sans); background: var(--surface); border: 2px solid var(--line-strong);
           color: var(--ink-3); transition: background .18s var(--ease), border-color .18s var(--ease); }
.tb-step.is-done .tb-node { background: var(--green); border-color: var(--green); color: #fff; }
.tb-step.is-active .tb-node { background: var(--teal); border-color: var(--teal); color: #fff; box-shadow: 0 0 0 4px var(--teal-ring); }
.tb-step.is-active .tb-step-title { color: var(--teal-ink); font-weight: 700; }
.tb-step.is-attention .tb-node { border-color: var(--amber); color: var(--amber-ink); background: #fff; }
.tb-step-body { margin-top: .55rem; min-width: 0; }
.tb-step-title { font-weight: 600; font-size: .9rem; color: var(--ink); }
.tb-step-note { font-size: .8rem; color: var(--ink-3); margin-top: .1rem; }
.tb-step.is-done .tb-step-note { color: var(--green-ink); }
.tb-step.is-active .tb-step-note { color: var(--teal-ink); }
.tb-step.is-attention .tb-step-note { color: var(--amber-ink); }

/* ---------- Upload area: sky surface, teal action ---------- */
[data-testid="stFileUploader"] > label p { font-weight: 600; color: var(--navy); font-size: .95rem; }
[data-testid="stFileUploaderDropzone"] { background: var(--sky-2); border: 1.5px dashed #8fb9e3;
            border-radius: var(--r-lg); padding: 1.5rem 1.3rem; gap: 1rem;
            transition: border-color .15s var(--ease), background .15s var(--ease), box-shadow .15s var(--ease); }
[data-testid="stFileUploaderDropzone"]::before { content: ""; flex: none; width: 46px; height: 46px; border-radius: 12px;
            background: var(--teal-tint) url("UPLOAD_ICON") center / 22px no-repeat; border: 1px solid var(--teal-line); }
[data-testid="stFileUploaderDropzone"]:hover { border-color: var(--teal); background: #eef7f6; }
[data-testid="stFileUploaderDropzone"]:focus-within { border-color: var(--teal); box-shadow: 0 0 0 4px var(--teal-ring); }
[data-testid="stFileUploaderDropzoneInstructions"] span, [data-testid="stFileUploaderDropzoneInstructions"] small { color: var(--sky-ink); }
[data-testid="stFileUploaderDropzone"] button { background: var(--teal); color: #fff; border: 1px solid var(--teal);
            font-weight: 600; border-radius: 8px; padding: .45rem 1rem; box-shadow: 0 1px 2px rgba(15, 118, 110, .25);
            transition: background .15s var(--ease); }
[data-testid="stFileUploaderDropzone"] button:hover { background: var(--teal-ink); border-color: var(--teal-ink); color: #fff; }
[data-testid="stFileUploaderDropzone"] button svg { color: #fff; fill: #fff; }
[data-testid="stFileUploaderFile"] { background: var(--surface); border: 1px solid var(--line); border-radius: var(--r-sm); }
[data-testid="stProgress"] p { color: var(--teal-ink); font-size: .84rem; font-weight: 600; }

/* ---------- Section headings: teal rule ---------- */
.tb-section { display: flex; align-items: baseline; justify-content: space-between; gap: .3rem 1rem; flex-wrap: wrap;
              margin: 1.7rem 0 .7rem; }
.tb-section .h { font: 600 1.2rem/1.2 var(--serif) !important; color: var(--navy); margin: 0 !important; padding: 0 0 0 .7rem !important;
                 border-left: 4px solid var(--teal); }
.tb-section span { font-size: .8rem; color: var(--ink-3); }

/* ---------- Summary tiles: category colour on the top edge and icon only ---------- */
.tb-tiles { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: .7rem; margin-top: .9rem; }
.tb-tile { background: var(--surface); border: 1px solid var(--line); border-top: 3px solid var(--tile-c, var(--line));
           border-radius: var(--r-md); padding: .75rem .95rem; box-shadow: var(--sh-1); }
.tb-tile .lab { display: flex; align-items: center; gap: .5rem; font-size: .8rem; color: var(--ink-2); font-weight: 600; }
.tb-tile .ic { width: 22px; height: 22px; border-radius: 6px; display: grid; place-items: center; font-size: .72rem;
               background: var(--tile-t, var(--surface-3)); color: var(--tile-c, var(--ink-3)); }
.tb-tile .val { font: 600 1.8rem/1.15 var(--serif); color: var(--ink); margin-top: .25rem; }
.tb-tile.is-total { background: var(--navy); border-color: var(--navy); }
.tb-tile.is-total .lab { color: var(--navy-muted); }
.tb-tile.is-total .val { color: #fff; }
.tb-glyph { font-size: .8rem; line-height: 1; }

/* ---------- Triage chip ---------- */
.tb-chip { display: inline-flex; align-items: center; gap: .4rem; border-radius: 999px; padding: .16rem .62rem .16rem .5rem;
           font-size: .8rem; font-weight: 600; white-space: nowrap; border: 1px solid var(--chip-l, transparent); }

/* ---------- Worklist ---------- */
.tb-table-wrap { background: var(--surface); border: 1px solid var(--line); border-radius: var(--r-lg);
                 box-shadow: var(--sh-2); overflow-x: auto; }
.tb-table-wrap:focus-visible { outline: 2px solid var(--teal); outline-offset: 2px; }
table.tb-table { width: 100%; border-collapse: separate; border-spacing: 0; font-size: .88rem; color: var(--ink); margin: 0; }
.tb-table th { text-align: left; font-weight: 600; font-size: .72rem; letter-spacing: .05em; text-transform: uppercase;
               color: var(--sky-ink); background: var(--sky); padding: .62rem .9rem; border-bottom: 1px solid var(--sky-line);
               white-space: nowrap; }
.tb-table td { padding: .62rem .9rem; border-bottom: 1px solid var(--line); vertical-align: middle; border-top: 0;
               border-left: 0; border-right: 0; }
.tb-table tbody tr:last-child td { border-bottom: 0; }
.tb-table tbody tr { transition: background .12s var(--ease); }
.tb-table tbody tr:hover { background: var(--sky-2); }
.tb-table tbody tr.is-selected { background: var(--teal-tint); }
.tb-table tbody tr.is-selected td.file { color: var(--teal-ink); font-weight: 600; }
.tb-table td.rank { width: 3.2rem; color: var(--ink-3); position: relative; }
.tb-table td.rank::before { content: ""; position: absolute; left: 0; top: 8px; bottom: 8px; width: 4px; border-radius: 0 3px 3px 0;
                            background: var(--stripe, transparent); }
.tb-table tr.is-selected td.rank { color: var(--teal-ink); font-weight: 700; }
.tb-table td.file { font-family: var(--mono); font-size: .8rem; color: var(--ink-2); max-width: 22rem; overflow: hidden;
                    text-overflow: ellipsis; white-space: nowrap; }
.tb-table td.num { text-align: right; color: var(--ink-2); white-space: nowrap; }
.tb-table th.num { text-align: right; }
.tb-prob { display: flex; align-items: center; gap: .6rem; min-width: 9.5rem; }
.tb-prob .bar { flex: 1; height: 7px; border-radius: 999px; background: var(--surface-3); overflow: hidden; }
.tb-prob .bar i { display: block; height: 100%; border-radius: 999px; background: var(--bar-c, var(--navy)); }
.tb-prob .v { width: 3.2rem; text-align: right; color: var(--ink); font-weight: 600; }
.tb-dash { color: var(--ink-3); }
.tb-selected-tag { display: inline-block; margin-left: .45rem; font: 600 .66rem/1 var(--sans); letter-spacing: .05em;
                   text-transform: uppercase; color: var(--teal-ink); background: #fff; border: 1px solid var(--teal-line);
                   border-radius: 999px; padding: .18rem .4rem; vertical-align: middle; }

/* ---------- Case workspace ---------- */
.tb-card { background: var(--surface); border: 1px solid var(--line); border-radius: var(--r-lg); box-shadow: var(--sh-2);
           padding: 1.05rem 1.2rem; }
.tb-card + .tb-card { margin-top: .8rem; }
.tb-card h4 { font: 600 .74rem/1.2 var(--sans) !important; letter-spacing: .07em; text-transform: uppercase;
              color: var(--sky-ink) !important; margin: 0 0 .75rem !important; padding: 0 !important; }
.tb-verdict { border-top: 5px solid var(--accent-c); background: linear-gradient(var(--accent-t), var(--surface) 7rem); }
.tb-verdict .head { display: flex; justify-content: space-between; align-items: center; gap: .8rem; flex-wrap: wrap; }
.tb-verdict .case-id { font-family: var(--mono); font-size: .76rem; color: var(--ink-3); background: var(--surface);
                       border: 1px solid var(--line); border-radius: 6px; padding: .1rem .4rem; }
.tb-verdict .headline { font-size: .92rem; color: var(--accent-i); font-weight: 600; margin-top: .6rem; }
.tb-hero { display: flex; align-items: baseline; gap: .2rem .6rem; flex-wrap: wrap; margin-top: .8rem; }
.tb-hero .v { font: 600 2.7rem/1 var(--serif); color: var(--ink); letter-spacing: -.01em; }
.tb-hero .l { font-size: .8rem; color: var(--ink-3); max-width: 12rem; }
.tb-meter { position: relative; display: flex; gap: 2px; height: 10px; margin: 1.15rem 0 .35rem; }
.tb-meter > span { height: 100%; }
.tb-meter > span:first-child { border-radius: 999px 0 0 999px; }
.tb-meter > span:nth-child(3) { border-radius: 0 999px 999px 0; }
.tb-marker { position: absolute; top: -6px; width: 4px; height: 22px; border-radius: 2px; background: var(--navy);
             box-shadow: 0 0 0 2px var(--surface); transform: translateX(-2px); }
.tb-scale { position: relative; height: 1.05rem; font-size: .72rem; color: var(--ink-3); font-variant-numeric: tabular-nums; }
.tb-scale span { position: absolute; transform: translateX(-50%); white-space: nowrap; }
.tb-zones { display: flex; justify-content: space-between; gap: .5rem; font-size: .74rem; margin-top: .15rem; font-weight: 600; }
.tb-zones .z-nottb { color: var(--green-ink); } .tb-zones .z-refer { color: var(--amber-ink); } .tb-zones .z-tb { color: var(--red-ink); }
.tb-notes { list-style: none; margin: .95rem 0 0; padding: .8rem 0 0; border-top: 1px solid var(--line); }
.tb-notes li { font-size: .86rem; color: var(--ink-2); padding: .15rem 0 .15rem 1rem; position: relative; margin: 0; }
.tb-notes li::before { content: ""; position: absolute; left: 0; top: .72em; width: 6px; height: 6px; border-radius: 50%;
                       background: var(--accent-c); opacity: .7; }

/* Stage trace: green = returned, amber = check, red = stopped, grey = not reached / not reported */
ol.tb-trace { list-style: none; margin: 0; padding: 0; }
.tb-trace li { display: grid; grid-template-columns: 22px 1fr auto; gap: .65rem; align-items: center; position: relative;
               padding: .36rem 0; margin: 0; }
.tb-trace li::before { display: none !important; }
.tb-trace li:not(:last-child)::after { content: ""; position: absolute; left: 10px; top: calc(.36rem + 22px); bottom: -.36rem;
               width: 2px; background: var(--line); }
.tb-trace li.is-ok:not(:last-child)::after { background: var(--green-line); }
.tb-trace .n { width: 22px; height: 22px; border-radius: 50%; display: grid; place-items: center; font-size: .72rem;
               font-weight: 700; border: 2px solid var(--line-strong); color: var(--ink-3); background: var(--surface);
               position: relative; z-index: 1; }
.tb-trace .t { font-size: .87rem; color: var(--ink); }
.tb-trace .s { font-size: .78rem; color: var(--ink-3); text-align: right; }
.tb-trace .is-ok .n { background: var(--green); border-color: var(--green); color: #fff; }
.tb-trace .is-ok .s { color: var(--green-ink); }
.tb-trace .is-warn .n { background: var(--amber-tint); border-color: var(--amber); color: var(--amber-ink); }
.tb-trace .is-warn .s { color: var(--amber-ink); }
.tb-trace .is-fail .n { background: var(--red-tint); border-color: var(--red); color: var(--red-ink); }
.tb-trace .is-fail .s, .tb-trace .is-fail .t { color: var(--red-ink); }
.tb-trace .is-skipped .t, .tb-trace .is-missing .t { color: var(--ink-3); }
.tb-trace .is-missing .n { border-style: dashed; }

/* Image panel */
.tb-figure-cap { display: flex; justify-content: space-between; gap: .6rem; font-size: .78rem; color: var(--ink-3); margin-top: .45rem; }
.tb-figure-cap code { font-family: var(--mono); background: none; padding: 0; color: var(--ink-2); font-size: .76rem; }
[data-testid="stImage"] img { border-radius: var(--r-md); background: #0d1117; box-shadow: var(--sh-2); }
.tb-placeholder { display: grid; place-items: center; aspect-ratio: 1 / 1; max-height: 520px; width: 100%;
                  border: 1.5px dashed var(--sky-line); border-radius: var(--r-md); background: var(--sky-2);
                  color: var(--sky-ink); font-size: .86rem; text-align: center; padding: 1rem; }

/* Empty state: sky info panel plus the category legend */
.tb-empty { display: grid; grid-template-columns: 1.1fr 1fr; gap: 1.4rem; align-items: stretch; }
.tb-empty-info { background: var(--sky); border: 1px solid var(--sky-line); border-radius: var(--r-md); padding: 1rem 1.1rem; }
.tb-empty .h { font: 600 1.25rem/1.25 var(--serif) !important; color: var(--navy); margin: 0 0 .4rem !important; padding: 0 !important; }
.tb-empty p { font-size: .9rem; color: var(--ink-2); margin: 0 0 .3rem; }
.tb-legend { display: grid; gap: .45rem; align-content: center; }
.tb-legend div { display: flex; align-items: center; justify-content: space-between; gap: .6rem; font-size: .82rem;
                 color: var(--ink-2); padding: .5rem .75rem; border: 1px solid var(--line); border-left: 4px solid var(--lg-c);
                 border-radius: var(--r-sm); background: var(--surface); }

/* Footer: disclaimer in an info panel */
.tb-foot { margin-top: 2rem; padding: .9rem 1.1rem; border: 1px solid var(--sky-line); border-left: 4px solid #3b82c4;
           background: var(--sky-2); border-radius: var(--r-md); font-size: .78rem; color: var(--ink-2); display: grid; gap: .3rem; }
.tb-foot strong { color: var(--navy); font-weight: 600; font-size: .82rem; }

/* ---------- Streamlit controls in the same system ---------- */
.stButton > button { font-weight: 600; box-shadow: var(--sh-1);
           transition: border-color .15s var(--ease), background .15s var(--ease), color .15s var(--ease); }
.main .stButton > button:hover { border-color: var(--teal); color: var(--teal-ink); background: var(--teal-tint); }
[data-testid="stSelectbox"] label p { font-weight: 600; color: var(--navy); }
[data-baseweb="select"] > div { background: var(--surface); border-color: var(--sky-line) !important; box-shadow: var(--sh-1);
           transition: border-color .15s var(--ease), box-shadow .15s var(--ease); }
[data-baseweb="select"] > div:hover { border-color: var(--teal) !important; }
[data-baseweb="select"] > div:focus-within { border-color: var(--teal) !important; box-shadow: 0 0 0 3px var(--teal-ring); }
[data-testid="stExpander"] details { border-radius: var(--r-md); background: var(--surface); box-shadow: var(--sh-1);
           border-color: var(--line); }
[data-testid="stExpander"] summary:hover { color: var(--teal-ink); }
[data-testid="stTabs"] button p { font-weight: 600; }
[data-testid="stTabs"] button[aria-selected="true"] p { color: var(--teal-ink); }
:where(button, a, summary, [tabindex], input, [role="button"]):focus-visible { outline: 2px solid var(--teal) !important;
           outline-offset: 2px !important; }
section[data-testid="stSidebar"] :where(button, a, summary, [tabindex], input):focus-visible { outline-color: #5fc4b8 !important; }

/* ---------- Responsive (the sidebar takes ~300px, so content narrows before the viewport does) ---------- */
@media (max-width: 1240px) {
  .tb-tiles { grid-template-columns: repeat(4, minmax(0, 1fr)); }
  .tb-tiles .is-total { grid-column: 1 / -1; display: flex; align-items: baseline; justify-content: space-between; }
  .tb-table .opt { display: none; }
}
@media (max-width: 980px) {
  .tb-prob { min-width: 6.5rem; }
  .tb-empty { grid-template-columns: 1fr; }
}
@media (max-width: 820px) {
  .block-container { padding: 2.4rem 1rem 2rem; }
  .tb-steps { grid-template-columns: 1fr; gap: .4rem; }
  .tb-step { display: grid; grid-template-columns: 28px 1fr; gap: .75rem; align-items: start; }
  .tb-step-body { margin-top: .15rem; }
  .tb-step:not(:last-child)::after { display: none; }
  .tb-hero .v { font-size: 2.3rem; }
}
@media (max-width: 520px) {
  .tb-tiles { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .tb-prob .bar { display: none; }
  .tb-prob { min-width: 0; }
  .tb-table td.file { max-width: 8rem; }
  .tb-table th, .tb-table td { padding: .55rem .6rem; }
  [data-testid="stFileUploaderDropzone"]::before { display: none; }
}
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { transition: none !important; animation: none !important; scroll-behavior: auto !important; }
}
</style>
""".replace("UPLOAD_ICON", UPLOAD_ICON)
