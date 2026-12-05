"""Design system for the P1 dashboard: tokens, components and states, injected once per page.

Colours: warm off-white surfaces, navy ink, one teal accent. Triage colours come from ``p1_app.view.STATUS``
(shape colour, text ink and tint) and always appear with an icon and a text label. Every text pair used
here meets WCAG AA (4.5:1). Fonts are local system stacks (see .streamlit/config.toml); nothing is fetched.
"""

CSS = """
<style>
:root {
  --bg: #f6f5f1; --surface: #ffffff; --surface-2: #fbfaf7; --surface-3: #f1efea;
  --ink: #15233b; --ink-2: #4a5568; --ink-3: #5d6573;
  --line: #e4e1da; --line-strong: #d3cfc6;
  --accent: #0f6e6a; --accent-ink: #0b5753; --accent-weak: #e7f1f0; --accent-ring: rgba(15, 110, 106, .28);
  --danger-ink: #8f1d1d; --danger-tint: #fdf1f0; --danger-line: #f0c9c6; --danger: #c62f2f;
  --r-sm: 6px; --r-md: 10px; --r-lg: 14px;
  --sh-1: 0 1px 2px rgba(21, 35, 59, .05), 0 1px 1px rgba(21, 35, 59, .03);
  --sh-2: 0 1px 2px rgba(21, 35, 59, .05), 0 8px 20px -10px rgba(21, 35, 59, .16);
  --sans: 'Segoe UI Variable Text', 'Segoe UI', system-ui, -apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif;
  --serif: 'Iowan Old Style', 'Sitka Heading', Charter, 'Bitstream Charter', Cambria, Georgia, serif;
  --mono: 'Cascadia Mono', 'SF Mono', Menlo, Consolas, 'Liberation Mono', monospace;
  --ease: cubic-bezier(.2, .7, .2, 1);
}

/* ---------- Page frame ---------- */
header[data-testid="stHeader"] { background: transparent; height: 2.5rem; }
.block-container { padding: 2.6rem 2.2rem 3rem; max-width: 1320px; }
section[data-testid="stSidebar"] { border-right: 1px solid var(--line); }
section[data-testid="stSidebar"] .stButton { margin-top: .7rem; }
section[data-testid="stSidebar"] .block-container, section[data-testid="stSidebar"] > div { padding-top: 1.2rem; }
.tb-sr { position: absolute; width: 1px; height: 1px; overflow: hidden; clip: rect(0 0 0 0); white-space: nowrap; }
.tb-num, .tb-tile .val, .tb-hero .v, .tb-kv dd, .tb-table td { font-variant-numeric: lining-nums tabular-nums !important; }

/* ---------- Header ---------- */
.tb-header { display: flex; justify-content: space-between; align-items: center; gap: 1rem; flex-wrap: wrap;
             padding-bottom: 1rem; margin-bottom: 1rem; border-bottom: 1px solid var(--line); }
.tb-brand { display: flex; align-items: center; gap: .8rem; min-width: 0; }
.tb-mark { width: 38px; height: 38px; border-radius: 9px; background: var(--ink); color: #fff; flex: none;
           display: grid; place-items: center; box-shadow: var(--sh-1); font: 600 .78rem/1 var(--sans);
           letter-spacing: .04em; }
.tb-mark i { display: block; width: 14px; height: 14px; border: 2px solid #fff; border-radius: 3px;
             position: relative; }
.tb-mark i::after { content: ""; position: absolute; inset: 3px; background: #7fd1c9; border-radius: 1px; }
.tb-product { font: 600 1.5rem/1.15 var(--serif) !important; color: var(--ink); letter-spacing: -.005em;
               margin: 0 !important; padding: 0 !important; }
.tb-header h1 a { display: none !important; }
.tb-tagline { color: var(--ink-3); font-size: .86rem; margin-top: .12rem; }
.tb-pills { display: flex; gap: .4rem; flex-wrap: wrap; }
.tb-pill { display: inline-flex; align-items: center; gap: .4rem; border: 1px solid var(--line); background: var(--surface);
           border-radius: 999px; padding: .26rem .7rem; font-size: .76rem; color: var(--ink-2); box-shadow: var(--sh-1);
           white-space: nowrap; }
.tb-pill b { color: var(--ink); font-weight: 600; }
.tb-pill .d { width: 7px; height: 7px; border-radius: 50%; background: var(--ink-3); }
.tb-pill.is-ok .d { background: var(--accent); }
.tb-pill.is-alert { border-color: var(--danger-line); background: var(--danger-tint); color: var(--danger-ink); }
.tb-pill.is-alert b { color: var(--danger-ink); }
.tb-pill.is-alert .d { background: var(--danger); }

/* ---------- Safety banner: always visible, never decorative ---------- */
.tb-alert { display: flex; gap: .85rem; align-items: flex-start; background: var(--danger-tint);
            border: 1px solid var(--danger-line); border-left: 5px solid var(--danger); border-radius: var(--r-md);
            padding: .8rem 1rem; color: var(--danger-ink); margin-bottom: 1.1rem; }
.tb-alert svg { flex: none; margin-top: .1rem; }
.tb-alert strong { display: block; font-size: .95rem; color: var(--danger-ink); }
.tb-alert span { font-size: .86rem; }

/* ---------- Process indicator ---------- */
.tb-steps { list-style: none; display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: .5rem;
            margin: 0 0 1.1rem; padding: 1rem 1.2rem .95rem; background: var(--surface); border: 1px solid var(--line);
            border-radius: var(--r-lg); box-shadow: var(--sh-1); }
.tb-steps > li { margin: 0; padding: 0; }
.tb-steps > li::before { display: none !important; }
.tb-step { position: relative; min-width: 0; }
.tb-step:not(:last-child)::after { content: ""; position: absolute; left: 38px; right: 10px; top: 13px; height: 2px;
            background: var(--line); border-radius: 2px; transition: background .2s var(--ease); }
.tb-step.is-done:not(:last-child)::after { background: var(--accent); }
.tb-node { display: grid; place-items: center; width: 28px; height: 28px; border-radius: 50%;
           font: 600 .78rem/1 var(--sans); background: var(--surface); border: 2px solid var(--line-strong);
           color: var(--ink-3); transition: background .18s var(--ease), border-color .18s var(--ease); }
.tb-step.is-done .tb-node { background: var(--accent); border-color: var(--accent); color: #fff; }
.tb-step.is-active .tb-node { border-color: var(--accent); color: var(--accent-ink); box-shadow: 0 0 0 4px var(--accent-weak); }
.tb-step.is-attention .tb-node { border-color: #b7791f; color: #7a4f00; background: #fdf5e1; }
.tb-step-body { margin-top: .55rem; min-width: 0; }
.tb-step-title { font-weight: 600; font-size: .9rem; color: var(--ink); }
.tb-step-note { font-size: .8rem; color: var(--ink-3); margin-top: .1rem; }
.tb-step.is-attention .tb-step-note { color: #7a4f00; }

/* ---------- Upload drop zone ---------- */
[data-testid="stFileUploader"] > label p { font-weight: 600; color: var(--ink); font-size: .92rem; }
[data-testid="stFileUploaderDropzone"] { background: var(--surface); border: 1.5px dashed var(--line-strong);
            border-radius: var(--r-lg); padding: 1.6rem 1.3rem; box-shadow: var(--sh-1);
            transition: border-color .15s var(--ease), background .15s var(--ease), box-shadow .15s var(--ease); }
[data-testid="stFileUploaderDropzone"]:hover { border-color: var(--accent); background: #fbfdfd; }
[data-testid="stFileUploaderDropzone"]:focus-within { border-color: var(--accent); box-shadow: 0 0 0 4px var(--accent-ring); }
[data-testid="stFileUploaderDropzoneInstructions"] span { color: var(--ink-2); }
[data-testid="stFileUploaderDropzone"] button { border-radius: 8px; font-weight: 600; }
[data-testid="stProgress"] p { color: var(--ink-2); font-size: .84rem; }

/* ---------- Section headings ---------- */
.tb-section { display: flex; align-items: baseline; justify-content: space-between; gap: .3rem 1rem; flex-wrap: wrap;
               margin: 1.6rem 0 .65rem; }
.tb-section .h { font: 600 1.2rem/1.2 var(--serif) !important; color: var(--ink); margin: 0 !important;
                 padding: 0 !important; }
.tb-section span { font-size: .8rem; color: var(--ink-3); }

/* ---------- Summary tiles ---------- */
.tb-tiles { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: .7rem; margin-top: .9rem; }
.tb-tile { background: var(--surface); border: 1px solid var(--line); border-radius: var(--r-md); padding: .75rem .95rem;
           box-shadow: var(--sh-1); }
.tb-tile .lab { display: flex; align-items: center; gap: .45rem; font-size: .78rem; color: var(--ink-2); }
.tb-tile .val { font: 600 1.75rem/1.15 var(--serif); color: var(--ink); margin-top: .2rem; font-variant-numeric: tabular-nums; }
.tb-tile.is-total { background: var(--ink); border-color: var(--ink); }
.tb-tile.is-total .lab, .tb-tile.is-total .val { color: #fff; }
.tb-glyph { font-size: .8rem; line-height: 1; }

/* ---------- Triage chip ---------- */
.tb-chip { display: inline-flex; align-items: center; gap: .4rem; border-radius: 999px; padding: .16rem .6rem .16rem .5rem;
           font-size: .8rem; font-weight: 600; white-space: nowrap; border: 1px solid transparent; }

/* ---------- Worklist ---------- */
.tb-table-wrap { background: var(--surface); border: 1px solid var(--line); border-radius: var(--r-lg);
                 box-shadow: var(--sh-2); overflow-x: auto; }
.tb-table-wrap:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
table.tb-table { width: 100%; border-collapse: separate; border-spacing: 0; font-size: .88rem; color: var(--ink); margin: 0; }
.tb-table th { text-align: left; font-weight: 600; font-size: .74rem; letter-spacing: .04em; text-transform: uppercase;
               color: var(--ink-3); background: var(--surface-2); padding: .62rem .9rem; border-bottom: 1px solid var(--line);
               white-space: nowrap; }
.tb-table td { padding: .62rem .9rem; border-bottom: 1px solid var(--line); vertical-align: middle; border-top: 0;
               border-left: 0; border-right: 0; }
.tb-table tbody tr:last-child td { border-bottom: 0; }
.tb-table tbody tr { transition: background .12s var(--ease); }
.tb-table tbody tr:hover { background: #faf9f5; }
.tb-table td.rank { width: 3.2rem; color: var(--ink-3); font-variant-numeric: tabular-nums; position: relative; }
.tb-table td.rank::before { content: ""; position: absolute; left: 0; top: 8px; bottom: 8px; width: 3px; border-radius: 0 3px 3px 0;
                            background: var(--stripe, transparent); }
.tb-table td.file { font-family: var(--mono); font-size: .8rem; color: var(--ink-2); max-width: 22rem; overflow: hidden;
                    text-overflow: ellipsis; white-space: nowrap; }
.tb-table td.num { font-variant-numeric: tabular-nums; text-align: right; color: var(--ink-2); white-space: nowrap; }
.tb-table th.num { text-align: right; }
.tb-prob { display: flex; align-items: center; gap: .6rem; min-width: 9.5rem; }
.tb-prob .bar { flex: 1; height: 6px; border-radius: 999px; background: var(--surface-3); overflow: hidden; }
.tb-prob .bar i { display: block; height: 100%; border-radius: 999px; background: var(--ink); opacity: .78; }
.tb-prob .v { width: 3.2rem; text-align: right; font-variant-numeric: tabular-nums; color: var(--ink); }
.tb-dash { color: var(--ink-3); }

/* ---------- Case workspace ---------- */
.tb-card { background: var(--surface); border: 1px solid var(--line); border-radius: var(--r-lg); box-shadow: var(--sh-2);
           padding: 1.05rem 1.2rem; }
.tb-card + .tb-card { margin-top: .8rem; }
.tb-card h4 { font: 600 .8rem/1.2 var(--sans); letter-spacing: .05em; text-transform: uppercase; color: var(--ink-3);
              margin: 0 0 .7rem; padding: 0; }
.tb-verdict { border-top: 4px solid var(--accent-c); }
.tb-verdict .head { display: flex; justify-content: space-between; align-items: center; gap: .8rem; flex-wrap: wrap; }
.tb-verdict .case-id { font-family: var(--mono); font-size: .76rem; color: var(--ink-3); }
.tb-verdict .headline { font-size: .9rem; color: var(--ink-2); margin-top: .55rem; }
.tb-hero { display: flex; align-items: baseline; gap: .2rem .6rem; flex-wrap: wrap; margin-top: .9rem; }
.tb-hero .v { font: 600 2.7rem/1 var(--serif); color: var(--ink); font-variant-numeric: tabular-nums; letter-spacing: -.01em; }
.tb-hero .l { font-size: .8rem; color: var(--ink-3); max-width: 12rem; }
.tb-meter { position: relative; display: flex; gap: 2px; height: 10px; margin: 1.15rem 0 .35rem; }
.tb-meter > span { height: 100%; }
.tb-meter > span:first-child { border-radius: 999px 0 0 999px; }
.tb-meter > span:nth-child(3) { border-radius: 0 999px 999px 0; }
.tb-marker { position: absolute; top: -6px; width: 4px; height: 22px; border-radius: 2px; background: var(--ink);
             box-shadow: 0 0 0 2px var(--surface); transform: translateX(-2px); }
.tb-scale { position: relative; height: 1.05rem; font-size: .72rem; color: var(--ink-3); font-variant-numeric: tabular-nums; }
.tb-scale span { position: absolute; transform: translateX(-50%); white-space: nowrap; }
.tb-zones { display: flex; justify-content: space-between; gap: .5rem; font-size: .74rem; color: var(--ink-3); margin-top: .15rem; }
.tb-notes { list-style: none; margin: .95rem 0 0; padding: .8rem 0 0; border-top: 1px solid var(--line); }
.tb-notes li { font-size: .86rem; color: var(--ink-2); padding: .15rem 0 .15rem 1rem; position: relative; margin: 0; }
.tb-notes li::before { content: ""; position: absolute; left: 0; top: .72em; width: 5px; height: 5px; border-radius: 50%;
                       background: var(--line-strong); }

/* Stage trace */
ol.tb-trace { list-style: none; margin: 0; padding: 0; }
.tb-trace li { display: grid; grid-template-columns: 22px 1fr auto; gap: .65rem; align-items: center; position: relative;
               padding: .36rem 0; margin: 0; }
.tb-trace li:not(:last-child)::after { content: ""; position: absolute; left: 10px; top: calc(.36rem + 22px); bottom: -.36rem;
               width: 2px; background: var(--line); }
.tb-trace .n { width: 22px; height: 22px; border-radius: 50%; display: grid; place-items: center; font-size: .72rem;
               font-weight: 700; border: 2px solid var(--line-strong); color: var(--ink-3); background: var(--surface);
               position: relative; z-index: 1; }
.tb-trace .t { font-size: .87rem; color: var(--ink); }
.tb-trace .s { font-size: .78rem; color: var(--ink-3); text-align: right; }
.tb-trace .is-ok .n { background: var(--accent); border-color: var(--accent); color: #fff; }
.tb-trace .is-warn .n { background: #fdf5e1; border-color: #b7791f; color: #7a4f00; }
.tb-trace .is-fail .n { background: var(--danger-tint); border-color: var(--danger); color: var(--danger-ink); }
.tb-trace .is-skipped .t, .tb-trace .is-missing .t { color: var(--ink-3); }
.tb-trace .is-missing .n { border-style: dashed; }

/* Image panel */
.tb-figure-cap { display: flex; justify-content: space-between; gap: .6rem; font-size: .78rem; color: var(--ink-3);
                 margin-top: .45rem; }
.tb-figure-cap code { font-family: var(--mono); background: none; padding: 0; color: var(--ink-2); font-size: .76rem; }
[data-testid="stImage"] img { border-radius: var(--r-md); background: #0d1117; }
.tb-placeholder { display: grid; place-items: center; gap: .3rem; aspect-ratio: 1 / 1; max-height: 520px; width: 100%;
                  border: 1.5px dashed var(--line-strong); border-radius: var(--r-md); background: var(--surface-2);
                  color: var(--ink-3); font-size: .86rem; text-align: center; padding: 1rem; }

/* Empty state */
.tb-empty { display: grid; grid-template-columns: 1.1fr 1fr; gap: 1.4rem; align-items: center; }
.tb-empty .h { font: 600 1.25rem/1.25 var(--serif) !important; color: var(--ink); margin: 0 0 .35rem !important;
               padding: 0 !important; }
.tb-empty p { font-size: .9rem; color: var(--ink-2); margin: 0 0 .25rem; }
.tb-legend { display: grid; gap: .45rem; }
.tb-legend div { display: flex; align-items: center; justify-content: space-between; gap: .6rem; font-size: .82rem; color: var(--ink-2);
                 padding: .45rem .7rem; border: 1px solid var(--line); border-radius: var(--r-sm); background: var(--surface-2); }

/* Sidebar */
.tb-side-brand { display: flex; align-items: center; gap: .6rem; margin-bottom: 1.1rem; }
.tb-side-brand .tb-mark { width: 30px; height: 30px; border-radius: 7px; }
.tb-side-brand .tb-mark i { width: 11px; height: 11px; }
.tb-side-brand b { font: 600 1rem/1.1 var(--serif); color: var(--ink); }
.tb-side-brand span { display: block; font-size: .74rem; color: var(--ink-3); }
.tb-side h5 { font: 600 .72rem/1 var(--sans); letter-spacing: .07em; text-transform: uppercase; color: var(--ink-3);
              margin: 1.2rem 0 .55rem; padding: 0; }
.tb-kv { display: grid; grid-template-columns: 1fr auto; gap: .3rem .8rem; color: var(--ink-2); margin: 0; }
.tb-kv dt, .tb-kv dd { font-size: .84rem !important; line-height: 1.45; }
.tb-kv dt { margin: 0; } .tb-kv dd { margin: 0; color: var(--ink); font-weight: 600; font-variant-numeric: tabular-nums; text-align: right; }
.tb-side p { font-size: .8rem !important; color: var(--ink-3); margin: .5rem 0 0; line-height: 1.45; }

/* Footer */
.tb-foot { margin-top: 2rem; padding-top: .9rem; border-top: 1px solid var(--line); font-size: .78rem; color: var(--ink-3);
           display: grid; gap: .3rem; }
.tb-foot strong { color: var(--ink); font-weight: 600; }

/* Streamlit controls in the same system */
.stButton > button, .stDownloadButton > button { font-weight: 600; border-color: var(--line-strong); box-shadow: var(--sh-1);
           transition: border-color .15s var(--ease), background .15s var(--ease), color .15s var(--ease); }
.stButton > button:hover { border-color: var(--accent); color: var(--accent-ink); background: var(--accent-weak); }
[data-baseweb="select"] > div { box-shadow: var(--sh-1); transition: border-color .15s var(--ease); }
[data-baseweb="select"] > div:hover { border-color: var(--accent); }
[data-testid="stExpander"] details { border-radius: var(--r-md); background: var(--surface); box-shadow: var(--sh-1); }
[data-testid="stTabs"] button p { font-weight: 600; }
:where(button, a, summary, [tabindex], input, [role="button"]):focus-visible { outline: 2px solid var(--accent) !important;
           outline-offset: 2px !important; }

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
  .tb-steps { grid-template-columns: 1fr; gap: .85rem; }
  .tb-step { display: grid; grid-template-columns: 28px 1fr; gap: .75rem; align-items: start; }
  .tb-step-body { margin-top: .2rem; }
  .tb-step:not(:last-child)::after { left: 13px; right: auto; top: 32px; bottom: -.85rem; width: 2px; height: auto; }
  .tb-hero .v { font-size: 2.3rem; }
}
@media (max-width: 520px) {
  .tb-tiles { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .tb-prob .bar { display: none; }
  .tb-prob { min-width: 0; }
  .tb-table td.file { max-width: 8rem; }
  .tb-table th, .tb-table td { padding: .55rem .6rem; }
}
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { transition: none !important; animation: none !important; scroll-behavior: auto !important; }
}
</style>
"""
