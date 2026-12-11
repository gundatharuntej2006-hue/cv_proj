"""Design system for the P1 dashboard: tokens, components and states, injected once per page.

Layout: a white navigation sidebar, an off-white canvas and white cards with soft shadows.
Colour roles (each colour has one job):
- deep navy: brand mark, headings, primary text, the active navigation item;
- teal (restrained): primary actions, pipeline progress, the selected case, focus rings;
- off-white / pale teal surfaces: secondary panels, table headers, the upload area;
- category colours from ``p1_app.view.STATUS``: muted red (TB, and the clinical-use warning), amber (Refer and
  attention), soft green (Not TB), grey (no verdict). They always appear with an icon and a text label.
Every text pair meets WCAG AA (4.5:1). Fonts are local system stacks (see .streamlit/config.toml).
Motion: short entrance (fade and slide), pipeline step transitions, a staggered reveal of results and a loading
state while R4 runs. Nothing loops except the spinner and skeleton shown during analysis, and
``prefers-reduced-motion`` switches all of it off.
"""

CSS = """
<style>
:root {
  --bg: #f5f6f8; --surface: #ffffff; --surface-2: #f9fafb; --surface-3: #eef1f4;
  --ink: #13233a; --ink-2: #45536a; --ink-3: #566476; --heading: #13294b;
  --navy: #13294b; --navy-2: #1c3866;
  --line: #e2e6ec; --line-strong: #cdd4dd;
  --teal: #0f766e; --teal-ink: #0b5a54; --teal-tint: #e3f4f1; --teal-soft: #f0f8f7; --teal-line: #a9d9d1;
  --teal-ring: rgba(15, 118, 110, .28);
  --sky: #e9f2fb; --sky-2: #f3f8fd; --sky-line: #c4dbf2; --sky-ink: #1d4f80;
  --red: #c0453f; --red-ink: #8a2222; --red-tint: #fbeceb; --red-line: #efc5c2;
  --amber: #d69e2e; --amber-ink: #7a4b00; --amber-tint: #fdf3dc; --amber-line: #f1d9a6;
  --green: #2f855a; --green-ink: #1e6b41; --green-tint: #e6f4ec; --green-line: #bfe0cb;
  --r-sm: 8px; --r-md: 12px; --r-lg: 16px;
  --sh-1: 0 1px 2px rgba(19, 41, 75, .05);
  --sh-2: 0 1px 2px rgba(19, 41, 75, .05), 0 10px 28px -14px rgba(19, 41, 75, .18);
  --sh-3: 0 2px 4px rgba(19, 41, 75, .06), 0 16px 32px -16px rgba(19, 41, 75, .28);
  --sans: 'Segoe UI Variable Text', 'Segoe UI', system-ui, -apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif;
  --display: 'Segoe UI Variable Display', 'Segoe UI', system-ui, -apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif;
  --mono: 'Cascadia Mono', 'SF Mono', Menlo, Consolas, 'Liberation Mono', monospace;
  --ease: cubic-bezier(.2, .7, .2, 1);
}

/* ---------- Page frame ---------- */
[data-testid="stAppViewContainer"] { background: var(--bg); }
header[data-testid="stHeader"] { background: transparent; height: 2.5rem; }
.block-container { padding: 2.4rem 2.2rem 3rem; max-width: 1440px; }
.tb-sr { position: absolute; width: 1px; height: 1px; overflow: hidden; clip: rect(0 0 0 0); white-space: nowrap; }
.tb-tile .val, .tb-hero .v, .tb-kv dd, .tb-table td, .tb-mtile .v { font-variant-numeric: lining-nums tabular-nums !important; }
.tb-ic { flex: none; display: block; }
.tb-anchor { position: relative; top: -1rem; }
[id="analysis"], [id="worklist"], [id="safety"] { scroll-margin-top: 1rem; }
.tb-muted { font-size: .84rem; color: var(--ink-3); margin: .2rem 0 .6rem; }

/* ---------- Sidebar: white navigation ---------- */
section[data-testid="stSidebar"] { background: var(--surface); border-right: 1px solid var(--line); }
section[data-testid="stSidebar"] > div { padding-top: .6rem; }
.tb-side-brand { display: flex; align-items: center; gap: .75rem; padding: .2rem .3rem 0; }
.tb-mark { flex: none; display: grid; place-items: center; width: 42px; height: 42px; border-radius: 12px; background: var(--navy);
           color: #fff; font: 800 .95rem/1 var(--display); letter-spacing: .02em; box-shadow: inset 0 -3px 0 var(--teal); }
.tb-anatomy { margin: 1.1rem 0 1.2rem; padding: .9rem .9rem .6rem; border-radius: var(--r-lg); background: var(--teal-soft);
              border: 1px solid #d5ebe7; display: flex; flex-direction: column; align-items: center; }
.tb-anatomy img { display: block; width: 78%; max-width: 200px; height: auto; mix-blend-mode: multiply; filter: saturate(.85); }
.tb-anatomy.is-missing { border: 1.5px dashed var(--teal-line); padding: 1.1rem .9rem; text-align: center; gap: .3rem; color: var(--teal); }
.tb-anatomy.is-missing b { color: var(--heading); font-size: .86rem; }
.tb-anatomy.is-missing span { font-size: .74rem; color: var(--ink-2); line-height: 1.45; }
.tb-anatomy.is-missing code { font-family: var(--mono); font-size: .7rem; background: #fff; border: 1px solid var(--line);
                              border-radius: 5px; padding: .15rem .4rem; color: var(--ink); display: block; margin: .3rem 0;
                              overflow-wrap: anywhere; }
.tb-side-brand > div b { display: block; font: 700 1.45rem/1.1 var(--display); color: var(--heading); letter-spacing: -.01em; }
.tb-side-brand > div span { display: block; font-size: .8rem; color: var(--ink-2); margin-top: .15rem; }
.tb-nav { display: grid; gap: .25rem; }
.tb-nav-i { display: flex; align-items: center; gap: .8rem; padding: .7rem .85rem; border-radius: 10px; font-weight: 600;
            font-size: .95rem; color: var(--ink) !important; text-decoration: none !important; position: relative;
            transition: background .2s var(--ease), color .2s var(--ease), transform .2s var(--ease), box-shadow .2s var(--ease); }
a.tb-nav-i:hover:not(.is-active) { transform: translateX(3px); }
a.tb-nav-i:active { transform: scale(.98); }
.tb-nav-i .tb-ic { color: var(--ink-2); }
a.tb-nav-i:hover { background: var(--teal-soft); color: var(--teal-ink) !important; }
a.tb-nav-i:hover .tb-ic { color: var(--teal); }
.tb-nav-i.is-active { background: var(--navy); color: #fff !important; box-shadow: 0 8px 18px -10px rgba(19, 41, 75, .7); }
.tb-nav-i.is-active::before { content: ""; position: absolute; left: 0; top: 10px; bottom: 10px; width: 3px; border-radius: 0 3px 3px 0;
                              background: #5fc4b8; }
.tb-nav-i.is-active .tb-ic, a.tb-nav-i.is-active:hover .tb-ic { color: #fff; }
a.tb-nav-i.is-active:hover { background: var(--navy-2); color: #fff !important; }
.tb-nav-i.is-off { color: var(--ink-3) !important; opacity: .6; cursor: default; }
.tb-side h5 { font: 700 .7rem/1 var(--sans) !important; letter-spacing: .08em; text-transform: uppercase;
              color: var(--ink-3) !important; margin: 1.4rem 0 .55rem !important; padding: 0 !important; }
.tb-panel { background: var(--surface-2); border: 1px solid var(--line); border-radius: var(--r-md); padding: .7rem .85rem; }
.tb-kv { display: grid; grid-template-columns: 1fr auto; gap: .3rem .8rem; margin: 0; }
.tb-kv dt, .tb-kv dd { font-size: .85rem !important; line-height: 1.45; margin: 0; }
.tb-kv dt { color: var(--ink-2); }
.tb-kv dd { color: var(--ink); font-weight: 700; text-align: right; }
.tb-kv .is-tb { color: var(--red-ink); } .tb-kv .is-ok { color: var(--green-ink); } .tb-kv .is-none { color: var(--ink-3); }
.tb-side p { font-size: .8rem !important; color: var(--ink-3) !important; margin: 0 !important; line-height: 1.5; }
.tb-lock { display: inline-flex; align-items: center; gap: .35rem; font-size: .74rem; font-weight: 600; color: var(--teal-ink);
           margin-top: .6rem; background: var(--teal-tint); border: 1px solid var(--teal-line); border-radius: 999px;
           padding: .14rem .6rem; }
section[data-testid="stSidebar"] .stButton { margin-top: .75rem; }
section[data-testid="stSidebar"] .stButton > button { background: var(--surface); color: var(--ink); border: 1px solid var(--line-strong); }
section[data-testid="stSidebar"] .stButton > button:hover:not(:disabled) { border-color: var(--teal); color: var(--teal-ink); background: var(--teal-soft); }
.tb-proto { margin-top: 1.4rem; display: flex; gap: .7rem; align-items: flex-start; border: 1px solid var(--line); border-radius: var(--r-md);
            padding: .85rem .95rem; background: var(--surface); box-shadow: var(--sh-1); color: var(--teal); }
.tb-proto b { display: block; color: var(--heading); font-size: .95rem; }
.tb-proto span { display: block; font-size: .82rem; color: var(--ink-2); margin-top: .15rem; line-height: 1.45; }

/* ---------- Header ---------- */
.tb-header { display: flex; justify-content: space-between; align-items: flex-start; gap: 1rem 1.5rem; flex-wrap: wrap;
             margin-bottom: 1rem; }
.tb-product { font: 700 2rem/1.15 var(--display) !important; color: var(--heading) !important; letter-spacing: -.015em;
              margin: 0 !important; padding: 0 !important; }
.tb-header h1 a { display: none !important; }
.tb-tagline { color: var(--ink-2); font-size: .98rem; margin-top: .35rem; max-width: 46rem; }
.tb-pills { display: flex; gap: .4rem; flex-wrap: wrap; padding-top: .3rem; }
.tb-pill { display: inline-flex; align-items: center; gap: .4rem; border: 1px solid var(--line); background: var(--surface);
           border-radius: 999px; padding: .28rem .75rem; font-size: .78rem; color: var(--ink-2); white-space: nowrap; box-shadow: var(--sh-1); }
.tb-pill b { font-weight: 700; }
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
.tb-alert .tb-ic { color: var(--red); margin-top: .05rem; }
.tb-alert strong { display: block; font-size: .98rem; color: var(--red-ink); }
.tb-alert span { font-size: .86rem; }

/* ---------- Pipeline steps: done = teal check, active = teal ring, attention = amber, upcoming = grey ---------- */
.tb-steps-card { background: var(--surface); border: 1px solid var(--line); border-radius: var(--r-lg); box-shadow: var(--sh-2);
                 padding: 1.05rem 1.6rem .95rem; margin-bottom: 1.1rem; }
.tb-steps { list-style: none; display: flex; align-items: center; gap: 0; margin: 0; padding: 0; }
.tb-steps > li { margin: 0; padding: 0; }
.tb-steps > li::before { display: none !important; }
.tb-step { display: flex; align-items: center; gap: .7rem; min-width: 0; flex: 1 1 0; }
.tb-step:not(:last-child)::after { content: ""; flex: 1 1 1.5rem; min-width: 1.2rem; height: 2px; margin: 0 .9rem;
                                   background: var(--line-strong); border-radius: 2px; }
.tb-step.is-done:not(:last-child)::after { background: var(--teal); }
.tb-step:last-child { flex: 0 1 auto; }
.tb-node { flex: none; display: grid; place-items: center; width: 34px; height: 34px; border-radius: 50%;
           font: 700 .9rem/1 var(--sans); background: var(--surface); border: 2px solid var(--line-strong); color: var(--ink-3);
           transition: background .18s var(--ease), border-color .18s var(--ease); }
.tb-step.is-done .tb-node { background: var(--teal); border-color: var(--teal); color: #fff; }
.tb-step.is-active .tb-node { border-color: var(--teal); color: var(--teal-ink); box-shadow: 0 0 0 4px var(--teal-ring); }
.tb-step.is-attention .tb-node { border-color: var(--amber); color: var(--amber-ink); background: var(--amber-tint); }
.tb-step-body { min-width: 0; }
.tb-step-title { font-weight: 700; font-size: .93rem; color: var(--heading); white-space: nowrap; }
.tb-step-note { font-size: .78rem; color: var(--ink-3); margin-top: .1rem; max-width: 15rem; overflow: hidden;
                text-overflow: ellipsis; white-space: nowrap; }
.tb-step.is-active .tb-step-title, .tb-step.is-active .tb-step-note { color: var(--teal-ink); }
.tb-step.is-done .tb-step-note { color: var(--teal-ink); }
.tb-step.is-attention .tb-step-note { color: var(--amber-ink); }
.tb-steps-cap { margin-top: .75rem; padding-top: .6rem; border-top: 1px solid var(--line); font-size: .78rem; color: var(--ink-3); }
.tb-steps-cap code { font-family: var(--mono); background: none; padding: 0; color: var(--ink-2); font-size: .76rem; }

/* ---------- Widget cards (Streamlit containers with a key) ---------- */
.st-key-tb-upload, .st-key-tb-results { background: var(--surface); border: 1px solid var(--line); border-radius: var(--r-lg);
                                        box-shadow: var(--sh-2); padding: 1.15rem 1.4rem 1.25rem; }
.st-key-tb-results { margin-top: 1.4rem; padding: 1.35rem 1.5rem 1.5rem; }
.tb-card-h { display: flex; align-items: center; gap: .85rem; margin-bottom: .2rem; }
.tb-card-ic { flex: none; display: grid; place-items: center; width: 44px; height: 44px; border-radius: 12px;
              background: var(--teal-tint); color: var(--teal); border: 1px solid var(--teal-line); }
.tb-card-h .h { font: 700 1.15rem/1.25 var(--display) !important; color: var(--heading); }
.tb-card-h span { display: block; font-size: .85rem; color: var(--ink-2); margin-top: .1rem; }

/* Upload area */
[data-testid="stFileUploaderDropzone"] { background: var(--teal-soft); border: 1.5px dashed var(--teal-line);
            border-radius: var(--r-md); padding: 1.2rem 1.3rem;
            transition: border-color .15s var(--ease), background .15s var(--ease), box-shadow .15s var(--ease); }
[data-testid="stFileUploaderDropzone"]:hover { border-color: var(--teal); background: #e8f5f3; }
[data-testid="stFileUploaderDropzone"]:focus-within { border-color: var(--teal); box-shadow: 0 0 0 4px var(--teal-ring); }
[data-testid="stFileUploaderDropzoneInstructions"] span, [data-testid="stFileUploaderDropzoneInstructions"] small { color: var(--teal-ink); }
[data-testid="stFileUploaderDropzone"] button { background: var(--teal); color: #fff; border: 1px solid var(--teal);
            font-weight: 600; border-radius: 10px; padding: .5rem 1.1rem; box-shadow: 0 1px 2px rgba(15, 118, 110, .25); }
[data-testid="stFileUploaderDropzone"] button:hover { background: var(--teal-ink); border-color: var(--teal-ink); color: #fff; }
[data-testid="stFileUploaderDropzone"] button svg { color: #fff; fill: #fff; }
[data-testid="stFileUploaderFile"] { background: var(--surface); border: 1px solid var(--line); border-radius: var(--r-sm); }
[data-testid="stProgress"] p { color: var(--teal-ink); font-size: .84rem; font-weight: 600; }

/* ---------- Section headings ---------- */
.tb-section { display: flex; align-items: baseline; justify-content: space-between; gap: .3rem 1rem; flex-wrap: wrap;
              margin: 1.8rem 0 .75rem; }
.tb-section .h { font: 700 1.3rem/1.2 var(--display) !important; color: var(--heading); margin: 0 !important; padding: 0 !important; }
.tb-section span { font-size: .82rem; color: var(--ink-3); }

/* ---------- Count tiles ---------- */
.tb-tiles { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: .7rem; margin-bottom: .9rem; }
.tb-tile { background: var(--surface); border: 1px solid var(--line); border-radius: var(--r-md); padding: .75rem .95rem;
           box-shadow: var(--sh-1); position: relative; overflow: hidden; }
.tb-tile::before { content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 4px; background: var(--tile-c, var(--line)); }
.tb-tile .lab { display: flex; align-items: center; gap: .5rem; font-size: .8rem; color: var(--ink-2); font-weight: 600; }
.tb-tile .ic { width: 22px; height: 22px; border-radius: 6px; display: grid; place-items: center; font-size: .72rem;
               background: var(--tile-t, var(--surface-3)); color: var(--tile-c, var(--ink-3)); }
.tb-tile .val { font: 700 1.75rem/1.15 var(--display); color: var(--heading); margin-top: .25rem; }
.tb-tile.is-total { background: var(--teal-tint); border-color: var(--teal-line); }
.tb-tile.is-total::before { background: var(--teal); }
.tb-tile.is-total .lab, .tb-tile.is-total .val { color: var(--teal-ink); }
.tb-glyph { font-size: .8rem; line-height: 1; }

/* ---------- Triage chip ---------- */
.tb-chip { display: inline-flex; align-items: center; gap: .4rem; border-radius: 999px; padding: .16rem .62rem .16rem .5rem;
           font-size: .8rem; font-weight: 600; white-space: nowrap; border: 1px solid var(--chip-l, transparent); }

/* ---------- Worklist ---------- */
.tb-table-wrap { background: var(--surface); border: 1px solid var(--line); border-radius: var(--r-lg);
                 box-shadow: var(--sh-2); overflow-x: auto; margin-bottom: .9rem; }
.tb-table-wrap:focus-visible { outline: 2px solid var(--teal); outline-offset: 2px; }
table.tb-table { width: 100%; border-collapse: separate; border-spacing: 0; font-size: .88rem; color: var(--ink); margin: 0; }
.tb-table th { text-align: left; font-weight: 700; font-size: .72rem; letter-spacing: .05em; text-transform: uppercase;
               color: var(--ink-3); background: var(--surface-2); padding: .65rem .9rem; border-bottom: 1px solid var(--line);
               white-space: nowrap; }
.tb-table td { padding: .62rem .9rem; border-bottom: 1px solid var(--line); vertical-align: middle; border-top: 0;
               border-left: 0; border-right: 0; }
.tb-table tbody tr:last-child td { border-bottom: 0; }
.tb-table tbody tr { transition: background .12s var(--ease); }
.tb-table tbody tr:hover { background: var(--surface-2); }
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
.tb-prob .bar i { display: block; height: 100%; border-radius: 999px; background: var(--bar-c, var(--teal)); }
.tb-prob .v { width: 3.2rem; text-align: right; color: var(--ink); font-weight: 600; }
.tb-dash { color: var(--ink-3); }
.tb-selected-tag { display: inline-block; margin-left: .45rem; font: 700 .66rem/1 var(--sans); letter-spacing: .05em;
                   text-transform: uppercase; color: var(--teal-ink); background: #fff; border: 1px solid var(--teal-line);
                   border-radius: 999px; padding: .18rem .4rem; vertical-align: middle; }

/* ---------- Analysis results ---------- */
.tb-res-head .h { font: 700 1.6rem/1.2 var(--display) !important; color: var(--heading); letter-spacing: -.01em; }
.tb-meta { display: flex; flex-wrap: wrap; gap: .2rem 0; margin-top: .3rem; font-size: .9rem; color: var(--ink-2); }
.tb-meta span + span::before { content: ""; display: inline-block; width: 1px; height: .95em; background: var(--line-strong);
                               margin: 0 .85rem; vertical-align: -2px; }
.tb-meta b { color: var(--ink); font-weight: 600; }
.st-key-tb-results [data-testid="stDownloadButton"] button { border: 1px solid var(--line-strong); background: var(--surface);
           color: var(--ink); font-weight: 600; box-shadow: var(--sh-1); }
.st-key-tb-results [data-testid="stDownloadButton"] button:hover { border-color: var(--teal); color: var(--teal-ink); background: var(--teal-soft); }
/* Tabs as pills (Streamlit 1.67 renders tabs as div[data-testid=stTab] in a react-aria tablist) */
.st-key-tb-results [role="tablist"] { gap: .4rem; margin-bottom: .5rem; border: 0 !important; box-shadow: none !important;
           flex-wrap: wrap; }
.st-key-tb-results [role="tablist"]::after, .st-key-tb-results [role="tablist"]::before { display: none !important; }
.st-key-tb-results .react-aria-SelectionIndicator { display: none !important; }
.st-key-tb-results [data-testid="stTab"] { padding: .5rem 1.05rem !important; border-radius: 10px; border: 1px solid var(--line);
           background: var(--surface); height: auto; margin: 0 !important; cursor: pointer;
           transition: background .15s var(--ease), border-color .15s var(--ease); }
.st-key-tb-results [data-testid="stTab"] p { font-weight: 600; color: var(--ink-2); margin: 0; }
.st-key-tb-results [data-testid="stTab"]:hover { background: var(--teal-soft); border-color: var(--teal-line); }
.st-key-tb-results [data-testid="stTab"][aria-selected="true"] { background: var(--teal); border-color: var(--teal);
           box-shadow: 0 6px 16px -10px rgba(15, 118, 110, .7); }
.st-key-tb-results [data-testid="stTab"][aria-selected="true"] p { color: #fff; }
.tb-panel-h { font: 700 .92rem/1.3 var(--display); color: var(--heading); margin: .45rem 0 .5rem; }
[data-testid="stImage"] img { border-radius: var(--r-md); background: #0b1118; }
.tb-ph { display: flex; flex-direction: column; align-items: center; justify-content: center; gap: .35rem; aspect-ratio: 1 / 1;
         width: 100%; border-radius: var(--r-md); background: #18232f; color: #c4d0dc; text-align: center; padding: 1rem;
         border: 1px solid #243242; }
.tb-ph .tb-ic { color: #7f93a8; margin-bottom: .2rem; }
.tb-ph b { font-size: .86rem; color: #e6edf4; }
.tb-ph span { font-size: .76rem; color: #aebccb; }
.tb-figure-cap { display: flex; justify-content: space-between; gap: .6rem; font-size: .78rem; color: var(--ink-3); margin-top: .4rem; }
.tb-figure-cap code { font-family: var(--mono); background: none; padding: 0; color: var(--ink-2); font-size: .76rem; }
.tb-soft { display: flex; gap: .75rem; align-items: flex-start; background: var(--surface-2); border: 1px solid var(--line);
           border-radius: var(--r-md); padding: .9rem 1rem; color: var(--ink-3); }
.tb-soft b { display: block; color: var(--heading); font-size: .92rem; }
.tb-soft span { font-size: .84rem; color: var(--ink-2); }

/* Case figure tiles */
.tb-mtiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: .7rem; margin-top: 1rem; }
.tb-mtile { display: flex; align-items: center; gap: .8rem; padding: .85rem 1rem; border: 1px solid var(--line);
            border-radius: var(--r-md); background: var(--surface); box-shadow: var(--sh-1); }
.tb-mtile .tb-ic { color: var(--teal); }
.tb-mtile:first-child { background: var(--teal-soft); border-color: var(--teal-line); }
.tb-mtile .v { font: 700 1.3rem/1.15 var(--display); color: var(--heading); }
.tb-mtile .l { font-size: .78rem; color: var(--ink-2); margin-top: .1rem; }

/* Cards on the right */
.tb-card { background: var(--surface); border: 1px solid var(--line); border-radius: var(--r-lg); box-shadow: var(--sh-1);
           padding: 1rem 1.15rem; }
.tb-card + .tb-card, .tb-action + .tb-card, .tb-card + .tb-action { margin-top: .8rem; }
.tb-card h4 { font: 700 1rem/1.2 var(--display) !important; color: var(--heading) !important; margin: 0 0 .7rem !important;
              padding: 0 !important; }
.tb-verdict { background: var(--accent-t); border-color: var(--accent-l); }
.tb-v-top { display: flex; align-items: center; gap: .85rem; }
.tb-v-icon { flex: none; display: grid; place-items: center; width: 52px; height: 52px; border-radius: 50%; background: #fff;
             color: var(--accent-c); border: 1px solid var(--accent-l); }
.tb-v-lab { font-size: .88rem; font-weight: 700; color: var(--heading); }
.tb-v-row { display: flex; align-items: center; gap: .3rem .7rem; flex-wrap: wrap; margin-top: .1rem; }
.tb-v-cat { display: inline-flex; align-items: center; gap: .45rem; font: 800 2rem/1.1 var(--display); color: var(--accent-i);
            letter-spacing: -.01em; }
.tb-v-cat .tb-glyph { font-size: 1rem; color: var(--accent-c); }
.tb-badge { display: inline-block; font-size: .8rem; font-weight: 700; color: var(--accent-i); background: rgba(255, 255, 255, .75);
            border: 1px solid var(--accent-l); border-radius: 8px; padding: .18rem .55rem; }
.tb-score { margin-top: .9rem; padding: .8rem .9rem .7rem; background: var(--surface); border: 1px solid var(--accent-l);
            border-radius: var(--r-md); }
.tb-score-l { font-size: .86rem; font-weight: 700; color: var(--heading); }
.tb-score-l span { font-weight: 400; color: var(--ink-3); font-size: .78rem; margin-left: .3rem; }
.tb-hero { display: flex; align-items: baseline; gap: .6rem; margin-top: .2rem; }
.tb-hero .v { font: 700 2.3rem/1 var(--display); color: var(--heading); letter-spacing: -.01em; }
.tb-meter { position: relative; display: flex; gap: 2px; height: 10px; margin: .9rem 0 .35rem; }
.tb-meter > span { height: 100%; }
.tb-meter > span:first-child { border-radius: 999px 0 0 999px; }
.tb-meter > span:nth-child(3) { border-radius: 0 999px 999px 0; }
.tb-marker { position: absolute; top: -6px; width: 4px; height: 22px; border-radius: 2px; background: var(--heading);
             box-shadow: 0 0 0 2px var(--surface); transform: translateX(-2px); }
.tb-scale { position: relative; height: 1.05rem; font-size: .72rem; color: var(--ink-3); font-variant-numeric: tabular-nums; }
.tb-scale span { position: absolute; transform: translateX(-50%); white-space: nowrap; }
.tb-zones { display: flex; justify-content: space-between; gap: .5rem; font-size: .74rem; margin-top: .15rem; font-weight: 700; }
.tb-zones .z-nottb { color: var(--green-ink); } .tb-zones .z-refer { color: var(--amber-ink); } .tb-zones .z-tb { color: var(--red-ink); }
.tb-v-foot { display: flex; align-items: center; justify-content: space-between; gap: .6rem; margin-top: .75rem; font-size: .78rem;
             color: var(--ink-2); }
.tb-v-foot code { font-family: var(--mono); font-size: .76rem; color: var(--ink-2); background: var(--surface);
                  border: 1px solid var(--line); border-radius: 6px; padding: .1rem .4rem; }
.tb-action { display: flex; gap: .85rem; align-items: center; background: var(--teal-soft); border: 1px solid var(--teal-line);
             border-radius: var(--r-lg); padding: .9rem 1rem; margin-top: .8rem; }
.tb-action b { display: block; color: var(--teal-ink); font-size: .95rem; }
.tb-action span { display: block; color: var(--ink); font-size: .88rem; margin-top: .1rem; }
.tb-find ul { list-style: none; margin: 0; padding: 0; }
.tb-find li { display: grid; grid-template-columns: 20px 1fr auto; align-items: center; gap: .65rem; padding: .45rem 0; margin: 0;
              border-top: 1px solid var(--line); font-size: .86rem; }
.tb-find li:first-child { border-top: 0; }
.tb-find li::before { display: none !important; }
.tb-find .tb-ic { color: var(--ink-2); }
.tb-find .k { color: var(--ink); }
.tb-find .v { font-weight: 700; text-align: right; color: var(--ink-3); max-width: 11rem; }
.tb-find .is-ok .v { color: var(--green-ink); }
.tb-find .is-warn .v, .tb-find .is-missing .v { color: var(--amber-ink); }
.tb-find .is-fail .v { color: var(--red-ink); }
.tb-notes { list-style: none; margin: .9rem 0 0; padding: 0; }
.tb-notes li { font-size: .86rem; color: var(--ink-2); padding: .15rem 0 .15rem 1rem; position: relative; margin: 0; }
.tb-notes li::before { content: ""; position: absolute; left: 0; top: .72em; width: 6px; height: 6px; border-radius: 50%;
                       background: var(--teal); opacity: .7; }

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

/* Empty state */
.tb-empty-card { margin-top: 1.2rem; box-shadow: var(--sh-2); padding: 1.2rem 1.4rem; }
.tb-empty { display: grid; grid-template-columns: 1.1fr 1fr; gap: 1.4rem; align-items: stretch; }
.tb-empty-info { background: var(--teal-soft); border: 1px solid var(--teal-line); border-radius: var(--r-md); padding: 1rem 1.15rem; }
.tb-empty .h { font: 700 1.2rem/1.25 var(--display) !important; color: var(--heading); margin: 0 0 .4rem !important; padding: 0 !important; }
.tb-empty p { font-size: .9rem; color: var(--ink-2); margin: 0; }
.tb-legend { display: grid; gap: .45rem; align-content: center; }
.tb-legend div { display: flex; align-items: center; justify-content: space-between; gap: .6rem; font-size: .82rem;
                 color: var(--ink-2); padding: .5rem .75rem; border: 1px solid var(--line); border-left: 4px solid var(--lg-c);
                 border-radius: var(--r-sm); background: var(--surface); }

/* About & safety, and the closing note */
.tb-about { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 1.4rem; padding: 1.15rem 1.3rem; box-shadow: var(--sh-2); }
.tb-about .tb-ic { color: var(--teal); margin-bottom: .45rem; }
.tb-about h4 { margin-bottom: .3rem !important; }
.tb-about p { font-size: .85rem; color: var(--ink-2); margin: 0; line-height: 1.5; }
.tb-foot { display: flex; gap: .85rem; align-items: flex-start; margin-top: 1.2rem; padding: .95rem 1.2rem;
           border: 1px solid var(--line); background: #eaf1f3; border-radius: var(--r-lg); font-size: .8rem; color: var(--ink-2); }
.tb-foot .tb-ic { color: var(--teal); }
.tb-foot strong { display: block; color: var(--heading); font-weight: 600; font-size: .86rem; margin-bottom: .2rem; }

/* ---------- Streamlit controls in the same system ---------- */
.stButton > button { font-weight: 600; box-shadow: var(--sh-1);
           transition: border-color .15s var(--ease), background .15s var(--ease), color .15s var(--ease); }
[data-testid="stSelectbox"] label p { font-weight: 700; color: var(--heading); }
[data-baseweb="select"] > div { background: var(--surface); border-color: var(--line-strong) !important; box-shadow: var(--sh-1); }
[data-baseweb="select"] > div:hover { border-color: var(--teal) !important; }
[data-baseweb="select"] > div:focus-within { border-color: var(--teal) !important; box-shadow: 0 0 0 3px var(--teal-ring); }
[data-testid="stExpander"] details { border-radius: var(--r-md); background: var(--surface); border-color: var(--line); margin-top: .8rem; }
[data-testid="stExpander"] summary:hover { color: var(--teal-ink); }
:where(button, a, summary, [tabindex], input, [role="button"]):focus-visible { outline: 2px solid var(--teal) !important;
           outline-offset: 2px !important; }

/* ---------- Motion: entrance, pipeline progress, staggered results, loading ---------- */
@keyframes tb-rise { from { opacity: 0; transform: translateY(10px); } to { opacity: 1; transform: none; } }
@keyframes tb-fade { from { opacity: 0; } to { opacity: 1; } }
@keyframes tb-pop { 0% { transform: scale(.6); opacity: 0; } 70% { transform: scale(1.08); opacity: 1; } 100% { transform: scale(1); } }
@keyframes tb-grow { from { transform: scaleX(0); } to { transform: scaleX(1); } }
@keyframes tb-spin { to { transform: rotate(360deg); } }
@keyframes tb-shimmer { from { background-position: 200% 0; } to { background-position: -200% 0; } }
.tb-header, .tb-alert, .tb-steps-card, .st-key-tb-upload, .tb-section, .tb-tiles, .tb-table-wrap, .st-key-tb-results,
.tb-about, .tb-foot, .tb-empty-card, .tb-loading { animation: tb-rise .5s var(--ease) both; }
.tb-alert { animation-delay: .05s; } .tb-steps-card { animation-delay: .1s; } .st-key-tb-upload { animation-delay: .15s; }
.tb-tiles { animation-delay: .05s; } .tb-table-wrap { animation-delay: .1s; }
section[data-testid="stSidebar"] .tb-side-brand, .tb-anatomy, .tb-nav { animation: tb-fade .5s var(--ease) both; }
/* Pipeline steps: completed nodes pop in and connectors draw left to right, one step after another. */
.tb-step.is-done .tb-node, .tb-step.is-attention .tb-node { animation: tb-pop .45s var(--ease) both; }
.tb-step.is-done:not(:last-child)::after { transform-origin: left center; animation: tb-grow .45s var(--ease) both; }
.tb-step:nth-child(2) .tb-node, .tb-step:nth-child(1)::after { animation-delay: .12s; }
.tb-step:nth-child(3) .tb-node, .tb-step:nth-child(2)::after { animation-delay: .24s; }
.tb-step:nth-child(4) .tb-node, .tb-step:nth-child(3)::after { animation-delay: .36s; }
.tb-step-note { transition: color .3s var(--ease); }
.tb-node { position: relative; }
.tb-steps-card.is-running .tb-step.is-active .tb-node::after { content: ""; position: absolute; inset: -6px; border-radius: 50%;
           border: 2px solid transparent; border-top-color: var(--teal); animation: tb-spin .9s linear infinite; }
/* Results: cards and tiles arrive in a short stagger; tab panels and expanders fade when shown. */
.st-key-tb-results .tb-verdict, .st-key-tb-results .tb-action, .st-key-tb-results .tb-find, .tb-mtile,
.st-key-tb-results [data-testid="stImage"], .tb-ph { animation: tb-rise .45s var(--ease) both; }
.st-key-tb-results .tb-verdict { animation-delay: .1s; } .st-key-tb-results .tb-action { animation-delay: .18s; }
.st-key-tb-results .tb-find { animation-delay: .26s; }
.tb-mtile:nth-child(1) { animation-delay: .14s; } .tb-mtile:nth-child(2) { animation-delay: .2s; }
.tb-mtile:nth-child(3) { animation-delay: .26s; } .tb-mtile:nth-child(4) { animation-delay: .32s; }
.st-key-tb-results [role="tabpanel"], [data-testid="stExpanderDetails"] { animation: tb-fade .3s var(--ease) both; }
.tb-marker { animation: tb-fade .4s .35s var(--ease) both; }
/* Hover, focus and active states */
.tb-mtile, .tb-tile, .tb-card, .tb-action { transition: transform .2s var(--ease), box-shadow .2s var(--ease), border-color .2s var(--ease); }
.tb-mtile:hover, .tb-tile:hover { transform: translateY(-2px); box-shadow: var(--sh-3); }
.tb-action:hover { border-color: var(--teal); }
.tb-table tbody tr.is-selected td { transition: background .25s var(--ease); }
[data-testid="stFileUploaderDropzone"]:hover { transform: translateY(-1px); box-shadow: var(--sh-2); }
.stButton > button:active, [data-testid="stDownloadButton"] button:active, [data-testid="stFileUploaderDropzone"] button:active,
.st-key-tb-results [data-testid="stTab"]:active { transform: scale(.98); }
.stButton > button, [data-testid="stDownloadButton"] button { transition: transform .12s var(--ease), background .15s var(--ease),
           border-color .15s var(--ease), color .15s var(--ease), box-shadow .15s var(--ease); }
/* Loading state while R4 runs */
.tb-loading { background: var(--surface); border: 1px solid var(--line); border-radius: var(--r-lg); box-shadow: var(--sh-2);
              padding: 1.1rem 1.3rem 1.3rem; margin-top: 1rem; }
.tb-loading-h { display: flex; gap: .9rem; align-items: center; }
.tb-loading-h b { display: block; color: var(--heading); font-size: 1rem; }
.tb-loading-h span { font-size: .84rem; color: var(--ink-2); }
.tb-spinner { flex: none; width: 26px; height: 26px; border-radius: 50%; border: 3px solid var(--teal-tint); border-top-color: var(--teal);
              animation: tb-spin .9s linear infinite; }
.tb-skel { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)) 1.2fr; gap: .8rem; margin-top: 1rem; }
.tb-skel .img, .tb-skel .side i { border-radius: var(--r-md);
              background: linear-gradient(90deg, var(--surface-3) 25%, #f7f9fb 50%, var(--surface-3) 75%) 0 0 / 400% 100%;
              animation: tb-shimmer 1.6s ease-in-out infinite; }
.tb-skel .img { aspect-ratio: 1 / 1; }
.tb-skel .side { display: grid; gap: .6rem; align-content: start; }
.tb-skel .side i { display: block; height: 1.1rem; }
.tb-skel .side i:first-child { height: 4.5rem; }

/* ---------- Responsive (the sidebar takes ~300px, so content narrows before the viewport does) ---------- */
@media (max-width: 1280px) {
  .tb-tiles { grid-template-columns: repeat(4, minmax(0, 1fr)); }
  .tb-tiles .is-total { grid-column: 1 / -1; display: flex; align-items: baseline; justify-content: space-between; }
  .tb-table .opt { display: none; }
  .tb-step-note { max-width: 10rem; }
}
@media (max-width: 1100px) {
  .tb-steps { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: .9rem 1.2rem; }
  .tb-step:not(:last-child)::after { display: none; }
  .tb-step-note { max-width: none; white-space: normal; }
  .tb-about { grid-template-columns: 1fr; gap: .9rem; }
}
@media (max-width: 980px) {
  .tb-prob { min-width: 6.5rem; }
  .tb-empty { grid-template-columns: 1fr; }
}
@media (max-width: 640px) {
  .block-container { padding: 2.2rem .9rem 2rem; }
  .tb-product { font-size: 1.6rem !important; }
  .tb-steps { grid-template-columns: 1fr; }
  .tb-steps-card { padding: .95rem 1rem; }
  .st-key-tb-upload, .st-key-tb-results { padding: 1rem; }
  .tb-tiles { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .tb-prob .bar { display: none; }
  .tb-prob { min-width: 0; }
  .tb-table td.file { max-width: 8rem; }
  .tb-table th, .tb-table td { padding: .55rem .6rem; }
  .tb-ph { aspect-ratio: 16 / 9; }
  .tb-skel { grid-template-columns: 1fr 1fr; }
  .tb-anatomy img { width: 60%; }
}
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { transition: none !important; animation: none !important; scroll-behavior: auto !important; }
}
</style>
"""
