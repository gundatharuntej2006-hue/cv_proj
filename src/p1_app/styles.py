"""Styles for the P1 dashboard: deep emerald navigation, warm ivory surfaces, layered depth.

Local system fonts only (no font service requests). Category colours come from ``p1_app.view.STATUS``
and are passed to the markup as CSS variables (--c colour, --t tint, --i ink). Motion is short and eased,
and every animation stops when the user prefers reduced motion.
"""

CSS = """
<style>
@property --tbn { syntax: '<integer>'; initial-value: 0; inherits: false; }
:root {
  --tb-bg: #f6f2e9; --tb-card: #fffdf8; --tb-ink: #142b26; --tb-text: #3a514b; --tb-muted: #5f726c;
  --tb-line: #e7dfcf; --tb-soft: #eef3ee; --tb-teal: #d6e9e2; --tb-primary: #136f5f; --tb-primary-d: #0e5a4d;
  --tb-emerald: #0b3a31; --tb-side-text: #b9d6cd; --tb-coral: #e8704a; --tb-glow: #7fd9c0;
  --tb-warn-i: #6b4a00; --tb-viewer: #070c0c;
  --tb-r: 20px; --tb-mx: 0; --tb-my: 0;
  --tb-e1: 0 1px 1px rgba(40, 32, 12, .04), 0 2px 6px rgba(40, 32, 12, .05), 0 10px 24px -8px rgba(30, 50, 40, .10);
  --tb-e2: 0 1px 1px rgba(40, 32, 12, .05), 0 6px 14px rgba(40, 32, 12, .07), 0 24px 48px -16px rgba(20, 60, 45, .22);
  --tb-ease: cubic-bezier(.22, .8, .24, 1);
  --tb-mono: 'Cascadia Mono', 'SF Mono', Menlo, Consolas, monospace;
}

/* ---------------------------------------------------------------- frame, lighting, entrances */
[data-testid="stAppViewContainer"], [data-testid="stMain"] { background: var(--tb-bg); }
[data-testid="stMain"]::before { content: ""; position: fixed; inset: -10%; pointer-events: none; z-index: 0;
  background:
    radial-gradient(900px 600px at calc(78% + var(--tb-mx) * 60px) calc(8% + var(--tb-my) * 40px), rgba(127, 217, 192, .22), transparent 62%),
    radial-gradient(700px 520px at calc(18% - var(--tb-mx) * 40px) calc(96% - var(--tb-my) * 30px), rgba(232, 112, 74, .10), transparent 60%),
    radial-gradient(1200px 800px at 50% -20%, rgba(255, 255, 255, .7), transparent 70%); }
[data-testid="stMainBlockContainer"] { position: relative; z-index: 1; max-width: 1240px; padding: 2.6rem 3rem 2rem; }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stAppDeployButton"] { display: none; }
[data-testid="stMarkdown"] [data-testid="stMarkdownContainer"] p { color: var(--tb-text); }
button [data-testid="stMarkdownContainer"] p { color: inherit; }
.st-key-tb-narrow { max-width: 860px; margin: 0 auto; width: 100%; }
.tb-sr { position: absolute; width: 1px; height: 1px; overflow: hidden; clip: rect(0 0 0 0); white-space: nowrap; }
code { font-family: var(--tb-mono); }
.st-key-tb-fx, .st-key-tb-fx-scroll { display: none !important; }
hr.tb-rule { border: 0; height: 1px; background: linear-gradient(90deg, transparent, var(--tb-line), transparent); margin: 2rem 0 1.2rem; }

@keyframes tb-rise { from { opacity: 0; transform: translateY(14px) scale(.985); } to { opacity: 1; transform: none; } }
@keyframes tb-fade { from { opacity: 0; } to { opacity: 1; } }
[data-testid="stMainBlockContainer"] > div > [data-testid="stVerticalBlock"] > div { animation: tb-rise .55s var(--tb-ease) both; }
[data-testid="stMainBlockContainer"] > div > [data-testid="stVerticalBlock"] > div:nth-child(2) { animation-delay: .05s; }
[data-testid="stMainBlockContainer"] > div > [data-testid="stVerticalBlock"] > div:nth-child(3) { animation-delay: .1s; }
[data-testid="stMainBlockContainer"] > div > [data-testid="stVerticalBlock"] > div:nth-child(4) { animation-delay: .15s; }
[data-testid="stMainBlockContainer"] > div > [data-testid="stVerticalBlock"] > div:nth-child(n+5) { animation-delay: .2s; }
.tb-stagger > * { animation: tb-rise .55s var(--tb-ease) both; }
.tb-stagger > *:nth-child(2) { animation-delay: .07s; } .tb-stagger > *:nth-child(3) { animation-delay: .14s; }
.tb-stagger > *:nth-child(4) { animation-delay: .21s; } .tb-stagger > *:nth-child(n+5) { animation-delay: .28s; }

/* ---------------------------------------------------------------- depth: cards, glass, tilt */
.tb-card, [class*="st-key-tb-card"] { position: relative;
  background: linear-gradient(180deg, #fffefb 0%, var(--tb-card) 60%, #fcf8ef 100%);
  border: 1px solid rgba(231, 223, 207, .95); border-radius: var(--tb-r); padding: 24px 26px; box-shadow: var(--tb-e1);
  transition: box-shadow .35s var(--tb-ease), transform .35s var(--tb-ease); }
.tb-card h3 { font-size: 1.12rem; font-weight: 700; color: var(--tb-ink); margin: 0; padding: 0; letter-spacing: -.01em; }
.tb-card .sub { color: var(--tb-muted); font-size: .9rem; margin-top: .25rem; }
.tb-tilt { position: relative; transition: transform .35s var(--tb-ease), box-shadow .35s var(--tb-ease); will-change: transform; }
.tb-tilt:hover { box-shadow: var(--tb-e2); }
.tb-tilt::after { content: ""; position: absolute; inset: 0; border-radius: inherit; pointer-events: none; opacity: 0;
  background: radial-gradient(380px circle at var(--tb-gx, 50%) var(--tb-gy, 0%), rgba(255, 255, 255, .5), transparent 45%);
  transition: opacity .3s; }
.tb-tilt:hover::after { opacity: 1; }

/* ---------------------------------------------------------------- sidebar */
section[data-testid="stSidebar"] { width: 272px !important; min-width: 272px !important;
  background:
    radial-gradient(420px 300px at 0% 0%, rgba(127, 217, 192, .16), transparent 60%),
    radial-gradient(380px 380px at 100% 100%, rgba(232, 112, 74, .10), transparent 60%),
    url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='160' height='160'><filter id='n'><feTurbulence type='fractalNoise' baseFrequency='.85' numOctaves='2' stitchTiles='stitch'/><feColorMatrix values='0 0 0 0 1  0 0 0 0 1  0 0 0 0 1  0 0 0 .05 0'/></filter><rect width='100%' height='100%' filter='url(%23n)'/></svg>"),
    linear-gradient(180deg, #0d4337 0%, var(--tb-emerald) 55%, #082d26 100%);
  box-shadow: inset -1px 0 0 rgba(255, 255, 255, .06), 8px 0 30px -12px rgba(6, 30, 25, .5); }
section[data-testid="stSidebar"] [data-testid="stSidebarHeader"] { padding-bottom: 0; }
section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] { padding: 0 1.1rem 7rem; }
section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] [data-testid="stVerticalBlock"] { gap: .35rem; }
.tb-brand { display: flex; gap: 12px; align-items: center; margin: -.4rem 0 1.8rem .3rem; }
.tb-logo { width: 40px; height: 40px; border-radius: 12px; display: grid; place-items: center; flex: none;
  background: linear-gradient(145deg, #f6a173, var(--tb-coral) 55%, #c95232);
  box-shadow: 0 6px 16px -4px rgba(232, 112, 74, .6), inset 0 1px 0 rgba(255, 255, 255, .35); }
.tb-brand b { display: block; color: #fff; font-size: 1.14rem; letter-spacing: -.01em; line-height: 1.15; }
.tb-brand span { color: var(--tb-side-text); font-size: .8rem; letter-spacing: .02em; }
.tb-nav-label { color: rgba(185, 214, 205, .62); font-size: .7rem; font-weight: 700; letter-spacing: .14em;
  text-transform: uppercase; margin: 0 0 .7rem .9rem; }
section[data-testid="stSidebar"] .stButton { position: relative; }
section[data-testid="stSidebar"] .stButton button { justify-content: flex-start; gap: .6rem; border: 0;
  background: transparent; color: var(--tb-side-text); min-height: 46px; padding: 0 16px; border-radius: 13px;
  font-weight: 600; font-size: .95rem; box-shadow: none; position: relative; overflow: visible;
  transition: background .25s var(--tb-ease), color .25s, transform .25s var(--tb-ease); }
section[data-testid="stSidebar"] .stButton button > div { justify-content: flex-start; width: 100%; }
section[data-testid="stSidebar"] .stButton button:hover { background: rgba(255, 255, 255, .06); color: #fff; transform: translateX(2px); }
section[data-testid="stSidebar"] .stButton button[kind="primary"] { color: #fff;
  background: linear-gradient(90deg, rgba(127, 217, 192, .22), rgba(127, 217, 192, .05));
  box-shadow: inset 0 0 0 1px rgba(127, 217, 192, .24), 0 8px 22px -10px rgba(127, 217, 192, .55); }
section[data-testid="stSidebar"] .stButton button[kind="primary"]::before { content: ""; position: absolute; left: -10px;
  top: 10px; bottom: 10px; width: 4px; border-radius: 4px; background: var(--tb-glow);
  box-shadow: 0 0 12px 2px rgba(127, 217, 192, .7); animation: tb-bar .45s var(--tb-ease) both; }
@keyframes tb-bar { from { transform: scaleY(0); opacity: 0; } to { transform: scaleY(1); opacity: 1; } }
section[data-testid="stSidebar"] .stButton button:disabled { opacity: .4; background: transparent; transform: none; }
section[data-testid="stSidebar"] .stButton button:focus-visible { outline: 2px solid var(--tb-glow); outline-offset: 2px; }
.st-key-nav-results { position: relative; }
.st-key-nav-results > [data-testid="stElementContainer"]:has(.tb-nav-badge) { position: absolute; right: 14px; top: 12px;
  z-index: 2; pointer-events: none; width: auto !important; }
.tb-nav-badge { display: inline-grid; place-items: center; min-width: 24px; height: 22px; padding: 0 7px;
  border-radius: 11px; background: var(--tb-coral); color: #fff; font-size: .76rem; font-weight: 700;
  box-shadow: 0 0 0 3px rgba(232, 112, 74, .18); }
.tb-side-foot { margin-top: 1.8rem; border-radius: 14px; padding: 12px 14px; font-size: .8rem; line-height: 1.35;
  display: flex; gap: 10px; color: #f7e7c2; background: rgba(251, 240, 211, .08); border: 1px solid rgba(251, 240, 211, .18); }
.tb-side-foot b { display: block; color: #fff2d6; font-weight: 650; }
.tb-pulse { width: 8px; height: 8px; border-radius: 50%; background: #f5c25b; margin-top: 5px; flex: none;
  animation: tb-ping 2.4s infinite; }
@keyframes tb-ping { 0% { box-shadow: 0 0 0 0 rgba(245, 194, 91, .55); } 80%, 100% { box-shadow: 0 0 0 9px rgba(245, 194, 91, 0); } }

/* ---------------------------------------------------------------- page heads, buttons */
.tb-eyebrow { font-size: .74rem; font-weight: 750; letter-spacing: .14em; text-transform: uppercase; color: var(--tb-primary);
  display: inline-flex; gap: 8px; align-items: center; }
.tb-eyebrow::before { content: ""; width: 18px; height: 2px; background: currentColor; border-radius: 2px; }
.tb-page-h h1 { font-size: 2.5rem; font-weight: 780; letter-spacing: -.03em; color: var(--tb-ink); margin: .35rem 0 0;
  padding: 0; line-height: 1.1; }
.tb-page-h p { color: var(--tb-text); font-size: 1.04rem; margin: .55rem 0 0; max-width: 60ch; line-height: 1.5; }
.tb-crumb { color: var(--tb-muted); font-size: .88rem; margin-top: .25rem; }
.tb-crumb code { background: none; color: var(--tb-muted); padding: 0; font-size: .84rem; }
.stButton button, [data-testid="stDownloadButton"] button, [data-testid="stPopover"] button {
  border-radius: 13px; min-height: 44px; font-weight: 650; padding: 0 18px;
  transition: transform .25s var(--tb-ease), box-shadow .25s var(--tb-ease), background .2s; }
.stButton button[kind="primary"] { background: linear-gradient(180deg, #198170, var(--tb-primary)); border-color: var(--tb-primary);
  box-shadow: 0 1px 0 rgba(255, 255, 255, .25) inset, 0 8px 18px -8px rgba(19, 111, 95, .6); }
.stButton button[kind="primary"]:hover { transform: translateY(-1px); background: var(--tb-primary-d); }
.stButton button[kind="secondary"], [data-testid="stDownloadButton"] button, [data-testid="stPopover"] > div > button {
  background: var(--tb-card); border: 1px solid var(--tb-line); color: var(--tb-ink); box-shadow: var(--tb-e1); }
.stButton button[kind="secondary"]:not(:disabled):hover, [data-testid="stDownloadButton"] button:hover,
[data-testid="stPopover"] > div > button:hover { transform: translateY(-1px); box-shadow: var(--tb-e2); border-color: #d8ccb2; }
.stButton button[kind="tertiary"] { color: var(--tb-primary); font-weight: 650; padding: 0 4px; min-height: 36px; }
.stButton button:focus-visible, [data-testid="stDownloadButton"] button:focus-visible { outline: 2px solid var(--tb-primary); outline-offset: 2px; }

/* ---------------------------------------------------------------- pills, dots, rings */
.tb-pill { display: inline-flex; align-items: center; gap: 6px; padding: 4px 11px; border-radius: 999px; font-size: .8rem;
  font-weight: 700; white-space: nowrap; background: var(--t); color: var(--i); box-shadow: inset 0 0 0 1px rgba(0, 0, 0, .04); }
.tb-pill::before { content: ""; width: 7px; height: 7px; border-radius: 50%; background: var(--c); }
.tb-dot { width: 9px; height: 9px; border-radius: 50%; background: var(--c); display: inline-block; flex: none;
  box-shadow: 0 0 0 3px color-mix(in srgb, var(--c) 22%, transparent); }
.tb-ring { position: relative; width: 132px; height: 132px; flex: none; }
.tb-ring svg { width: 100%; height: 100%; transform: rotate(-90deg); overflow: visible; }
.tb-ring .trk { fill: none; stroke: rgba(20, 43, 38, .09); stroke-width: 10; }
.tb-ring .val { fill: none; stroke: var(--c); stroke-width: 10; stroke-linecap: round; stroke-dasharray: 326.73;
  filter: drop-shadow(0 0 5px color-mix(in srgb, var(--c) 55%, transparent)); animation: tb-ring 1.3s var(--tb-ease) both; }
.tb-ring .tick { stroke: var(--tb-ink); stroke-width: 2.2; stroke-linecap: round; opacity: .55; }
@keyframes tb-ring { from { stroke-dashoffset: 326.73; } }
.tb-ring .mid { position: absolute; inset: 0; display: grid; place-content: center; text-align: center; }
.tb-ring .mid b { display: block; font-size: 1.65rem; font-weight: 800; color: var(--i); letter-spacing: -.03em; line-height: 1; }
.tb-ring .mid span { display: block; font-size: .7rem; color: var(--tb-muted); margin-top: 5px; font-weight: 650;
  letter-spacing: .04em; text-transform: uppercase; }
.tb-ring.is-sm { width: 104px; height: 104px; } .tb-ring.is-sm .mid b { font-size: 1.35rem; }

/* ---------------------------------------------------------------- upload page */
.st-key-tb-lung { border-radius: 26px; overflow: hidden; position: relative; min-height: 380px;
  background: radial-gradient(120% 90% at 50% 35%, #1b5a4c 0%, #0c3a31 45%, #061f1a 100%);
  box-shadow: var(--tb-e2), inset 0 0 0 1px rgba(127, 217, 192, .15); }
.st-key-tb-lung iframe { display: block; }
.tb-hero-meta { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 1.1rem; }
.tb-chipline { display: inline-flex; gap: 7px; align-items: center; padding: 7px 12px; border-radius: 999px;
  background: rgba(255, 253, 248, .75); border: 1px solid var(--tb-line); color: var(--tb-text); font-size: .82rem; font-weight: 600;
  box-shadow: var(--tb-e1); }
.tb-chipline i { font-style: normal; color: var(--tb-primary); font-weight: 800; }
.st-key-tb-drop [data-testid="stFileUploader"] > label { display: none; }
.st-key-tb-drop [data-testid="stFileUploaderDropzone"] { position: relative; overflow: hidden;
  background: linear-gradient(180deg, rgba(255, 254, 250, .92), rgba(250, 246, 237, .88));
  border: 2px dashed #b4cdc3; border-radius: 24px; padding: 42px 24px 36px; display: flex; flex-direction: column;
  align-items: center; gap: 16px; text-align: center; min-height: 270px; justify-content: center; box-shadow: var(--tb-e1);
  transition: border-color .3s, box-shadow .3s var(--tb-ease), transform .3s var(--tb-ease), background .3s; }
.st-key-tb-drop [data-testid="stFileUploaderDropzone"]:hover { border-color: var(--tb-primary); box-shadow: var(--tb-e2);
  transform: translateY(-2px); background: linear-gradient(180deg, #fffefb, #eef6f1); }
.st-key-tb-drop [data-testid="stFileUploaderDropzone"]::after { content: ""; position: absolute; left: 6%; right: 6%; height: 2px;
  top: 14%; background: linear-gradient(90deg, transparent, rgba(19, 111, 95, .6), transparent); animation: tb-sweep 3.8s ease-in-out infinite;
  pointer-events: none; }
@keyframes tb-sweep { 0%, 100% { top: 12%; opacity: 0; } 15% { opacity: .75; } 50% { top: 88%; opacity: .75; } 65% { opacity: 0; } }
.st-key-tb-drop [data-testid="stFileUploaderDropzone"]::before { content: ""; order: -2; width: 76px; height: 76px; flex: none;
  border-radius: 22px; box-shadow: 0 12px 22px -10px rgba(19, 111, 95, .55), inset 0 1px 0 #fff;
  background: url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23136f5f' stroke-width='1.8' stroke-linecap='round' stroke-linejoin='round'><path d='M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4'/><path d='m17 8-5-5-5 5'/><path d='M12 3v12'/></svg>") center / 32px no-repeat,
    linear-gradient(160deg, #eef8f4, var(--tb-teal));
  animation: tb-float 4s ease-in-out infinite; }
@keyframes tb-float { 0%, 100% { translate: 0 0; } 50% { translate: 0 -5px; } }
.st-key-tb-drop [data-testid="stFileUploaderDropzoneInstructions"] { order: -1; margin: 0; text-align: center; }
.st-key-tb-drop [data-testid="stFileUploaderDropzoneInstructions"] span { font-size: 0 !important; display: block; white-space: normal !important; overflow: visible !important; text-overflow: clip !important; }
.st-key-tb-drop [data-testid="stFileUploaderDropzoneInstructions"] span::before { content: "Drop chest X-rays here";
  display: block; font-size: 1.4rem; font-weight: 750; color: var(--tb-ink); letter-spacing: -.015em; }
.st-key-tb-drop [data-testid="stFileUploaderDropzoneInstructions"] span::after {
  content: "PNG, JPEG or DICOM · frontal chest radiographs · one file or many"; display: block; font-size: .95rem;
  color: var(--tb-text); margin-top: 6px; font-weight: 400; white-space: normal; }
.st-key-tb-drop [data-testid="stFileUploaderDropzone"] button { background: linear-gradient(180deg, #198170, var(--tb-primary));
  color: #fff !important; border: 0; min-height: 48px; padding: 0 26px; border-radius: 13px; font-weight: 650; font-size: 1rem;
  box-shadow: 0 1px 0 rgba(255, 255, 255, .25) inset, 0 10px 20px -10px rgba(19, 111, 95, .7); position: relative; z-index: 1; }
.st-key-tb-drop [data-testid="stFileUploaderFile"], .st-key-tb-drop [data-testid="stFileUploaderPagination"] { display: none; }
.tb-privacy { color: var(--tb-text); font-size: .88rem; margin: .9rem 0 0; display: flex; gap: 8px; align-items: center; }
.tb-review { border-radius: 18px; padding: 14px 18px; margin: 1.2rem 0 0; display: flex; gap: 12px; align-items: flex-start;
  background: linear-gradient(135deg, #fdf3d6, #fbecc8); color: var(--tb-warn-i); border: 1px solid #f1dca2;
  box-shadow: var(--tb-e1); font-size: .9rem; line-height: 1.5; }
.tb-review b { color: #5c3d00; display: block; }
.tb-review .ic { width: 30px; height: 30px; border-radius: 10px; background: #fff7df; display: grid; place-items: center;
  flex: none; color: #9a5d00; font-weight: 800; box-shadow: inset 0 0 0 1px #f1dca2; }
.tb-legend { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-top: .9rem; }
.tb-legend > div { position: relative; border-radius: 16px; padding: 14px 16px 16px; background: var(--tb-card);
  border: 1px solid var(--tb-line); box-shadow: var(--tb-e1); font-size: .86rem; color: var(--tb-text); overflow: hidden; }
.tb-legend > div::before { content: ""; position: absolute; left: 0; right: 0; bottom: 0; height: 3px; background: var(--c); opacity: .85; }
.tb-legend .tb-pill { margin-bottom: 8px; }
.tb-legend span:not(.tb-pill) { display: block; line-height: 1.4; }
.st-key-tb-have { margin-top: 1.2rem; padding: 12px 18px; border-radius: 16px; background: rgba(214, 233, 226, .45);
  border: 1px solid rgba(19, 111, 95, .15); }

/* processing view: scanning frame + pipeline rail */
.tb-proc { display: grid; grid-template-columns: 1.05fr 1fr; gap: 22px; align-items: stretch; margin-top: 1.2rem; }
.tb-scan { position: relative; border-radius: 22px; overflow: hidden; background: var(--tb-viewer); min-height: 330px;
  display: grid; place-items: center; box-shadow: var(--tb-e2), inset 0 0 0 1px rgba(127, 217, 192, .14); }
.tb-scan img { max-width: 82%; max-height: 300px; filter: grayscale(1) contrast(1.05); opacity: .92; animation: tb-fade .5s both; }
.tb-scan .beam { position: absolute; left: 0; right: 0; height: 80px; top: -80px; animation: tb-beam 2.4s linear infinite;
  background: linear-gradient(180deg, transparent, rgba(127, 217, 192, .14) 70%, rgba(127, 217, 192, .85) 98%, transparent); }
@keyframes tb-beam { to { top: 100%; } }
.tb-scan .grid { position: absolute; inset: 0; opacity: .12; background-image:
  linear-gradient(rgba(127, 217, 192, .6) 1px, transparent 1px), linear-gradient(90deg, rgba(127, 217, 192, .6) 1px, transparent 1px);
  background-size: 32px 32px; }
.tb-corners { position: absolute; inset: 0; pointer-events: none; }
.tb-corners span:not(.tb-hud) { position: absolute; width: 26px; height: 26px; border: 2px solid rgba(127, 217, 192, .75); }
.tb-corners span:nth-child(1) { top: 14px; left: 14px; border-right: 0; border-bottom: 0; border-radius: 8px 0 0 0; }
.tb-corners span:nth-child(2) { top: 14px; right: 14px; border-left: 0; border-bottom: 0; border-radius: 0 8px 0 0; }
.tb-corners span:nth-child(3) { bottom: 14px; left: 14px; border-right: 0; border-top: 0; border-radius: 0 0 0 8px; }
.tb-corners span:nth-child(4) { bottom: 14px; right: 14px; border-left: 0; border-top: 0; border-radius: 0 0 8px 0; }
.tb-hud { position: absolute; font-family: var(--tb-mono); font-size: .72rem; color: rgba(200, 236, 226, .85); letter-spacing: .04em;
  max-width: 70%; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.tb-hud.tl { top: 18px; left: 50px; } .tb-hud.tr { top: 18px; right: 50px; } .tb-hud.br { bottom: 18px; right: 50px; } .tb-hud.bl { bottom: 18px; left: 50px; }
.tb-dcm { color: #cfe3dc; text-align: center; font-size: .9rem; }
.tb-dcm b { display: block; font-size: 2rem; color: #fff; letter-spacing: .12em; }
.tb-loading { display: flex; flex-direction: column; justify-content: center; }
.tb-loading-h { display: flex; gap: 14px; align-items: flex-start; }
.tb-loading-h b { display: block; color: var(--tb-ink); font-size: 1.1rem; }
.tb-loading-h span { color: var(--tb-text); font-size: .9rem; line-height: 1.45; }
.tb-spinner { width: 30px; height: 30px; border-radius: 50%; flex: none; border: 3px solid var(--tb-teal);
  border-top-color: var(--tb-primary); animation: tb-spin .9s linear infinite; }
@keyframes tb-spin { to { transform: rotate(360deg); } }
.tb-rail { list-style: none; margin: 1rem 0 0; padding: 0; position: relative; }
.tb-rail::before { content: ""; position: absolute; left: 15px; top: 16px; bottom: 16px; width: 2px;
  background: linear-gradient(180deg, var(--tb-primary), rgba(19, 111, 95, .12)); }
.tb-rail li { position: relative; display: flex; gap: 14px; align-items: center; padding: 7px 0; color: var(--tb-ink); font-weight: 600; }
.tb-node { width: 32px; height: 32px; border-radius: 50%; display: grid; place-items: center; flex: none; z-index: 1;
  background: var(--tb-card); border: 2px solid var(--tb-primary); font-size: .78rem; font-weight: 800; color: var(--tb-primary);
  animation: tb-node 2.4s ease-in-out infinite; }
.tb-rail li:nth-child(2) .tb-node { animation-delay: .3s; } .tb-rail li:nth-child(3) .tb-node { animation-delay: .6s; }
.tb-rail li:nth-child(4) .tb-node { animation-delay: .9s; } .tb-rail li:nth-child(5) .tb-node { animation-delay: 1.2s; }
@keyframes tb-node { 0%, 100% { box-shadow: 0 0 0 0 rgba(19, 111, 95, .3); } 50% { box-shadow: 0 0 0 7px rgba(19, 111, 95, 0); } }
.tb-rail-note { color: var(--tb-muted); font-size: .82rem; margin-top: .6rem; }

/* ---------------------------------------------------------------- results page */
.tb-counts { display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; margin: 1.6rem 0 1.4rem; }
.tb-count { position: relative; overflow: hidden; border-radius: var(--tb-r); padding: 20px 22px 18px; color: var(--i);
  background: linear-gradient(160deg, #fffefb 10%, var(--t) 130%); border: 1px solid color-mix(in srgb, var(--c) 24%, #ece4d3);
  box-shadow: var(--tb-e1); }
.tb-count::before { content: ""; position: absolute; right: -34px; top: -34px; width: 130px; height: 130px; border-radius: 50%;
  background: radial-gradient(circle, color-mix(in srgb, var(--c) 30%, transparent), transparent 70%); pointer-events: none; }
.tb-count .k { display: flex; gap: 9px; align-items: center; font-weight: 700; font-size: .95rem; }
.tb-count .n { font-size: 2.7rem; font-weight: 800; line-height: 1.05; margin: .5rem 0 .2rem; letter-spacing: -.03em;
  font-variant-numeric: tabular-nums; }
.tb-num { --tbn: var(--to); counter-reset: tbn var(--tbn); animation: tb-count 1.1s var(--tb-ease) both; }
.tb-num::after { content: counter(tbn); }
@keyframes tb-count { from { --tbn: 0; } }
.tb-count .d { font-size: .86rem; font-weight: 600; opacity: .92; }
.tb-count .bar { height: 5px; border-radius: 4px; background: rgba(20, 43, 38, .08); margin-top: 12px; overflow: hidden; }
.tb-count .bar i { display: block; height: 100%; background: var(--c); border-radius: 4px; transform-origin: left;
  animation: tb-grow 1.1s var(--tb-ease) both; }
@keyframes tb-grow { from { transform: scaleX(0); } }
.tb-count[data-priority="tb"][data-live="1"] .tb-dot { animation: tb-alert 1.8s ease-in-out infinite; }
@keyframes tb-alert { 50% { box-shadow: 0 0 0 7px color-mix(in srgb, var(--c) 0%, transparent); }
  0%, 100% { box-shadow: 0 0 0 0 color-mix(in srgb, var(--c) 45%, transparent); } }
.tb-strip-zones { position: relative; height: 18px; font-size: .78rem; font-weight: 750; margin: 1.3rem 0 .4rem; }
.tb-strip-zones span { position: absolute; }
.tb-strip { position: relative; height: 70px; border-radius: 16px; overflow: hidden; display: flex;
  box-shadow: inset 0 1px 3px rgba(0, 0, 0, .06); }
.tb-strip > span { height: 100%; }
.tb-strip > span + span { border-left: 2px dashed rgba(20, 43, 38, .3); }
.tb-strip .pt { position: absolute; width: 16px; height: 16px; border-radius: 50%; background: var(--c); border: 2.5px solid #fff;
  transform: translate(-50%, -50%); box-shadow: 0 0 0 4px color-mix(in srgb, var(--c) 25%, transparent), 0 3px 8px rgba(0, 0, 0, .2);
  animation: tb-pop .6s var(--tb-ease) both; transition: transform .2s; }
.tb-strip .pt:hover { transform: translate(-50%, -50%) scale(1.35); }
@keyframes tb-pop { from { transform: translate(-50%, -50%) scale(0); } }
.tb-strip-scale { position: relative; height: 18px; font-size: .76rem; color: var(--tb-muted); margin-top: 6px; }
.tb-strip-scale span { position: absolute; transform: translateX(-50%); }
.tb-strip-foot { display: flex; justify-content: space-between; gap: 12px; color: var(--tb-muted); font-size: .84rem; margin-top: .6rem; }
.tb-lockline { display: inline-flex; gap: 6px; align-items: center; color: var(--tb-muted); font-size: .85rem; }

.st-key-tb-card-list { padding: 22px 0 12px; }
.st-key-tb-card-list .tb-list-h { padding: 0 28px; }
.st-key-tb-card-list [data-testid="stTextInput"] { padding-right: 28px; }
.st-key-tb-card-list [data-testid="stTextInput"] [data-baseweb="input"] { background: var(--tb-soft); border: 0; border-radius: 13px; }
.tb-thead { display: grid; grid-template-columns: var(--cols); gap: 12px; padding: 12px 28px; margin-top: 10px;
  border-top: 1px solid var(--tb-line); border-bottom: 1px solid var(--tb-line); color: var(--tb-muted); font-size: .74rem;
  font-weight: 700; letter-spacing: .06em; text-transform: uppercase; background: rgba(238, 243, 238, .55); }
.tb-row { position: relative; display: grid; grid-template-columns: var(--cols); gap: 12px; align-items: center;
  padding: 12px 28px; font-size: .97rem; color: var(--tb-ink); transition: background .25s, transform .25s var(--tb-ease); }
.tb-row::before { content: ""; position: absolute; left: 10px; top: 14px; bottom: 14px; width: 4px; border-radius: 4px;
  background: var(--c); opacity: .85; }
.tb-row[data-priority="tb"]::before { box-shadow: 0 0 12px 1px color-mix(in srgb, var(--c) 70%, transparent);
  animation: tb-blink 2.2s ease-in-out infinite; }
.tb-row[data-priority="none"]::before { opacity: .35; }
@keyframes tb-blink { 50% { opacity: .45; } }
.tb-row .num, .tb-thead .num { text-align: right; font-variant-numeric: tabular-nums; }
.tb-row .rank { color: var(--tb-muted); font-weight: 650; }
.tb-row .file { display: flex; gap: 14px; align-items: center; min-width: 0; font-weight: 650; }
.tb-row .file span { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.tb-row .prob { font-weight: 800; color: var(--i); }
.tb-row .prob .uncal { display: block; font-size: .7rem; font-weight: 600; color: var(--tb-muted); white-space: nowrap; }
.tb-row .muted { color: var(--tb-muted); }
.tb-row .chev { color: var(--tb-muted); text-align: right; font-size: 1.3rem; transition: transform .25s var(--tb-ease), color .2s; }
.tb-thumb { width: 52px; height: 52px; border-radius: 12px; object-fit: cover; background: #10181a; flex: none;
  box-shadow: 0 4px 10px -4px rgba(0, 0, 0, .45), inset 0 0 0 1px rgba(255, 255, 255, .08); }
.tb-thumb.is-dcm { display: grid; place-items: center; background: var(--tb-soft); color: var(--tb-text); font-size: .72rem; font-weight: 700; }
.tb-row.is-selected { background: linear-gradient(90deg, rgba(214, 233, 226, .7), transparent); }
[class*="st-key-tb-row-"] { position: relative; gap: 0; }
[class*="st-key-tb-row-"] + [class*="st-key-tb-row-"] .tb-row { border-top: 1px solid rgba(231, 223, 207, .65); }
[class*="st-key-tb-row-"]:hover .tb-row { background: rgba(238, 243, 238, .8); transform: translateX(3px); }
[class*="st-key-tb-row-"]:hover .chev { transform: translateX(4px); color: var(--tb-primary); }
[class*="st-key-tb-row-"] .stButton { position: absolute; inset: 0; z-index: 3; }
[class*="st-key-tb-row-"] [data-testid="stElementContainer"]:has(> .stButton) { position: static; }
[class*="st-key-tb-row-"] .stButton button { width: 100%; height: 100%; opacity: 0; border-radius: 0; }
[class*="st-key-tb-row-"] .stButton button:focus-visible { opacity: 1; background: transparent; outline: 2px solid var(--tb-primary);
  outline-offset: -2px; color: transparent; }
.tb-none { padding: 34px 28px; color: var(--tb-muted); text-align: center; }
.tb-none b { display: block; color: var(--tb-ink); font-size: 1rem; margin-bottom: .2rem; }

/* ---------------------------------------------------------------- case page */
.tb-case-h h1 { font-size: 2.1rem; font-weight: 780; letter-spacing: -.025em; color: var(--tb-ink); margin: .3rem 0 0; padding: 0;
  overflow-wrap: anywhere; }
.tb-pos { text-align: center; font-weight: 700; color: var(--tb-ink); white-space: nowrap; transform: translateY(-6px); }
.st-key-tb-pager [data-testid="stMarkdown"] p { margin: 0; }
.st-key-tb-card-viewer { padding: 16px 18px 16px; background: linear-gradient(180deg, #13201e, #0b1413) !important;
  border-color: rgba(127, 217, 192, .16) !important; box-shadow: var(--tb-e2) !important; }
.st-key-tb-card-viewer [data-testid="stMarkdown"] p, .st-key-tb-card-viewer [data-testid="stWidgetLabel"] p,
.st-key-tb-card-viewer label p { color: #cfe0da !important; }
.st-key-tb-card-viewer [role="tablist"] { border-bottom: 1px solid rgba(127, 217, 192, .16); }
.st-key-tb-card-viewer [role="tab"] { color: #9fb6af; font-weight: 650; }
.st-key-tb-card-viewer [role="tab"] p { color: inherit !important; }
.st-key-tb-card-viewer [role="tab"][aria-selected="true"] { color: #fff; }
.st-key-tb-card-viewer .react-aria-SelectionIndicator { background: var(--tb-glow) !important; box-shadow: 0 0 10px rgba(127, 217, 192, .8); }
.st-key-tb-card-viewer [data-testid="stButtonGroup"], .st-key-tb-card-viewer [data-testid="stButtonGroup"] > div { flex-wrap: wrap; }
.st-key-tb-card-viewer [data-testid="stButtonGroup"] button { background: rgba(255, 255, 255, .05); color: #cfe0da;
  border-color: rgba(127, 217, 192, .2); min-height: 36px; }
.st-key-tb-card-viewer [data-testid="stButtonGroup"] button p { color: inherit !important; }
.st-key-tb-card-viewer [data-testid="stButtonGroup"] button[aria-checked="true"] { background: rgba(127, 217, 192, .22); color: #fff;
  border-color: rgba(127, 217, 192, .55); box-shadow: 0 0 14px -4px rgba(127, 217, 192, .7); }
.st-key-tb-card-viewer [data-testid="stCheckbox"] p { color: #cfe0da !important; }
.st-key-tb-card-viewer [data-testid="stCheckbox"] label:has(input:not(:checked)) > div:not([data-testid]) {
  background: rgba(255, 255, 255, .2); }
.st-key-tb-stage, .st-key-tb-stage-inv { position: relative; background: var(--tb-viewer); border-radius: 16px; padding: 26px;
  min-height: 460px; display: flex; align-items: center; justify-content: center; overflow: hidden;
  box-shadow: inset 0 0 0 1px rgba(127, 217, 192, .12), inset 0 0 90px rgba(0, 0, 0, .7); }
.st-key-tb-stage > [data-testid="stElementContainer"]:has(.tb-corners),
.st-key-tb-stage-inv > [data-testid="stElementContainer"]:has(.tb-corners) { position: absolute; inset: 0; width: 100% !important;
  pointer-events: none; z-index: 2; margin: 0; }
.st-key-tb-stage [data-testid="stImage"] img, .st-key-tb-stage-inv [data-testid="stImage"] img { border-radius: 4px;
  max-height: 620px; object-fit: contain; animation: tb-fade .45s both; }
.st-key-tb-stage-inv [data-testid="stImage"] img { filter: invert(1); }
.st-key-tb-stage [data-testid="stImageCaption"], .st-key-tb-stage-inv [data-testid="stImageCaption"] { color: #9fb6af; }
.tb-stage-note { color: #c9d4d2; text-align: center; padding: 60px 20px; }
.tb-stage-note b { display: block; color: #fff; margin-bottom: 4px; }
.tb-viewer-foot { display: flex; justify-content: space-between; gap: 12px; color: #8fa7a0; font-size: .8rem; margin-top: .6rem;
  font-family: var(--tb-mono); }
.tb-viewer-foot code { background: none; color: #b9ccc6; padding: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.tb-viewer-note { color: #8fa7a0 !important; font-size: .84rem; }

.tb-verdict { position: relative; overflow: hidden; border-radius: 22px; padding: 22px 22px 20px; color: var(--i);
  background: linear-gradient(150deg, #fffefb 0%, var(--t) 75%); border: 1px solid color-mix(in srgb, var(--c) 32%, #ece4d3);
  box-shadow: var(--tb-e2); animation: tb-rise .55s var(--tb-ease) both; }
.tb-verdict::before { content: ""; position: absolute; right: -70px; top: -70px; width: 240px; height: 240px; border-radius: 50%;
  background: radial-gradient(circle, color-mix(in srgb, var(--c) 32%, transparent), transparent 68%); pointer-events: none; }
.tb-verdict[data-priority="tb"] { box-shadow: var(--tb-e2), 0 0 0 4px color-mix(in srgb, var(--c) 14%, transparent); }
.tb-verdict .top { position: relative; display: flex; justify-content: space-between; gap: 14px; align-items: center; }
.tb-verdict .lab { font-size: .74rem; font-weight: 750; letter-spacing: .1em; text-transform: uppercase; opacity: .9; }
.tb-verdict .cat { display: flex; gap: 12px; align-items: center; font-size: 2rem; font-weight: 850; letter-spacing: -.03em;
  line-height: 1.1; margin-top: .4rem; }
.tb-verdict .glyph { width: 42px; height: 42px; border-radius: 13px; display: grid; place-items: center; font-size: 1.15rem; flex: none;
  background: var(--c); color: #fff; box-shadow: 0 8px 18px -6px var(--c); }
.tb-verdict[data-priority="tb"] .glyph { animation: tb-alert 1.8s ease-in-out infinite; }
.tb-verdict .tag { display: inline-block; background: rgba(255, 255, 255, .88); border-radius: 999px; padding: 4px 12px;
  font-size: .8rem; font-weight: 700; margin-top: .75rem; box-shadow: inset 0 0 0 1px rgba(0, 0, 0, .05); }
.tb-verdict .act { position: relative; margin-top: 1rem; font-size: .74rem; font-weight: 750; letter-spacing: .08em;
  text-transform: uppercase; opacity: .95; }
.tb-verdict .act b { display: block; font-size: 1rem; margin-top: .25rem; letter-spacing: 0; text-transform: none; }
.tb-meter-box { position: relative; background: rgba(255, 255, 255, .82); border-radius: 15px; padding: 12px 14px 8px; margin-top: 1rem;
  box-shadow: inset 0 0 0 1px rgba(0, 0, 0, .04); }
.tb-meter-z { position: relative; height: 16px; font-size: .76rem; font-weight: 750; margin-bottom: 6px; }
.tb-meter-z span { position: absolute; }
.tb-meter { position: relative; height: 22px; border-radius: 8px; display: flex; }
.tb-meter > span:first-child { border-radius: 8px 0 0 8px; } .tb-meter > span:nth-child(3) { border-radius: 0 8px 8px 0; }
.tb-meter > span + span { border-left: 2px dashed rgba(20, 43, 38, .3); }
.tb-marker { position: absolute; top: 50%; width: 22px; height: 22px; border-radius: 50%; background: var(--c); border: 3px solid #fff;
  transform: translate(-50%, -50%); box-shadow: 0 0 0 2px var(--tb-ink), 0 0 14px 2px color-mix(in srgb, var(--c) 60%, transparent);
  animation: tb-slide 1.2s var(--tb-ease) both; }
@keyframes tb-slide { from { left: 0; } }
.tb-meter-s { position: relative; height: 18px; font-size: .74rem; color: var(--tb-muted); margin-top: 6px; }
.tb-meter-s span { position: absolute; transform: translateX(-50%); }

.tb-list { list-style: none; margin: .9rem 0 0; padding: 0; }
.tb-list li { display: flex; justify-content: space-between; gap: 12px; align-items: center; padding: 10px 0;
  border-top: 1px solid var(--tb-line); font-size: .94rem; color: var(--tb-ink); }
.tb-list li:first-child { border-top: 0; }
.tb-list .l { display: flex; gap: 10px; align-items: center; } .tb-list .r { color: var(--tb-muted); font-size: .86rem; text-align: right; }
.tb-tick { width: 20px; height: 20px; border-radius: 50%; display: inline-grid; place-items: center; flex: none; font-size: .66rem;
  font-weight: 800; background: var(--t); color: var(--i); }
.tb-tick.is-ok { --t: #e1f1e3; --i: #1f5f33; } .tb-tick.is-warn, .tb-tick.is-missing { --t: #fcf0d0; --i: #7a4a05; }
.tb-tick.is-fail { --t: #fde7df; --i: #9c2f19; } .tb-tick.is-skipped { --t: #eceef0; --i: #3f4655; }
.tb-figs { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-top: .9rem; }
.tb-fig { position: relative; border-radius: 15px; padding: 14px 16px; background: linear-gradient(160deg, #f6faf6, var(--tb-soft));
  border: 1px solid rgba(214, 233, 226, .95); transition: transform .3s var(--tb-ease), box-shadow .3s; }
.tb-fig:hover { transform: translateY(-2px); box-shadow: var(--tb-e1); }
.tb-fig .k { color: var(--tb-text); font-size: .8rem; font-weight: 600; }
.tb-fig .v { color: var(--tb-ink); font-size: 1.35rem; font-weight: 800; margin-top: .3rem; letter-spacing: -.02em; }
.tb-flow { list-style: none; margin: .9rem 0 0; padding: 0; position: relative; }
.tb-flow::before { content: ""; position: absolute; left: 13px; top: 14px; bottom: 14px; width: 2px;
  background: linear-gradient(180deg, var(--tb-primary), var(--tb-line)); }
.tb-flow li { position: relative; display: flex; justify-content: space-between; gap: 12px; align-items: center; padding: 9px 0; }
.tb-flow .l { display: flex; gap: 12px; align-items: center; font-weight: 650; color: var(--tb-ink); }
.tb-flow .r { color: var(--tb-muted); font-size: .84rem; text-align: right; }
.tb-flow .tb-tick { width: 28px; height: 28px; font-size: .78rem; box-shadow: 0 0 0 4px var(--tb-card); }
.tb-caveat { color: var(--tb-muted); font-size: .88rem; margin-top: .9rem; display: flex; gap: 6px; align-items: center; }
.tb-trace { list-style: none; margin: .4rem 0 0; padding: 0; }
.tb-trace li { display: grid; grid-template-columns: 26px 170px 1fr; gap: 10px; align-items: center; padding: 10px 0;
  border-top: 1px solid rgba(127, 217, 192, .12); font-size: .92rem; }
.tb-trace li:first-child { border-top: 0; }
.tb-trace .t { font-weight: 650; color: #e7f1ee; } .tb-trace .s { color: #9fb6af; overflow-wrap: anywhere; }
.tb-notes { color: #b9ccc6; font-size: .88rem; padding-left: 1.1rem; margin: .8rem 0 0; }
.tb-soft { display: flex; gap: 12px; align-items: flex-start; background: rgba(127, 217, 192, .08); border-radius: 14px;
  padding: 16px 18px; color: #b9ccc6; border: 1px solid rgba(127, 217, 192, .14); }
.tb-soft b { display: block; color: #fff; }
.tb-soft.is-light { background: var(--tb-soft); color: var(--tb-text); border-color: rgba(214, 233, 226, .95); }
.tb-soft.is-light b { color: var(--tb-ink); }
.st-key-tb-card-viewer [data-testid="stExpander"] { background: rgba(255, 255, 255, .03); border-color: rgba(127, 217, 192, .16); }
.st-key-tb-card-viewer [data-testid="stExpander"] summary, .st-key-tb-card-viewer [data-testid="stExpander"] summary p { color: #cfe0da !important; }

/* ---------------------------------------------------------------- about page */
.tb-safety { position: relative; overflow: hidden; border-radius: 26px; padding: 28px 30px; margin-top: 1.8rem; color: #f3ead2;
  background: radial-gradient(120% 120% at 100% 0%, rgba(232, 112, 74, .22), transparent 50%),
              linear-gradient(140deg, #0f4a3e, var(--tb-emerald) 60%, #082a23); box-shadow: var(--tb-e2); }
.tb-safety h3 { color: #fff; font-size: 1.25rem; margin: 0 0 .5rem; padding: 0; display: flex; gap: 10px; align-items: center; }
.tb-safety p { color: #eadfc4 !important; margin: 0; line-height: 1.55; max-width: 72ch; }
.tb-safety p b { color: #fff; }
.tb-layer { display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; margin-top: 1.3rem; }
.tb-layer > div { position: relative; border-radius: 18px; padding: 16px; background: rgba(255, 255, 255, .07);
  border: 1px solid rgba(255, 255, 255, .13); font-size: .86rem; color: #d7e7e1; line-height: 1.45;
  box-shadow: 0 12px 24px -14px rgba(0, 0, 0, .5); }
.tb-layer > div:hover { background: rgba(255, 255, 255, .1); }
.tb-layer b { display: block; color: #fff; font-size: .96rem; margin: .6rem 0 .2rem; }
.tb-layer i { font-style: normal; width: 34px; height: 34px; border-radius: 11px; display: grid; place-items: center;
  background: rgba(127, 217, 192, .16); color: var(--tb-glow); box-shadow: inset 0 0 0 1px rgba(127, 217, 192, .3); font-weight: 800; }
.tb-layer .is-warn i { background: rgba(245, 194, 91, .16); color: #f5c25b; box-shadow: inset 0 0 0 1px rgba(245, 194, 91, .35); }
.tb-h2 { font-size: 1.22rem; font-weight: 750; color: var(--tb-ink); margin: 2.2rem 0 .9rem; letter-spacing: -.015em; }
.tb-targets { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; align-items: stretch; }
.tb-targets > .tb-tpp { grid-column: 1 / -1; }
.tb-targets .tb-card { padding: 20px; }
.tb-target { display: flex; gap: 16px; align-items: center; }
.tb-target .tx b { display: block; font-size: 1.02rem; color: var(--tb-ink); }
.tb-target .tx span { color: var(--tb-text); font-size: .86rem; line-height: 1.4; display: block; margin-top: .2rem; }
.tb-tpp { display: flex; flex-direction: column; justify-content: center; gap: 6px; }
.tb-tpp b { color: var(--tb-ink); font-size: 1rem; } .tb-tpp span { color: var(--tb-text); font-size: .88rem; line-height: 1.45; }
.tb-p { color: var(--tb-text); line-height: 1.6; margin: .9rem 0 0; }
.tb-thr { display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; }
.tb-thr > div { position: relative; overflow: hidden; color: var(--i); border-radius: 18px; padding: 18px 18px 16px;
  background: linear-gradient(155deg, #fffefb, var(--t)); border: 1px solid color-mix(in srgb, var(--c) 28%, #ece4d3); box-shadow: var(--tb-e1); }
.tb-thr small { display: block; font-size: .76rem; font-weight: 750; letter-spacing: .1em; text-transform: uppercase; }
.tb-thr b { display: block; font-size: 1.9rem; font-weight: 850; margin: .2rem 0; letter-spacing: -.02em; }
.tb-stats { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: .8rem; }
.tb-stats > div { position: relative; border-radius: 16px; padding: 14px 16px; background: var(--tb-card); border: 1px solid var(--tb-line);
  box-shadow: var(--tb-e1); }
.tb-stats small { color: var(--tb-text); font-size: .82rem; }
.tb-stats b { display: block; font-size: 1.7rem; font-weight: 850; color: var(--tb-ink); margin-top: .2rem; font-variant-numeric: tabular-nums; }
.tb-stats .is-tb { color: #9c2f19; }
.tb-small { color: var(--tb-muted); font-size: .86rem; }
.tb-disc { color: var(--tb-ink); font-weight: 700; line-height: 1.55; margin: 0; }
.st-key-tb-info [data-testid="stExpander"] { border-radius: 16px; background: var(--tb-card); border: 1px solid var(--tb-line);
  box-shadow: var(--tb-e1); margin-bottom: .6rem; transition: box-shadow .3s var(--tb-ease), transform .3s var(--tb-ease); }
.st-key-tb-info [data-testid="stExpander"]:hover { box-shadow: var(--tb-e2); transform: translateY(-1px); }
.st-key-tb-info [data-testid="stExpander"] summary p { font-weight: 700; color: var(--tb-ink); }

/* ---------------------------------------------------------------- footer, responsive, reduced motion */
.tb-foot { border-top: 1px solid var(--tb-line); margin-top: 3rem; padding-top: 1.1rem; color: var(--tb-muted); font-size: .84rem; }
.tb-foot b { color: var(--tb-ink); font-weight: 650; }
.tb-foot .tb-scope { display: block; margin-top: .45rem; font-size: .78rem; line-height: 1.5; max-width: 980px; }
.st-key-tb-thr-ctl { margin-top: 1.1rem; }
@media (max-width: 1100px) {
  .tb-legend { grid-template-columns: 1fr 1fr; }
  .tb-proc { grid-template-columns: 1fr; }
}
@media (max-width: 900px) {
  [data-testid="stMainBlockContainer"] { padding: 2rem 1rem; }
  .tb-counts, .tb-stats { grid-template-columns: 1fr 1fr; }
  .tb-layer, .tb-thr, .tb-targets { grid-template-columns: 1fr; }
  .tb-page-h h1 { font-size: 2rem; }
  .tb-row, .tb-thead { --cols: 24px minmax(0, 1fr) auto 62px 12px !important; padding-left: 16px; padding-right: 16px; gap: 10px; }
  .tb-row .opt, .tb-thead .opt { display: none; }
  .tb-thead { white-space: nowrap; }
  .st-key-tb-card-list .tb-list-h { padding: 0 16px; }
  .st-key-tb-card-list [data-testid="stTextInput"] { padding: 0 16px; }
  .tb-trace li { grid-template-columns: 24px 1fr; } .tb-trace .s { grid-column: 2; }
  .st-key-tb-lung { min-height: 300px; }
  .st-key-tb-stage, .st-key-tb-stage-inv { min-height: 300px; padding: 14px; }
}
@media (max-width: 560px) {
  .st-key-tb-pager [data-testid="stHorizontalBlock"] { flex-flow: row wrap !important; gap: 8px !important; }
  .st-key-tb-pager [data-testid="stColumn"] { flex: 0 0 auto !important; width: auto !important; min-width: 0 !important; }
  .st-key-tb-pager [data-testid="stColumn"]:nth-child(2) { flex: 1 1 auto !important; }
  .st-key-tb-pager [data-testid="stColumn"]:last-child { flex: 1 1 100% !important; }
  .tb-pos { transform: none; }
  .tb-legend { grid-template-columns: 1fr; }
  .tb-counts { gap: 10px; } .tb-count { padding: 16px; } .tb-count .n { font-size: 2.1rem; }
  .tb-row .file .tb-thumb { display: none; }
  .tb-verdict .cat { font-size: 1.6rem; } .tb-verdict .top { flex-wrap: wrap; }
  .tb-figs { grid-template-columns: 1fr; }
  .tb-hud.tl { left: 44px; } .tb-hud.br { display: none; }
}
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { animation-duration: .01ms !important; animation-iteration-count: 1 !important;
    animation-delay: 0s !important; transition: none !important; }
}
</style>
"""
