"""P3-12: select 40 development cases for the Grad-CAM review, render overlays, build the review sheet.

The selection rule is pre-registered in docs/p3_gradcam_review.md section 1; this module implements it
literally. Selection uses only C12 + C01 (labels and decisions); heatmaps and boxes are produced only
afterwards, so they cannot influence which cases are shown.

    python -m p3_xai.review select    # -> artifacts/p3/review/selection.csv
    python -m p3_xai.review render    # -> artifacts/p3/review/R01_<id>.png ... + review_sheet.html
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import io
import json
import re
import sys
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image

from p3_det import decisions as dec
from p3_det.data.config import DataPaths
from .classifier_preprocessing import classifier_preprocessing

SEED = 20261009
PER_CELL = 10
CELLS = (("TP", 1, True), ("TN", 0, True), ("FN", 1, False), ("FP", 0, False))   # (name, tb_label, correct)
SPLIT = "development"
OUT_DIR = dec.REPO / "artifacts" / "p3" / "review"
C12_PATH = dec.REPO / "artifacts" / "p4" / "triage" / "triage_tbx11k_development_v1.parquet"
C10_PATH = dec.REPO / "artifacts" / "p3" / "det" / "detections_tbx11k_development_v1.json"
CAVEAT = ("Heatmaps are attention evidence, not a finding. Agreement with radiologist boxes is overlap with "
          "incomplete annotations, not proof of clinical correctness.")
SEL_FIELDS = ["review_no", "image_id", "cell", "correct", "tb_label", "true_category", "category_final",
              "category_pre_link", "link_fired", "p_tb_cal", "screen_positive", "filled_from"]


# --- selection -------------------------------------------------------------------------------------

def eligible(c12_rows: list[dict], c01: dict[str, dict]) -> list[dict]:
    out = []
    for r in c12_rows:
        if r.get("split") != SPLIT:
            raise ValueError(f"C12 row {r['image_id']} is from split {r.get('split')!r}; development only")
        lab = c01.get(r["image_id"])
        if not r["gate_pass"] or lab is None or int(lab["tb_label"]) not in (0, 1):
            continue
        tb = int(lab["tb_label"])
        out.append({**r, "tb_label": tb, "true_category": lab["category"],
                    "correct": bool(r["screen_positive"]) == (tb == 1)})
    return out


def select(rows: list[dict], seed: int = SEED, per_cell: int = PER_CELL) -> list[dict]:
    """The pre-registered rule: 4 cells x 10, sorted ids, one generator, same-group fill, shuffled order."""
    rng = np.random.default_rng(seed)
    pools = {name: sorted(r["image_id"] for r in rows if r["tb_label"] == tb and r["correct"] == ok)
             for name, tb, ok in CELLS}
    by_id = {r["image_id"]: r for r in rows}
    chosen: dict[str, list[str]] = {}
    for name, _, _ in CELLS:
        pool = pools[name]
        chosen[name] = [str(x) for x in rng.choice(pool, size=min(per_cell, len(pool)), replace=False)] if pool else []
    picks = []
    for name, _, ok in CELLS:
        picks += [(i, name, "") for i in chosen[name]]
    for name, _, ok in CELLS:                                  # shortfall: fill from the other cell of the group
        short = per_cell - len(chosen[name])
        if short > 0:
            other = next(n for n, _, o in CELLS if o == ok and n != name)
            left = [i for i in pools[other] if i not in chosen[other] and i not in {p[0] for p in picks}]
            extra = [str(x) for x in rng.choice(left, size=min(short, len(left)), replace=False)] if left else []
            picks += [(i, other, f"filled for {name}") for i in extra]
    order = rng.permutation(len(picks))
    out = []
    for k, j in enumerate(order, start=1):
        iid, cell, filled = picks[j]
        r = by_id[iid]
        out.append({"review_no": f"R{k:02d}", "image_id": iid, "cell": cell, "correct": r["correct"],
                    "tb_label": r["tb_label"], "true_category": r["true_category"],
                    "category_final": r["category_final"], "category_pre_link": r["category_pre_link"],
                    "link_fired": bool(r["link_fired"]), "p_tb_cal": float(r["p_tb_cal"]),
                    "screen_positive": bool(r["screen_positive"]), "filled_from": filled})
    return out


def load_c12(path: Path) -> list[dict]:
    import pyarrow.parquet as pq
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: P4's development C12 (or its mock via TB_MOCK=1) is needed")
    return pq.read_table(path).to_pylist()


def load_c01(paths: DataPaths) -> dict[str, dict]:
    with paths.open_splits() as f:
        return {r["image_id"]: r for r in csv.DictReader(f) if r["split"] == SPLIT}


def validate_development_c12(paths: DataPaths, c12: Path, *, source: str, commit: str, model_id: str) -> dict:
    """Prepare an aggregate C12 validation report for P4's approval."""
    import pyarrow.parquet as pq
    from pandas.api.types import is_bool_dtype
    from tbcore.validators import validate_c12_triage

    if paths.release is None:
        raise ValueError("C12 review requires a verified P1 release")
    if not source.strip() or not model_id.strip() or not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("C12 review requires a source, model ID and full source commit SHA")
    if c12.suffix != ".parquet" or set(pq.read_table(c12, columns=["split"])["split"].to_pylist()) != {SPLIT}:
        raise ValueError("C12 review requires a nonempty development-only Parquet table")
    digest = hashlib.sha256(c12.read_bytes()).hexdigest()
    table = validate_c12_triage(c12)
    if hashlib.sha256(c12.read_bytes()).hexdigest() != digest or set(table["split"]) != {SPLIT}:
        raise ValueError("C12 changed during validation")
    if table["image_id"].isna().any() or table["image_id"].duplicated().any():
        raise ValueError("C12 contains missing or duplicate image IDs")
    if set(table["model_id"]) != {model_id}:
        raise ValueError("C12 model ID differs from the proposed bundle")
    for field in ("gate_pass", "screen_positive"):
        if not is_bool_dtype(table[field]) or table[field].isna().any():
            raise ValueError(f"C12 {field} must be a non-null boolean")
    analysed = table[table["gate_pass"]]
    if not analysed["p_tb_cal"].between(0, 1).fillna(False).all():
        raise ValueError("C12 gate-passing cases must have calibrated probabilities in [0, 1]")
    c01 = load_c01(paths)
    if set(table["image_id"]) - c01.keys():
        raise ValueError("C12 contains IDs outside verified C01 development")
    cohort = eligible(table.to_dict("records"), c01)
    counts = {name: sum(r["tb_label"] == tb and r["correct"] == ok for r in cohort)
              for name, tb, ok in CELLS}
    return {
        "status": "awaiting_p4_review", "contract_validation": "pass", "split": SPLIT,
        "source": source, "source_commit": commit, "model_id": model_id,
        "c12_sha256": digest, "release_index_sha256": paths.release.sha256,
        "c01_sha256": paths.release.entry(paths.root, "c01")[1].lower(),
        "n_rows": len(table), "n_development_rows_in_release": len(c01), "eligible_by_cell": counts,
        "n_selectable": len(select(cohort)),
    }


def write_selection(sel: list[dict], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / "selection.csv"
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SEL_FIELDS)
        w.writeheader()
        w.writerows(sel)
    return p


def read_selection(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["correct"] = r["correct"] == "True"
        r["tb_label"] = int(r["tb_label"])
        r["p_tb_cal"] = float(r["p_tb_cal"])
    return rows


# --- rendering ---------------------------------------------------------------------------------------

def boxes_from_c10(path: Path) -> Callable[[str], list]:
    """Detector boxes above the C10 threshold for an image id (as CaseResult-style dicts)."""
    doc = json.loads(path.read_text())
    thr = doc["conf_threshold"]
    by_id = {im["image_id"]: im["boxes"] for im in doc["images"]}
    return lambda iid: [{"xyxy": b[:4], "score": b[4]} for b in by_id.get(iid, []) if b[4] >= thr]


def render(selection: list[dict], *, paths: DataPaths | None = None, out_dir: Path = OUT_DIR,
           decisions_dir: Path | None = None, heatmap_fn: Callable | None = None,
           boxes_fn: Callable | None = None, full_frame: bool = False,
           case_index: list[dict] | None = None) -> Path:
    """40 overlays (P3-11 renderer) + review_sheet.html. Defaults: R3 explain() for heatmaps; C10 boxes
    (or R3 detect() if the C10 development file does not exist)."""
    import pyarrow.parquet as pq

    from p3_det import api as det_api

    from . import api as xai_api
    paths = paths or DataPaths.default()
    margin, clahe = (None, False) if full_frame else classifier_preprocessing(decisions_dir)
    man = {r["image_id"]: r for r in pq.read_table(paths.manifest_source()).to_pylist()}
    roi = {}
    if not full_frame:
        roi = {r["image_id"]: r for r in pq.read_table(paths.parquet_source("c05", paths.lung_roi)).to_pylist()
               if abs(r["margin"] - margin) < 1e-6}
    heatmap_fn = heatmap_fn or xai_api.explain
    if boxes_fn is None and C10_PATH.exists():
        c10_boxes = boxes_from_c10(C10_PATH)
        boxes_fn = lambda img, crop, iid: c10_boxes(iid)  # noqa: E731
    if boxes_fn is None:
        if full_frame:
            boxes_fn = lambda img, crop, iid: []  # Pre-lock guide review can run before C10.
        else:
            boxes_fn = lambda img, crop, iid: det_api.detect(img, crop)
    out_dir.mkdir(parents=True, exist_ok=True)
    for r in selection:
        iid = r["image_id"]
        rel = Path(man[iid]["path_img512_clahe"] if clahe else man[iid]["path_img512"])
        raw = (rel if rel.is_absolute() else paths.root / rel).read_bytes()
        with Image.open(io.BytesIO(raw)) as source:
            img = np.asarray(source.convert("L"))
        crop = [0, 0, 512, 512]
        if not full_frame:
            ro = roi[iid]
            crop = [ro["crop_x0"], ro["crop_y0"], ro["crop_x1"], ro["crop_y1"]]
        r["overlay"] = f"{r['review_no']}_{iid}.png"
        overlay = out_dir / r["overlay"]
        xai_api.render_overlay_to(img, heatmap_fn(img, crop), boxes_fn(img, crop, iid),
                               out_path=overlay, case_id=iid)
        if case_index is not None:
            case_index.append({"review_no": r["review_no"], "image_id": iid, "cell": r["cell"],
                               "input_sha256": hashlib.sha256(raw).hexdigest(),
                               "overlay": overlay.name,
                               "output_sha256": hashlib.sha256(overlay.read_bytes()).hexdigest()})
    return write_sheet(selection, out_dir)


def package(paths: DataPaths, c12: Path, c10: Path, bundle: Path, out_dir: Path) -> Path:
    """Prepare the private 40-case packet from the reviewed development inputs."""
    from p3_det.c10 import validate_c10

    if paths.release is None:
        raise ValueError("Guide review requires a verified P1 release")
    if out_dir.exists():
        raise FileExistsError(out_dir)
    c12_digest = hashlib.sha256(c12.read_bytes()).hexdigest()
    eligible_rows = eligible(load_c12(c12), load_c01(paths))
    selection = select(eligible_rows)
    ids = {row["image_id"] for row in selection}
    if len(selection) != 40 or len(ids) != 40:
        raise ValueError(f"Guide review requires 40 distinct development cases, found {len(ids)}")
    if not c10.name.startswith("detections_tbx11k_development_"):
        raise ValueError("Guide review requires TBX11K development C10")
    validate_c10(c10)
    c10_bytes = c10.read_bytes()
    detections = json.loads(c10_bytes)
    by_id = {row["image_id"]: row["boxes"] for row in detections["images"]}
    if ids - by_id.keys():
        raise ValueError("Development C10 must cover all 40 selected cases")
    threshold = detections["conf_threshold"]
    from p2_cls.pipeline_v2 import load_bundle_v2
    from .regional import RegionalExplainer, TARGET

    explainer = RegionalExplainer(load_bundle_v2(bundle))
    if explainer.module.head.out_features != 5:
        raise ValueError("Guide review requires the five-seed regional classifier")
    if {row.get("model_id") for row in eligible_rows} != {explainer.module.model_id}:
        raise ValueError("Development C12 model ID must match the reviewed regional bundle")
    selection_path = write_selection(selection, out_dir)
    rows: list[dict] = []

    def case_boxes(image, crop, image_id):
        return [{"xyxy": box[:4], "score": box[4]} for box in by_id[image_id] if box[4] >= threshold]

    sheet = render(selection, paths=paths, out_dir=out_dir, heatmap_fn=lambda img, crop: explainer(img),
                   boxes_fn=case_boxes, full_frame=True, case_index=rows)
    index = {
        "status": "awaiting_guide_review", "split": SPLIT, "n": len(rows),
        "seed": SEED, "selection_rule": "docs/p3_gradcam_review.md#1-case-selection-rule",
        "release_index_sha256": paths.release.sha256, "c12_sha256": c12_digest,
        "c10_sha256": hashlib.sha256(c10_bytes).hexdigest(),
        "selection_sha256": hashlib.sha256(selection_path.read_bytes()).hexdigest(),
        "review_sheet_sha256": hashlib.sha256(sheet.read_bytes()).hexdigest(),
        "model_id": explainer.module.model_id, "detector_model_id": detections["model_id"],
        "detector_threshold": threshold, "target": TARGET, "gradcam_spec": explainer.spec.as_record(),
        "bundle_sha256": {name: hashlib.sha256((bundle / name).read_bytes()).hexdigest()
                          for name in ("bundle.json", "head.npz")},
        "cases": rows,
    }
    index_path = out_dir / "case_index.json"
    index_path.write_text(json.dumps(index, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return index_path


def _label(tb: int, category: str) -> str:
    return f"{'TB' if tb == 1 else 'non-TB'} ({category})"


def write_sheet(selection: list[dict], out_dir: Path) -> Path:
    e = html.escape
    cards = []
    for r in selection:
        pred = e(r["category_final"]) + (f" (link rule: {e(r['category_pre_link'])} &rarr; REFER)"
                                         if str(r.get("link_fired")) == "True" else "")
        cards.append(f"""
<section class="case">
  <h2>{e(r['review_no'])} &middot; case {e(r['image_id'])}</h2>
  <div class="row">
    <img src="{e(r['overlay'])}" alt="overlay {e(r['review_no'])}">
    <div class="facts">
      <table>
        <tr><th>True label</th><td>{e(_label(int(r['tb_label']), r['true_category']))}</td></tr>
        <tr><th>Predicted category</th><td>{pred}</td></tr>
        <tr><th>p_tb_cal</th><td>{float(r['p_tb_cal']):.3f}</td></tr>
        <tr><th>Decision</th><td>{'correct' if r['correct'] else 'incorrect'}</td></tr>
      </table>
      <p class="label">Guide's comment</p>
      <div class="comment"></div>
      <p class="label">Action</p>
      <div class="comment small"></div>
    </div>
  </div>
</section>""")
    doc = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Grad-CAM review sheet</title>
<style>
  body {{ font-family: system-ui, Arial, sans-serif; margin: 12mm; color: #111; }}
  header p, footer p {{ font-size: 10pt; }}
  .caveat {{ border: 2px solid #780000; padding: 6px 10px; font-weight: 600; }}
  .case {{ border-top: 1px solid #999; padding: 6mm 0; break-inside: avoid; page-break-inside: avoid; }}
  .case h2 {{ font-size: 13pt; margin: 0 0 3mm; }}
  .row {{ display: flex; gap: 6mm; }}
  .row img {{ width: 72mm; height: auto; border: 1px solid #ccc; }}
  .facts {{ flex: 1; font-size: 10.5pt; }}
  table {{ border-collapse: collapse; width: 100%; }}
  th {{ text-align: left; width: 38mm; padding: 1mm 2mm 1mm 0; }}
  td {{ padding: 1mm 0; }}
  .label {{ margin: 3mm 0 1mm; font-weight: 600; }}
  .comment {{ border: 1px solid #555; height: 32mm; }}
  .comment.small {{ height: 12mm; }}
  @media print {{ body {{ margin: 8mm; }} .case:nth-of-type(2n) {{ page-break-after: always; }} }}
</style></head><body>
<header>
  <h1>Grad-CAM review &middot; development cases</h1>
  <p class="caveat">{e(CAVEAT)}</p>
  <p>{len(selection)} cases, shuffled (selection rule: docs/p3_gradcam_review.md section 1, seed {SEED}).
     Date: ____________ &nbsp; Guide: ______________________</p>
</header>
{''.join(cards)}
<footer><p class="caveat">{e(CAVEAT)}</p></footer>
</body></html>
"""
    p = out_dir / "review_sheet.html"
    p.write_text(doc, encoding="utf-8")
    return p


def main(argv=None) -> int:
    import os
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["select", "render", "package", "validate-c12"])
    ap.add_argument("--regional-bundle", type=Path, help="Use the regional pre-fusion logit for guide review")
    ap.add_argument("--c12", type=Path, help="P4 development triage table for the reviewed model")
    ap.add_argument("--c10", type=Path, help="Approved development C10 for the guide packet")
    ap.add_argument("--out", type=Path, help="New private local directory for the guide packet")
    ap.add_argument("--source", help="C12 producer or export command for the validation report")
    ap.add_argument("--source-commit", help="Full Git SHA of the C12 producer")
    ap.add_argument("--model-id", help="Expected model ID for the proposed development C12")
    a = ap.parse_args(argv)
    if a.cmd == "validate-c12":
        if not all((a.c12, a.source, a.source_commit, a.model_id, a.out)):
            ap.error("validate-c12 requires --c12, --source, --source-commit, --model-id and --out")
        report = validate_development_c12(DataPaths.default(require_release=True), a.c12,
                                          source=a.source, commit=a.source_commit, model_id=a.model_id)
        with a.out.open("x", encoding="utf-8") as output:
            output.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(a.out)
        return 0
    if a.cmd == "package":
        if not all((a.regional_bundle, a.c12, a.c10, a.out)):
            ap.error("package requires --regional-bundle, --c12, --c10 and --out")
        print(package(DataPaths.default(require_release=True), a.c12, a.c10, a.regional_bundle, a.out))
        return 0
    paths = DataPaths.default(require_release=a.regional_bundle is not None)
    c12 = C12_PATH if os.environ.get("TB_MOCK") != "1" else \
        dec.REPO / "mock" / "artifacts" / "p4" / "triage" / "triage_tbx11k_development_v1.parquet"
    if a.cmd == "select":
        sel = select(eligible(load_c12(a.c12 or c12), load_c01(paths)))
        p = write_selection(sel, OUT_DIR)
        cells = {n: sum(r["cell"] == n for r in sel) for n, _, _ in CELLS}
        print(f"selected {len(sel)} cases {cells} -> {p}")
        return 0
    sel = read_selection(OUT_DIR / "selection.csv")
    if a.regional_bundle:
        from p2_cls.pipeline_v2 import load_bundle_v2
        from .regional import RegionalExplainer

        explainer = RegionalExplainer(load_bundle_v2(a.regional_bundle))
        sheet = render(sel, paths=paths, heatmap_fn=lambda image, crop: explainer(image), full_frame=True)
    else:
        sheet = render(sel, paths=paths)
    print(f"{len(sel)} overlays + {sheet}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
