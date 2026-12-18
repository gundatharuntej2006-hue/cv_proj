"""P1 dashboard view model: turns an R4 ``CaseResult`` (C14) into what the dashboard shows.

Pure functions with no Streamlit import, so they can be tested directly. The dashboard shows only what
the pipeline returned. It never recomputes probabilities, thresholds or the triage category, and the
operating thresholds are read-only (they come from the locked decisions, not from the user).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from PIL import ImageDraw

from tbcore.disclaimer import DISCLAIMER_TEXT
from tbcore.enums import CaseStatus
from tbcore.schemas import CaseResult

# Set to True only after P4 has reviewed the R4 providers behind run_case. Until then, the orchestrator
# can fill missing or failing classifier and detector steps with built-in placeholder values, so no
# result shown by the dashboard is valid for clinical or study use.
PROVIDERS_REVIEWED = False
NOT_REVIEWED_BANNER = ("R4 pipeline providers have not been reviewed (P4). Results shown here may come "
                       "from placeholder values and are not valid for clinical or study use.")

VERDICTS = {
    "TB": ("error", "TB: high priority for confirmatory testing"),
    "REFER": ("warning", "REFER: indeterminate, needs expert review"),
    "NOT_TB": ("success", "NOT TB: screened out"),
}


# Category colours (emerald / ivory theme): coral (TB), amber (Refer), natural green (Not TB), slate (no verdict).
# Always shown with a text label, so the category never depends on colour alone. Order = worklist
# priority. `color` marks dots, bars, rings and markers; text uses `ink` (>= 4.5:1 on white and on `tint`).
STATUS = {
    "TB": {"label": "TB", "icon": "▲", "color": "#e2583e", "ink": "#9c2f19", "tint": "#fde7df",
           "line": "#f7c3b3", "priority": 0, "key": "tb", "badge": "\U0001f534", "note": "High priority"},
    "REFER": {"label": "Refer", "icon": "◆", "color": "#e0a21b", "ink": "#7a4a05", "tint": "#fcf0d0",
              "line": "#f3d88f", "priority": 1, "key": "refer", "badge": "\U0001f7e1",
              "note": "Needs expert review"},
    "NOT_TB": {"label": "Not TB", "icon": "●", "color": "#3f9d5a", "ink": "#1f5f33", "tint": "#e1f1e3",
               "line": "#b5dcbd", "priority": 2, "key": "nottb", "badge": "\U0001f7e2", "note": "Screened out"},
}
NOT_ANALYSED = {"label": "Not analysed", "icon": "○", "color": "#7b8494", "ink": "#3f4655", "tint": "#eceef0",
                "line": "#d6dae1", "priority": 3, "key": "none", "badge": "⚪", "note": "Score only, rejected or unreadable"}
STATUS_LABELS = {"UNREADABLE": "Unreadable", "REJECTED_GATE": "Rejected by gate", "ANALYSED": "Analysed"}


@dataclass
class CaseView:
    case_id: str
    status: str
    level: str                      # "error" | "warning" | "success" | "info"
    headline: str
    details: list[str] = field(default_factory=list)
    boxes: list[dict[str, object]] = field(default_factory=list)
    overlay_path: str | None = None
    heatmap_path: str | None = None     # explanation heatmap as returned (image or .npy array)
    provenance: dict[str, str] = field(default_factory=dict)
    timing_ms: dict[str, int] = field(default_factory=dict)
    disclaimer: str = DISCLAIMER_TEXT
    category: str | None = None         # "TB" | "REFER" | "NOT_TB" when the pipeline returned one
    probability: float | None = None    # calibrated TB probability, as returned
    thresholds: tuple[float, float] | None = None
    n_lesions: int | None = None
    stages: list[dict[str, str]] = field(default_factory=list)
    score: float | None = None          # classifier score as returned, NOT calibrated: only when R4 returns no
                                        # triage block (D22/D23 not locked); never used for a category
    result: dict | None = field(default=None, repr=False)  # the C14 CaseResult as returned (JSON form), kept
                                        # only so an operating-point override can be logged (P1-14); never edited

    @property
    def style(self) -> dict[str, object]:
        return STATUS.get(self.category or "", NOT_ANALYSED)


def _provenance(result: CaseResult) -> dict[str, str]:
    v = result.versions
    return {"model_version": v.model_version, "split_version": v.split_version,
            "decisions_hash": v.decisions_hash, "git_sha": v.git_sha,
            "schema_version": result.schema_version}


STAGE_STATES = ("ok", "warn", "fail", "skipped", "missing")


PROVIDER_HEADLINE = "Not analysed: a pipeline component is unavailable"
SCORE_ONLY_HEADLINE = "TB score only: no triage category until the thresholds are locked"
THRESHOLDS_NOT_LOCKED = ("No TB / Refer / Not TB category: the temperature and triage thresholds "
                         "(decisions D22, D23) are not locked yet")


def _stopped_by_provider(result: CaseResult) -> bool:
    """True when R4 stopped because a model provider is missing, not because of the image.

    R4 (main, since PR #9) fails closed: with no R1 provider it returns UNREADABLE with an
    ``input.error`` naming the provider ("... R1 standardisation provider is not configured"), and with an
    unavailable R2 gate or classifier it returns REJECTED_GATE with ``input.error`` set and no gate
    block. A gate block that itself fails still counts as a real gate rejection.
    """
    error = (result.input.error or "").lower()
    if result.status == CaseStatus.UNREADABLE:
        return "provider" in error
    gate = result.gate
    gate_rejected = gate is not None and (not gate.quality_pass or not gate.gate_pass)
    return result.status == CaseStatus.REJECTED_GATE and bool(error) and not gate_rejected


def pipeline_stages(result: CaseResult) -> list[dict[str, str]]:
    """What each R4 stage returned for this case, read only from the CaseResult blocks.

    States: ok (block returned), warn (returned with a fallback or an unrecognised value), fail (the
    stage stopped the case), skipped (not reached because an earlier stage stopped the case) and
    missing (the case continued but this block was not returned).
    """
    def stage(name, state, note=""):
        return {"name": name, "state": state, "note": note}

    unreadable = result.status == CaseStatus.UNREADABLE
    rejected = result.status == CaseStatus.REJECTED_GATE
    out = [stage("Read input", "fail", result.input.error or "could not be read") if unreadable
           else stage("Read input", "ok", result.input.format.upper())]
    if unreadable:
        gate = stage("Quality and OOD gate", "skipped")
    elif _stopped_by_provider(result):
        # R4 names the provider in input.error ("R2 quality/OOD gate ..." or "R2 classifier ...").
        error = str(result.input.error)
        if "gate" in error.lower():
            return out + [stage("Quality and OOD gate", "fail", error),
                          *(stage(name, "skipped") for name in ("Lung crop", "Classifier", "Detector", "Triage"))]
        gate_ok = result.gate is not None
        return out + [stage("Quality and OOD gate", "ok" if gate_ok else "missing", "passed" if gate_ok
                            else "not reported"),
                      stage("Lung crop", "missing", "not reported"),
                      stage("Classifier", "fail", error),
                      stage("Detector", "skipped"), stage("Triage", "skipped")]
    elif rejected:
        reasons = list(result.gate.quality_reasons) if result.gate is not None else []
        if result.gate is not None and not result.gate.gate_pass and result.gate.ood_score is not None:
            reasons.append(f"OOD {result.gate.ood_score:.3f} > {result.gate.ood_threshold:.3f}")
        gate = stage("Quality and OOD gate", "fail", "; ".join(reasons) or "rejected")
    elif result.gate is None:
        gate = stage("Quality and OOD gate", "missing", "not reported")
    else:
        gate = stage("Quality and OOD gate", "ok", "passed")
    out.append(gate)

    later = [("Lung crop", result.segmentation), ("Classifier", result.classifier),
             ("Detector", result.detector), ("Triage", result.triage)]
    if unreadable or rejected:
        return out + [stage(name, "skipped") for name, _ in later]
    for name, block in later:
        if block is None:
            out.append(stage(name, "missing", {"Detector": "not available",
                                               "Triage": "thresholds not locked"}.get(name, "not reported")))
        elif name == "Lung crop":
            out.append(stage(name, "warn", "fell back to the full image") if block.fallback_full
                       else stage(name, "ok", "lung box"))
        elif name == "Classifier":
            out.append(stage(name, "ok", f"{block.p_tb_raw * 100:.1f}% score, not calibrated"
                             if result.triage is None else f"{block.p_tb_cal * 100:.1f}% calibrated"))
        elif name == "Detector":
            out.append(stage(name, "ok", f"{block.n_lesions} lesion(s)"))
        else:
            label = STATUS[block.category_final]["label"] if block.category_final in STATUS else None
            out.append(stage(name, "ok", str(label)) if label
                       else stage(name, "warn", f"unrecognised {block.category_final!r}"))
    return out


def locked_thresholds(views: list[CaseView]) -> tuple[float, float] | None:
    """The operating thresholds as returned by the pipeline (first analysed case), or None if none yet."""
    return next((v.thresholds for v in views if v.thresholds is not None), None)


def _detector(result: CaseResult) -> tuple[list[str], list[dict[str, object]], int | None]:
    """Detector line, boxes and lesion count as returned by R3, or nothing if no detector block.

    Read the same way whether or not there is a triage block: the detector runs before triage, so its
    boxes are shown in score-only mode too (D22/D23 not locked).
    """
    d = result.detector
    if d is None:
        return [], [], None
    line = f"Detector {d.model_id}: {d.n_lesions} lesion(s) at confidence >= {d.conf_threshold:.3f}"
    boxes = [{"xyxy": list(b.xyxy), "score": round(float(b.score), 3)} for b in d.boxes]
    return [line], boxes, d.n_lesions


BOX_FRAME = 512          # D24: detector boxes are xyxy in the full 512 x 512 standardised image
BOX_COLOUR = (0, 220, 255)  # cyan, as in P3's own box drawing


def draw_boxes(image, boxes: list[dict[str, object]]):
    """The upload with the returned detector boxes drawn on it, as an RGB ``PIL.Image``.

    D24 fixes the box frame: the full image (no lung crop) resized to 512 x 512, which is what
    ``p1_data.ingest.standardise`` does without keeping the aspect ratio. A box therefore maps back to the
    upload by scaling x by width/512 and y by height/512. Boxes are clipped to the image; each is labelled
    with its detector score. Nothing is drawn that the detector did not return.
    """
    out = image.convert("RGB")
    w, h = out.size
    sx, sy = w / BOX_FRAME, h / BOX_FRAME
    width = max(2, round(min(w, h) / 256))
    draw = ImageDraw.Draw(out)
    for b in boxes:
        x1, y1, x2, y2 = (float(c) for c in b["xyxy"])
        x1, x2 = sorted((min(max(x1 * sx, 0), w - 1), min(max(x2 * sx, 0), w - 1)))
        y1, y2 = sorted((min(max(y1 * sy, 0), h - 1), min(max(y2 * sy, 0), h - 1)))
        draw.rectangle((x1, y1, x2, y2), outline=BOX_COLOUR, width=width)
        draw.text((x1 + width, max(0, y1 - 12 * width)), f"{float(b['score']):.2f}", fill=BOX_COLOUR,
                  font_size=11 * width)
    return out


def summarise(result: CaseResult) -> CaseView:
    """Build the dashboard view of one case. Never raises on a well-formed CaseResult."""
    base = dict(case_id=result.case_id, status=result.status.value, provenance=_provenance(result),
                timing_ms=result.timing_ms.model_dump(), disclaimer=result.disclaimer or DISCLAIMER_TEXT,
                stages=pipeline_stages(result), result=result.model_dump(mode="json"))

    if _stopped_by_provider(result):
        return CaseView(level="info", headline=PROVIDER_HEADLINE,
                        details=[f"Reason: {result.input.error}",
                                 "The image was not judged; no triage verdict was produced."], **base)

    if result.status == CaseStatus.UNREADABLE:
        reason = result.input.error or "the file could not be read"
        return CaseView(level="info", headline="Unreadable input: no analysis was run",
                        details=[f"Reason: {reason}"], **base)

    if result.status == CaseStatus.REJECTED_GATE:
        details = []
        if result.gate is not None:
            details += [f"Quality: {r}" for r in result.gate.quality_reasons]
            if not result.gate.gate_pass and result.gate.ood_score is not None:
                details.append(f"Out-of-distribution score {result.gate.ood_score:.3f} "
                               f"(threshold {result.gate.ood_threshold:.3f})")
            if result.gate.view:
                details.append(f"View: {result.gate.view}")
        return CaseView(level="info", headline="Rejected by the input gate: no triage verdict",
                        details=details or ["The gate rejected this image."], **base)

    triage = result.triage
    if triage is None:
        # R4 returns no triage block while the temperature and triage thresholds (D22, D23) are not
        # locked: the classifier score is shown as returned, uncalibrated, with no category.
        details = [THRESHOLDS_NOT_LOCKED]
        if result.classifier is not None:
            c = result.classifier
            details.insert(0, f"TB score (model output, not calibrated): {c.p_tb_raw * 100:.1f}% "
                              f"(model {c.model_id})")
        det_lines, boxes, n_lesions = _detector(result)
        return CaseView(level="info", headline=SCORE_ONLY_HEADLINE, details=details + det_lines, boxes=boxes,
                        n_lesions=n_lesions,
                        score=result.classifier.p_tb_raw if result.classifier is not None else None, **base)
    known = triage.category_final in VERDICTS
    level, headline = VERDICTS.get(triage.category_final,
                                   ("info", f"Unrecognised category {triage.category_final!r}"))
    details = []
    if result.classifier is not None:
        c = result.classifier
        details.append(f"Calibrated TB probability: {c.p_tb_cal * 100:.1f}% (model {c.model_id})")
    details.append(f"Operating thresholds (locked, read-only): lower {triage.t_lower:.2f}, "
                   f"upper {triage.t_upper:.2f}; operating point {triage.operating_point}")
    if triage.link_fired:
        details.append(f"Lesion link rule changed the category from {triage.category_pre_link} "
                       f"to {triage.category_final}")
    if result.segmentation is not None and result.segmentation.fallback_full:
        details.append("Lung crop fell back to the full image")
    det_lines, boxes, n_lesions = _detector(result)
    details += det_lines
    overlay = result.explainability.overlay_path if result.explainability is not None else None
    heatmap = result.explainability.heatmap_path if result.explainability is not None else None
    return CaseView(level=level, headline=headline, details=details, boxes=boxes, overlay_path=overlay,
                    heatmap_path=heatmap,
                    category=triage.category_final if known else None,
                    probability=result.classifier.p_tb_cal if result.classifier is not None else None,
                    thresholds=(triage.t_lower, triage.t_upper),
                    n_lesions=n_lesions, **base)


def result_label(v: CaseView) -> str:
    """Short text for the worklist: the category if there is one, otherwise why there is none."""
    if v.category is not None:
        return f"{v.style['badge']} {v.style['label']}"
    if v.status == "ANALYSED":
        return f"{NOT_ANALYSED['badge']} {'Score only' if v.score is not None else 'No verdict'}"
    if v.headline == PROVIDER_HEADLINE:
        return f"{NOT_ANALYSED['badge']} Not analysed"
    return f"{NOT_ANALYSED['badge']} {STATUS_LABELS.get(v.status, v.status)}"


def worklist(cases: list[tuple[str, CaseView]]) -> list[dict[str, object]]:
    """Rows for the worklist, most urgent first: TB, Refer, Not TB, then cases with no verdict.
    Within a group, higher calibrated probability first; ties keep upload order."""
    order = sorted(range(len(cases)), key=lambda i: (cases[i][1].style["priority"],
                                                       -(cases[i][1].probability or 0.0), i))
    rows = []
    for rank, i in enumerate(order, start=1):
        name, v = cases[i]
        rows.append({"#": rank, "File": name, "Result": result_label(v), "TB probability": v.probability,
                     "Score (not calibrated)": v.score,
                     "Lesions": v.n_lesions, "Time (ms)": v.timing_ms.get("total"), "key": i})
    return rows


def counts(views: list[CaseView]) -> dict[str, int]:
    """Number of cases per category, plus the cases without a verdict."""
    out = {k: 0 for k in STATUS} | {"NONE": 0}
    for v in views:
        out[v.category if v.category in STATUS else "NONE"] += 1
    return out


# ---------------------------------------------------------------------------- P1-14 operating point viewer
# The locked operating point comes only from the D23 record; the calibration-split sensitivity/specificity
# only from C13 (P4). A what-if category is computed with R4's own rule (p4_stats.triage.triage_case) and is
# never written back into a stored result; logging an override writes a *copy* with
# operating_point="user_override" through R3 log_case (C15).

REPO = Path(__file__).resolve().parents[2]
D23_RECORD = "decisions/p4_triage_thresholds.json"
C13_DEFAULT = "artifacts/p4/triage/operating_curve_calibration_v1.parquet"
NOT_LOCKED_NOTE = ("D23 (triage thresholds) is not locked yet, so there is no operating point to show. "
                   "This page fills in once P4 locks D23.")
CURVE_NOTE = ("Calibration split, classifier only: the detector link rule is not applied, so these figures are "
              "not the full-system sensitivity and specificity.")


@dataclass(frozen=True)
class OperatingPoint:
    t_lower: float
    t_upper: float
    curve_path: str            # C13 path, relative to the repo root


def locked_operating_point(root: str | Path = REPO) -> OperatingPoint | None:
    """D23 thresholds if the record is locked and both values are set, otherwise None."""
    path = Path(root) / D23_RECORD
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    value = record.get("value") or {}
    lo, hi = value.get("t_lower"), value.get("t_upper")
    if record.get("locked") is not True or lo is None or hi is None:
        return None
    curve = next((str(e) for e in record.get("evidence", [])
                  if str(e).endswith(".parquet") and "curve" in Path(str(e)).name), C13_DEFAULT)
    return OperatingPoint(float(lo), float(hi), str(curve))


def load_curve(op: OperatingPoint, root: str | Path = REPO):
    """The C13 operating curve named by D23, validated, or None if the file is not there yet."""
    from tbcore.validators import ContractValidationError, validate_c13_operating_curve

    try:
        curve = validate_c13_operating_curve(Path(root) / op.curve_path)
    except ContractValidationError:
        return None
    return curve.sort_values("t_lower").reset_index(drop=True)


def curve_at(curve, t_lower: float) -> dict[str, float | int]:
    """The C13 row nearest to ``t_lower`` (the grid step is 0.01; the locked value is an exact row)."""
    row = curve.iloc[int((curve["t_lower"] - t_lower).abs().to_numpy().argmin())]
    return {"t_lower": float(row["t_lower"]), "sensitivity": float(row["sensitivity"]),
            "specificity": float(row["specificity"]), "refer_rate": float(row["refer_rate"]),
            "tb_rate": float(row["tb_rate"]), "n_tb": int(row["n_tb"]), "n_non_tb": int(row["n_non_tb"])}


def what_if(v: CaseView, t_lower: float, t_upper: float) -> str | None:
    """The category this case would get at ``t_lower`` under R4's rule, or None if it has no
    calibrated probability (no triage block, rejected or unreadable). Never stored."""
    if v.category is None or v.probability is None:
        return None
    from p4_stats.triage import triage_case
    return str(triage_case(v.probability, v.n_lesions or 0, t_lower, t_upper)["category_final"])


def override_record(v: CaseView, t_lower: float, t_upper: float) -> dict:
    """A copy of the case's CaseResult with the what-if triage and operating_point="user_override", for
    R3 log_case. The stored result (``v.result``) is not changed."""
    if v.result is None or what_if(v, t_lower, t_upper) is None:
        raise ValueError("only a case with a triage category can carry an override")
    from p4_stats.triage import triage_case
    copy = json.loads(json.dumps(v.result))
    tr = triage_case(v.probability, v.n_lesions or 0, t_lower, t_upper)
    copy["triage"] = {**copy["triage"], "t_lower": float(t_lower), "t_upper": float(t_upper),
                      "category_pre_link": tr["category_pre_link"], "link_fired": bool(tr["link_fired"]),
                      "category_final": tr["category_final"], "screen_positive": bool(tr["screen_positive"]),
                      "operating_point": "user_override"}
    return copy
