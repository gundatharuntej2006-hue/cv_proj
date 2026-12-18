"""Fit temperature scaling on development (D22), conformal thresholds on calibration (D23), export C12/C13.

CLI (run from the repository root with PYTHONPATH=src)::

    py -3 -m p4_stats.fit_triage temperature --c08 <C08 scores> --c01 <C01 v1 csv>
    py -3 -m p4_stats.fit_triage thresholds  --c08 <C08 scores> --c01 <C01 v1 csv> \
        --temperature-fit artifacts/p4/calibration/dev_temperature_fit.json

C08 has no label column: labels come from C01 ``tb_label``, joined by ``image_id``. Each
command reads only its own split (D22: development, D23: calibration) and refuses a C08 file
that holds sealed-split rows. It writes the evidence files the decision record cites, with
their SHA-256, and a DRAFT proposal next to them. It never edits ``decisions/`` and never
sets lock, reviewer or guide fields: review and locking are separate human steps.
"""

import argparse
import json
import sys
from datetime import datetime, timezone
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal
from pathlib import Path
from typing import Optional, Tuple
import numpy as np
import pandas as pd

from tbcore.hashing import file_sha256
from tbcore.paths import get_decisions_dir, get_repo_root, resolve_path
from tbcore.validators import validate_c01_splits, validate_c08_scores
from tbcore.version import get_full_git_sha
from p4_stats.conformal import compute_conformal_lower_threshold
from p4_stats.metrics import compute_ece, reliability_diagram_data
from p4_stats.temperature import TemperatureScaler
from p4_stats.thresholds import compute_precision_upper_threshold
from p4_stats.triage import generate_operating_curve, triage_case

DEV, CAL = "development", "calibration"
SEALED_SPLITS = {"internal_test", "challenge_test", "external_test"}
DECISION_FILES = {"D22": "p4_temperature.json", "D23": "p4_triage_thresholds.json"}
REVIEW_PENDING = "reviewed_by: pending"


def _require_split(df: pd.DataFrame, split: str) -> None:
    if "split" not in df.columns:
        raise ValueError(f"scores need a 'split' column; only {split} rows may be used")
    other = int((df["split"].astype(str) != split).sum())
    if other:
        raise ValueError(f"{other} row(s) are not {split}; refusing to fit on other splits")
    if len(df) == 0:
        raise ValueError(f"no {split} rows to fit on")


def _labels(df: pd.DataFrame) -> np.ndarray:
    y = df["tb_label"] if "tb_label" in df.columns else df["y"]
    if y.isna().any() or not set(pd.unique(y)) <= {0, 1}:
        raise ValueError("labels must be 0/1 with no missing values")
    return y.to_numpy().astype(int)


def _raw_scores(df: pd.DataFrame) -> Tuple[np.ndarray, bool]:
    has_logits = "logit_tb" in df.columns
    scores = df["logit_tb" if has_logits else "p_tb_raw"].to_numpy(dtype=float)
    if not np.all(np.isfinite(scores)):
        raise ValueError("scores must be finite")
    return scores, has_logits


def draft_record(decision_id: str, value: dict, evidence: list, data_used: list,
                 dec_dir: Optional[Path] = None) -> dict:
    """An unlocked, unreviewed proposal. Pre-registration fields are copied from the existing
    decision file (never invented); lock, reviewer and guide fields stay empty."""
    path = (dec_dir or get_decisions_dir()) / DECISION_FILES[decision_id]
    template = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    return {
        "decision_id": decision_id,
        "owner": "p4",
        "title": template.get("title"),
        "criterion_preregistered": template.get("criterion_preregistered"),
        "preregistered_at": template.get("preregistered_at"),
        "candidates": template.get("candidates"),
        "value": value,
        "evidence": evidence,
        "data_used": data_used,
        "reviewed_by": None,
        "review_status": REVIEW_PENDING,
        "guide_ack": False,
        "locked": False,
        "locked_at": None,
        "git_sha": None,
    }


def fit_temperature_on_dev(dev_scores_df: pd.DataFrame) -> Tuple[float, dict]:
    """
    Fits optimal temperature T on development split to minimize NLL.
    """
    _require_split(dev_scores_df, DEV)
    scaler = TemperatureScaler()
    raw, has_logits = _raw_scores(dev_scores_df)
    t_fitted = scaler.fit_binary(raw, _labels(dev_scores_df), is_prob=not has_logits)

    d22_record = draft_record(
        "D22", {"temperature": round(float(t_fitted), 4)},
        ["artifacts/p4/calibration/dev_temperature_fit.json",
         "artifacts/p4/calibration/reliability_dev.csv"], [DEV])
    return float(t_fitted), d22_record


def _floor4(x: float) -> float:
    return float(Decimal(repr(float(x))).quantize(Decimal("0.0001"), rounding=ROUND_FLOOR))


def _ceil4(x: float) -> float:
    return float(Decimal(repr(float(x))).quantize(Decimal("0.0001"), rounding=ROUND_CEILING))


def _above4(x: float) -> float:
    """The smallest 4-decimal value strictly above ``x``."""
    up = _ceil4(x)
    return up if up > x else float(Decimal(repr(up)) + Decimal("0.0001"))


UNATTAINABLE_UPPER = 1.01      # p4_stats.thresholds: TB category empty, all screen-positives to REFER


def _recorded_upper(probs: np.ndarray, labels: np.ndarray, t_upper: float, target_precision: float,
                    min_count: int) -> float:
    """The 4-decimal t_upper to record: the lowest value >= ceil(t_upper) at which the calibration
    cases still meet ``target_precision`` with at least ``min_count`` cases (P4-07: lowest qualifying
    threshold), or 1.01 (unattainable) if none does. Ceiling alone can drop a case."""
    if t_upper >= UNATTAINABLE_UPPER:
        return UNATTAINABLE_UPPER
    start = _ceil4(t_upper)
    for t in sorted({start, *(_above4(p) for p in probs if p >= start)}):
        if t > 1.0:
            break
        upper = probs >= t
        if upper.sum() >= min_count and labels[upper].mean() >= target_precision:
            return t
    return UNATTAINABLE_UPPER


def fit_thresholds_on_calibration(
    cal_scores_df: pd.DataFrame,
    temperature: float,
    alpha: float = 0.10,
    target_precision: float = 0.80,
    min_upper_count: int = 10,
) -> Tuple[float, float, dict]:
    """
    Fits conformal lower threshold and precision upper threshold on calibration split.

    The recorded values are rounded outward to 4 decimals (t_lower floored, t_upper ceiled), so
    no TB case at or above the fitted t_lower falls below the recorded one. Ceiling t_upper can drop
    a case, so the recorded t_upper is re-checked against ``target_precision`` and ``min_upper_count``
    and stepped up to the lowest 4-decimal value that meets both (1.01 if none does). The returned
    values are the recorded ones, and the evidence is computed at them.
    """
    _require_split(cal_scores_df, CAL)
    scaler = TemperatureScaler(temperature=temperature)
    raw, has_logits = _raw_scores(cal_scores_df)
    cal_probs = scaler.calibrate(raw, is_prob=not has_logits)
    tb_labels = _labels(cal_scores_df)

    tb_scores_cal = cal_probs[tb_labels == 1]
    t_lower = compute_conformal_lower_threshold(tb_scores_cal, alpha=alpha)
    t_upper, prec = compute_precision_upper_threshold(
        cal_probs, tb_labels, t_lower, target_precision=target_precision,
        min_count=min_upper_count,
    )

    d23_record = draft_record(
        "D23",
        {
            "t_lower": _floor4(t_lower),
            "t_upper": _recorded_upper(cal_probs, tb_labels, t_upper, target_precision, min_upper_count),
            "alpha": alpha,
            "target_precision": target_precision,
            "min_upper_count": min_upper_count,
        },
        ["artifacts/p4/triage/operating_curve_calibration_v1.parquet",
         "artifacts/p4/triage/calibration_split_metrics.json"], [CAL])

    return d23_record["value"]["t_lower"], d23_record["value"]["t_upper"], d23_record


def build_triage_table(
    df_scores: pd.DataFrame,
    split_name: str,
    temperature: float,
    t_lower: float,
    t_upper: float,
    df_det: Optional[pd.DataFrame] = None
) -> pd.DataFrame:
    """
    Constructs C12 triage table for a given split.
    """
    scaler = TemperatureScaler(temperature=temperature)
    df = df_scores.copy()
    has_logits = "logit_tb" in df.columns
    raw_scores = df["logit_tb" if has_logits else "p_tb_raw"].to_numpy()
    cal_probs = scaler.calibrate(raw_scores, is_prob=not has_logits)

    rows = []
    for pos, (_, row) in enumerate(df.iterrows()):
        img_id = str(row["image_id"])
        p_cal = float(cal_probs[pos])
        n_les = int(row.get("n_lesions", 0))
        if df_det is not None and img_id in df_det.index:
            n_les = int(df_det.loc[img_id, "n_lesions_above_thr"])

        tr = triage_case(p_cal, n_les, t_lower, t_upper)

        rows.append({
            "image_id": img_id,
            "split": split_name,
            "model_id": str(row.get("model_id", "radino_crop_m0.10_clahe0_bin")),
            "p_tb_cal": p_cal,
            "temperature": temperature,
            "t_lower": t_lower,
            "t_upper": t_upper,
            "category_pre_link": tr["category_pre_link"],
            "link_fired": tr["link_fired"],
            "category_final": tr["category_final"],
            "screen_positive": tr["screen_positive"],
            "gate_pass": bool(row.get("gate_pass", True)),
            "sanity_pass": bool(row.get("sanity_pass", True)),
            "n_lesions": n_les,
        })

    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- CLI helpers
def load_split_scores(c08_path: Path, c01_path: Path, split: str,
                      model_id: Optional[str] = None) -> pd.DataFrame:
    """C08 rows of one split and one model, with C01 tb_label joined by image_id.

    Errors give counts only, never image IDs.
    """
    c08 = validate_c08_scores(c08_path)
    sealed = int(c08["split"].astype(str).isin(SEALED_SPLITS).sum())
    if sealed:
        raise ValueError(f"C08 file holds {sealed} sealed-split row(s); fitting tools must "
                         "not read sealed scores. Provide a file without them.")
    rows = c08[c08["split"].astype(str) == split]
    available = sorted(rows["model_id"].astype(str).unique())
    if model_id is not None:
        rows = rows[rows["model_id"].astype(str) == model_id]
    else:
        rows = rows[rows["is_primary"].astype(bool)]
    models = sorted(rows["model_id"].astype(str).unique())
    if len(models) != 1:
        why = (f"no {split} row has model_id {model_id!r}" if model_id is not None else
               f"{len(models)} model(s) marked is_primary (C08 marks none before D11 picks the primary)")
        raise ValueError(f"expected exactly one model in the {split} rows, found {len(models)}: {why}; "
                         f"pass --model-id with one of: {', '.join(available) or '(no rows)'}")
    if rows["image_id"].duplicated().any():
        raise ValueError(f"{int(rows['image_id'].duplicated().sum())} duplicate image_id row(s)")
    rows = rows.drop(columns=[c for c in ("tb_label", "y") if c in rows.columns])

    c01 = validate_c01_splits(c01_path)[["image_id", "split", "tb_label"]]
    joined = rows.merge(c01.rename(columns={"split": "c01_split"}), on="image_id",
                        how="left", validate="one_to_one")
    missing = int(joined["c01_split"].isna().sum())
    if missing:
        raise ValueError(f"{missing} scored image(s) are not in the C01 file")
    moved = int((joined["c01_split"].astype(str) != split).sum())
    if moved:
        raise ValueError(f"{moved} image(s) have a different split in C01 than in C08")
    return joined.drop(columns=["c01_split"])


def _ref(path: Path) -> str:
    path = path.resolve()
    root = get_repo_root().resolve()
    return path.relative_to(root).as_posix() if path.is_relative_to(root) else path.as_posix()


def _input(path: Path) -> dict:
    return {"path": _ref(Path(path)), "sha256": file_sha256(path)}


def _refuse_existing(paths) -> None:
    existing = [p for p in paths if p.exists()]
    if existing:
        raise FileExistsError(f"refusing to overwrite evidence: {', '.join(map(str, existing))}")


def _write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _write_proposal(out_dir: Path, name: str, record: dict, evidence_paths) -> Path:
    record = dict(record)
    record["evidence"] = [_ref(p) for p in evidence_paths]
    record["evidence_sha256"] = {_ref(p): file_sha256(p) for p in evidence_paths}
    record["status"] = ("DRAFT proposal generated by p4_stats.fit_triage; copy into decisions/ "
                        "only through review. Not locked, not reviewed.")
    path = out_dir / name
    _write_json(path, record)
    return path


def _nll(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def run_temperature(c08: Path, c01: Path, out_dir: Path, model_id: Optional[str] = None) -> dict:
    df = load_split_scores(c08, c01, DEV, model_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    fit_path, rel_path = out_dir / "dev_temperature_fit.json", out_dir / "reliability_dev.csv"
    proposal = out_dir / "d22_proposal_DRAFT.json"
    _refuse_existing([fit_path, rel_path, proposal])

    t, record = fit_temperature_on_dev(df)
    raw, has_logits = _raw_scores(df)
    y = _labels(df)
    t_proposed = record["value"]["temperature"]
    p_raw = TemperatureScaler(1.0).calibrate(raw, is_prob=not has_logits)
    p_cal = TemperatureScaler(t_proposed).calibrate(raw, is_prob=not has_logits)
    pd.DataFrame(reliability_diagram_data(y, p_cal)).to_csv(rel_path, index=False, lineterminator="\n")
    _write_json(fit_path, {
        "decision_id": "D22", "split": DEV, "model_id": str(df["model_id"].iloc[0]),
        "score_column": "logit_tb" if has_logits else "p_tb_raw",
        "n": int(len(y)), "n_tb": int(y.sum()),
        "temperature": t_proposed, "temperature_unrounded": t,
        "nll_uncalibrated": _nll(y, p_raw), "nll_calibrated": _nll(y, p_cal),
        "ece_binning": "10 equal-width bins (p4_stats.metrics.compute_ece)",
        "ece_uncalibrated": compute_ece(y, p_raw), "ece_calibrated": compute_ece(y, p_cal),
        "inputs": {"c08": _input(c08), "c01": _input(c01)},
        "code_git_sha": get_full_git_sha(),
        "created_at": datetime.now(timezone.utc).isoformat(),
    })
    proposal = _write_proposal(out_dir, proposal.name, record, [fit_path, rel_path])
    return {"temperature": t_proposed, "proposal": str(proposal)}


def run_thresholds(c08: Path, c01: Path, temperature_fit: Path, out_dir: Path,
                   model_id: Optional[str] = None, alpha: float = 0.10,
                   target_precision: float = 0.80, min_upper_count: int = 10) -> dict:
    fit = json.loads(Path(temperature_fit).read_text(encoding="utf-8"))
    if fit.get("decision_id") != "D22" or fit.get("split") != DEV:
        raise ValueError("--temperature-fit must be the D22 development fit evidence")
    df = load_split_scores(c08, c01, CAL, model_id)
    if str(df["model_id"].iloc[0]) != fit.get("model_id"):
        raise ValueError("the calibration scores come from a different model than the D22 fit")
    temperature = float(fit["temperature"])
    out_dir.mkdir(parents=True, exist_ok=True)
    curve_path = out_dir / "operating_curve_calibration_v1.parquet"
    metrics_path = out_dir / "calibration_split_metrics.json"
    proposal = out_dir / "d23_proposal_DRAFT.json"
    _refuse_existing([curve_path, metrics_path, proposal])

    t_lower, t_upper, record = fit_thresholds_on_calibration(
        df, temperature, alpha=alpha, target_precision=target_precision,
        min_upper_count=min_upper_count)
    raw, has_logits = _raw_scores(df)
    y = _labels(df)
    probs = TemperatureScaler(temperature).calibrate(raw, is_prob=not has_logits)
    generate_operating_curve(probs, y, t_upper, t_lower).to_parquet(curve_path, index=False)
    upper = probs >= t_upper
    _write_json(metrics_path, {
        "decision_id": "D23", "split": CAL, "model_id": str(df["model_id"].iloc[0]),
        "n": int(len(y)), "n_tb": int(y.sum()), "temperature": temperature,
        "t_lower": t_lower, "t_upper": t_upper, "alpha": alpha,
        "target_precision": target_precision, "min_upper_count": min_upper_count,
        "classifier_only_sensitivity_at_t_lower": float((probs[y == 1] >= t_lower).mean()),
        "n_at_or_above_t_upper": int(upper.sum()),
        "precision_at_t_upper": float(y[upper].mean()) if upper.any() else None,
        "note": "Classifier-only calibration figures; the detector link rule is not applied.",
        "inputs": {"c08": _input(c08), "c01": _input(c01),
                   "temperature_fit": _input(temperature_fit)},
        "code_git_sha": get_full_git_sha(),
        "created_at": datetime.now(timezone.utc).isoformat(),
    })
    proposal = _write_proposal(out_dir, proposal.name, record, [curve_path, metrics_path])
    return {"t_lower": t_lower, "t_upper": t_upper, "proposal": str(proposal)}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("temperature", "thresholds"):
        p = sub.add_parser(name)
        p.add_argument("--c08", type=Path, required=True, help="C08 classifier scores (csv/parquet)")
        p.add_argument("--c01", type=Path, required=True, help="C01 split file with tb_label")
        p.add_argument("--model-id", help="model to fit (default: the is_primary rows)")
    sub.choices["temperature"].add_argument(
        "--out-dir", type=Path, default=Path("artifacts/p4/calibration"))
    th = sub.choices["thresholds"]
    th.add_argument("--temperature-fit", type=Path, required=True,
                    help="dev_temperature_fit.json written by the temperature command")
    th.add_argument("--out-dir", type=Path, default=Path("artifacts/p4/triage"))
    args = parser.parse_args(argv)
    out_dir = resolve_path(args.out_dir, allow_mock=False)
    try:
        if args.command == "temperature":
            result = run_temperature(args.c08, args.c01, out_dir, args.model_id)
        else:
            result = run_thresholds(args.c08, args.c01, args.temperature_fit, out_dir, args.model_id)
    except (ValueError, OSError) as e:
        print(f"[FIT REFUSED] {e}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    print(f"DRAFT only: review, then record D22/D23 by hand ({REVIEW_PENDING}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
