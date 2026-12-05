"""Build a proposed development C12 with P4's builder and reviewed inputs."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

from p3_det.data.config import DataPaths
from p3_det.decisions import REPO, reviewed_lock_problem
from .review import load_c01, validate_development_c12


def _verified_hash(path: Path, expected: str) -> str:
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected.lower():
        raise ValueError(f"{path.name}: input SHA-256 mismatch")
    return actual


def _decision(path: Path, decision_id: str) -> tuple[dict, str]:
    if problem := reviewed_lock_problem(path):
        raise ValueError(problem)
    raw = path.read_bytes()
    record = json.loads(raw)
    if record["decision_id"] != decision_id:
        raise ValueError(f"Expected the reviewed {decision_id} record")
    return record["value"], hashlib.sha256(raw).hexdigest()


def build(paths: DataPaths, c08: Path, c10: Path, d22: Path, d23: Path, out: Path, *,
          c08_sha256: str, c10_sha256: str, model_id: str, source_commit: str,
          case_flags: Path | None = None, case_flags_sha256: str | None = None) -> Path:
    """Write a private proposed C12 and its aggregate validation/provenance report."""
    import pandas as pd
    import pyarrow.parquet as pq
    from pandas.api.types import is_bool_dtype
    from p3_det.c10 import validate_c10
    from p4_stats.fit_triage import build_triage_table
    from tbcore.validators import validate_c08_scores

    if out.exists():
        raise FileExistsError(out)
    if paths.release is None or out.suffix != ".parquet":
        raise ValueError("C12 requires a verified P1 release and a .parquet output")
    if (case_flags is None) != (case_flags_sha256 is None):
        raise ValueError("Provide both the case flags and their approved SHA-256")
    temperature_record, d22_hash = _decision(d22, "D22")
    thresholds, d23_hash = _decision(d23, "D23")
    temperature = float(temperature_record["temperature"])
    lower, upper = float(thresholds["t_lower"]), float(thresholds["t_upper"])
    link_enabled = thresholds.get("link_rule_enabled")
    if not math.isfinite(temperature) or temperature <= 0 or not 0 <= lower <= upper <= 1:
        raise ValueError("D22/D23 contain invalid temperature or thresholds")
    if type(link_enabled) is not bool:
        raise ValueError("Reviewed D23 must specify whether the detector link is enabled")

    if c08.suffix != ".parquet" or set(pq.read_table(c08, columns=["split"])["split"].to_pylist()) != {"development"}:
        raise ValueError("C08 source must be a development-only Parquet table")
    input_hashes = {"c08": _verified_hash(c08, c08_sha256), "c10": _verified_hash(c10, c10_sha256),
                    "d22": d22_hash, "d23": d23_hash}
    scores = validate_c08_scores(c08)
    scores = scores.loc[scores["model_id"] == model_id].copy()
    ids = set(scores["image_id"])
    development = load_c01(paths)
    if (not ids or scores["image_id"].duplicated().any() or ids - development.keys()
            or set(scores["dataset"]) != {"tbx11k"}):
        raise ValueError("Expected one C08 row per proposed model case in verified TBX11K development")
    if "logit_tb" in scores and not scores["logit_tb"].map(math.isfinite).all():
        raise ValueError("C08 contains non-finite logits")

    flags = ["gate_pass", "sanity_pass"]
    if case_flags is not None:
        if set(pq.read_table(case_flags, columns=["split"])["split"].to_pylist()) != {"development"}:
            raise ValueError("Case flags must contain only development rows")
        input_hashes["case_flags"] = _verified_hash(case_flags, case_flags_sha256)
        rows = pd.read_parquet(case_flags, columns=["image_id", *flags])
        if rows["image_id"].duplicated().any() or set(rows["image_id"]) != ids:
            raise ValueError("Case flags must cover the proposed C08 cases exactly once")
        scores = scores.drop(columns=flags, errors="ignore").merge(rows, on="image_id", validate="one_to_one")
    if any(f not in scores or not is_bool_dtype(scores[f]) or scores[f].isna().any() for f in flags):
        raise ValueError("Explicit gate_pass and sanity_pass flags are required for all C12 cases")

    if not c10.name.startswith("detections_tbx11k_development_"):
        raise ValueError("C12 requires development C10")
    validate_c10(c10)
    detections = json.loads(c10.read_bytes())["images"]
    counts = pd.Series({row["image_id"]: row["n_lesions_above_thr"] for row in detections}, dtype="int64")
    analysed = set(scores.loc[scores["gate_pass"], "image_id"])
    if set(counts.index) - development.keys() or analysed - set(counts.index):
        raise ValueError("Development C10 must cover all gate-passing C08 cases")
    case_counts = scores["image_id"].map(counts).fillna(0).astype(int)
    scores["n_lesions"] = case_counts.where(scores["gate_pass"], 0) if link_enabled else 0
    table = build_triage_table(scores, "development", temperature, lower, upper)
    table["n_lesions"] = table["image_id"].map(counts).fillna(0).astype(int)
    out.parent.mkdir(parents=True, exist_ok=True)
    report_path = out.with_suffix(".validation.json")
    if report_path.exists():
        raise FileExistsError(report_path)
    output = out.open("xb")
    try:
        with output:
            table.to_parquet(output, index=False)
        report = validate_development_c12(paths, out, source="p4_stats.fit_triage.build_triage_table",
                                          commit=source_commit, model_id=model_id)
        report.update(input_sha256=input_hashes, link_rule_enabled=link_enabled)
        with report_path.open("x", encoding="utf-8") as f:
            json.dump(report, f, indent=2, allow_nan=False)
            f.write("\n")
    except Exception:
        out.unlink()
        raise
    return report_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("c08", "c10", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("c08-sha256", "c10-sha256", "model-id", "source-commit"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--d22", type=Path, default=REPO / "decisions/p4_temperature.json")
    parser.add_argument("--d23", type=Path, default=REPO / "decisions/p4_triage_thresholds.json")
    parser.add_argument("--case-flags", type=Path)
    parser.add_argument("--case-flags-sha256")
    args = vars(parser.parse_args())
    print(build(DataPaths.default(require_release=True), **args))


if __name__ == "__main__":
    main()
