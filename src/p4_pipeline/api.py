"""R4 Runtime Python API: Pipeline execution and triage entry points.

Providers come from the environment. With both variables set, ``run_case`` uses the real ones:

    TB_P2_BUNDLE_V2            R2 classifier: v2 regional bundle dir (p2_cls.api_v2, hash-checked on load)
    TB_P2_GATE_BUNDLE          R2 gate: P2 gate bundle dir with bundle.json and bank.npz (p2_gate.api)
    TB_P2_GATE_BUNDLE_SHA256   expected SHA-256 of that bundle.json
    TB_P2_GATE_BANK_SHA256     expected SHA-256 of that bank.npz

R1 is p1_data.api. The R3 detector (p3_det.api) is wired only when D16, D17 and D18 all pass the
sealed gate's record checks; until then cases carry no detector block. p3_det.api reads the D17
checkpoint and run_meta.json from its own locations (TB_DET_CHECKPOINT, TB_DET_RUNS_DIR) and checks
the checkpoint's SHA-256 against D17; if it cannot load, the case gets no detector block. No R3
explanation is wired. Temperature (D22) and triage thresholds (D23) are read from the decision
records and used only when the record passes the sealed gate's own checks (locked, reviewed,
real git_sha, evidence on disk): until D22 passes no temperature scaling is applied (T = 1.0),
and until both pass cases get no triage block (a score, no category).

With any variable unset no provider is wired and every case fails closed, as before. The gate
files must match their SHA-256 values or the gate is reported unavailable.
"""

import json
import os
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import List, Union

from tbcore.paths import get_decisions_dir, get_repo_root
from tbcore.schemas import CaseResult
from p4_pipeline.orchestrator import TriagePipelineOrchestrator
from p4_stats.triage import triage_case

# Global default orchestrator instance
_default_orchestrator = None


def _locked_value(d_id: str, name: str) -> dict | None:
    """``value`` of a decision record if it passes the gate's checks for that record, otherwise None."""
    from p4_eval.gate import decision_record_errors
    data = json.loads((get_decisions_dir() / name).read_text(encoding="utf-8"))
    rec, errors = decision_record_errors(d_id, name, data, get_repo_root())
    return rec.value if rec is not None and not errors else None


DETECTOR_RECORDS = (("D16", "p3_det_input_size.json"), ("D17", "p3_det_checkpoint.json"),
                    ("D18", "p3_det_conf_threshold.json"))


def _detector_providers() -> dict:
    """R3 detector arguments when D16-D18 all pass the gate's checks, otherwise none."""
    try:
        if any(_locked_value(d_id, name) is None for d_id, name in DETECTOR_RECORDS):
            return {}
    except FileNotFoundError:
        return {}
    from p3_det import api as r3_det
    from p3_det.integration_v2 import make_input_provider
    # D24 is full image, CLAHE off, so the provider needs no segmenter bundle.
    return {"r3_det_module": r3_det, "r3_detector_input_provider": make_input_provider(None)}


def _xai_providers() -> dict:
    """R3 Grad-CAM argument when D19 passes the gate's checks, otherwise none."""
    try:
        if _locked_value("D19", "p3_gradcam_config.json") is None:
            return {}
    except FileNotFoundError:
        return {}
    from p3_xai import api as r3_xai
    return {"r3_xai_module": r3_xai}


def configured_providers() -> dict:
    """Orchestrator arguments from the environment; empty (fail closed) when not configured."""
    cls_bundle = os.environ.get("TB_P2_BUNDLE_V2")
    gate_bundle = os.environ.get("TB_P2_GATE_BUNDLE")
    gate_sha256 = {"bundle.json": os.environ.get("TB_P2_GATE_BUNDLE_SHA256"),
                   "bank.npz": os.environ.get("TB_P2_GATE_BANK_SHA256")}
    if not (cls_bundle and gate_bundle and all(gate_sha256.values())):
        return {}
    from p1_data import api as r1
    from p2_cls import api_v2
    from p2_gate import api as gate_api

    d22 = _locked_value("D22", "p4_temperature.json")
    d23 = _locked_value("D23", "p4_triage_thresholds.json")
    thresholds = d22 is not None and d23 is not None
    return {
        "r1_module": r1,
        "r2_gate_module": SimpleNamespace(gate=partial(gate_api.gate, bundle_dir=gate_bundle, sha256=gate_sha256)),
        "r2_cls_module": api_v2,
        "temperature": d22["temperature"] if d22 is not None else 1.0,
        "t_lower": d23["t_lower"] if thresholds else None,
        "t_upper": d23["t_upper"] if thresholds else None,
        **_detector_providers(),
        **_xai_providers(),
    }


def get_default_orchestrator() -> TriagePipelineOrchestrator:
    global _default_orchestrator
    if _default_orchestrator is None:
        _default_orchestrator = TriagePipelineOrchestrator(**configured_providers())
    return _default_orchestrator


def run_case(path: Union[str, Path]) -> CaseResult:
    """
    R4 entry point: Executes end-to-end CAD triage pipeline on a single radiograph.
    Never raises an uncaught exception; returns CaseResult with UNREADABLE or REJECTED_GATE if errors occur.
    """
    orch = get_default_orchestrator()
    return orch.process_file(path)


def run_batch(paths: List[Union[str, Path]]) -> List[CaseResult]:
    """
    R4 entry point: Batch processes radiographs with strict per-file error isolation.
    """
    orch = get_default_orchestrator()
    return orch.process_batch(paths)


def triage(p_tb_cal: float, n_lesions: int, t_lower: float, t_upper: float) -> str:
    """
    R4 entry point: Computes triage category ("TB", "REFER", "NOT_TB") using conformal thresholds and link rule.
    """
    res = triage_case(p_tb_cal, n_lesions, t_lower, t_upper)
    return str(res["category_final"])
