"""End-to-end pipeline orchestrator connecting R1, R2, R3, R4 per methodology Figure 1."""

import hashlib
import logging
import math
import os
import time
from numbers import Real
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np

from tbcore.disclaimer import DISCLAIMER_TEXT
from tbcore.enums import CaseStatus
from tbcore.schemas import (
    CaseResult,
    ClassifierBlock,
    DetectedBox,
    DetectorBlock,
    ExplainabilityBlock,
    GateBlock,
    InputBlock,
    SegmentationBlock,
    ThreeClassProbs,
    TimingBlock,
    TriageBlock,
    VersionsBlock,
)
from tbcore.version import get_version_info
from p4_stats.temperature import TemperatureScaler
from p4_stats.triage import triage_case


def _finite_number(value: Any, field: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"Invalid R2 {field}")
    return float(value)


def _score_or_none(value: Any, field: str) -> Optional[float]:
    """A quality-rejected image is not scored: the gate reports NaN (or None) instead of a score."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    return _finite_number(value, field)


def _probability(value: Any, field: str) -> float:
    probability = _finite_number(value, field)
    if not 0 <= probability <= 1:
        raise ValueError(f"R2 {field} must be a probability")
    return probability


def _three_class_probabilities(values: Any) -> ThreeClassProbs | None:
    if values is None:
        return None
    if isinstance(values, (list, tuple)):
        healthy, sick_non_tb, tb = values
    else:
        healthy, sick_non_tb, tb = values.healthy, values.sick_non_tb, values.tb
    return ThreeClassProbs(
        healthy=_probability(healthy, "healthy"),
        sick_non_tb=_probability(sick_non_tb, "sick_non_tb"),
        tb=_probability(tb, "tb"),
    )


class TriagePipelineOrchestrator:
    """
    Executes the clinical CXR triage pipeline adhering to methodology Figure 1.
    Gracefully isolates corrupt files and gate rejections without breaking batch runs.
    """

    def __init__(
        self,
        temperature: float = 1.0,
        t_lower: Optional[float] = None,
        t_upper: Optional[float] = None,
        det_conf_threshold: Optional[float] = None,
        r1_module: Optional[Any] = None,
        r2_cls_module: Optional[Any] = None,
        r2_gate_module: Optional[Any] = None,
        r3_det_module: Optional[Any] = None,
        r3_xai_module: Optional[Any] = None,
        r3_detector_input_provider: Optional[Any] = None,
    ):
        self.temperature = float(temperature)
        # None = no triage thresholds (D23 not locked): cases keep their score but get no category
        self.t_lower = None if t_lower is None else float(t_lower)
        self.t_upper = None if t_upper is None else float(t_upper)
        # No built-in numbers: T = 1.0 is no scaling; thresholds come only from locked D18/D22/D23
        self.det_conf_threshold = None if det_conf_threshold is None else float(det_conf_threshold)
        self.scaler = TemperatureScaler(temperature=self.temperature)

        self.r1 = r1_module
        self.r2_cls = r2_cls_module
        self.r2_gate = r2_gate_module
        self.r3_det = r3_det_module
        self.r3_xai = r3_xai_module
        self.r3_detector_input_provider = r3_detector_input_provider

    @staticmethod
    def _generate_case_id(file_path: str | Path) -> str:
        name = Path(file_path).stem
        salt = "tb_screening_bmsit_2026"
        h = hashlib.sha256(f"{salt}_{name}".encode("utf-8")).hexdigest()
        return f"c_{h[:8]}"

    def process_file(self, file_path: str | Path) -> CaseResult:
        p = Path(file_path)
        case_id = self._generate_case_id(p)
        timing = TimingBlock()
        versions = VersionsBlock(**get_version_info())

        start_total = time.perf_counter()

        # -------------------------------------------------------------------
        # Step 1: Standardise Ingest (R1)
        # -------------------------------------------------------------------
        t0 = time.perf_counter()
        img512 = None
        input_block = InputBlock(
            format=p.suffix.lstrip(".").lower() if p.suffix else "png",
            phi_tags_removed=0,
            error=None
        )

        try:
            if not p.exists() or p.stat().st_size == 0:
                input_block.error = "File does not exist or is zero-byte"
                timing.total = int((time.perf_counter() - start_total) * 1000)
                return CaseResult(
                    schema_version="1.0",
                    case_id=case_id,
                    status=CaseStatus.UNREADABLE,
                    input=input_block,
                    versions=versions,
                    timing_ms=timing,
                    disclaimer=DISCLAIMER_TEXT,
                )

            if self.r1 is not None and hasattr(self.r1, "standardise"):
                std_res = self.r1.standardise(str(p))
                img512 = getattr(std_res, "img512", None)
                input_block.format = getattr(std_res, "src_format", input_block.format)
                input_block.phi_tags_removed = getattr(std_res, "phi_tags_removed", 0)
                status = getattr(std_res, "status", "UNREADABLE")
                status_value = getattr(status, "value", status)
                if str(status_value).upper() != "OK":
                    input_block.error = getattr(std_res, "error", "Standardisation failed")
                    timing.total = int((time.perf_counter() - start_total) * 1000)
                    return CaseResult(
                        schema_version="1.0",
                        case_id=case_id,
                        status=CaseStatus.UNREADABLE,
                        input=input_block,
                        versions=versions,
                        timing_ms=timing,
                        disclaimer=DISCLAIMER_TEXT,
                    )
            else:
                raise RuntimeError("R1 standardisation provider is not configured")

        except Exception as e:
            input_block.error = f"Unreadable input: {str(e)}"
            timing.total = int((time.perf_counter() - start_total) * 1000)
            return CaseResult(
                schema_version="1.0",
                case_id=case_id,
                status=CaseStatus.UNREADABLE,
                input=input_block,
                versions=versions,
                timing_ms=timing,
                disclaimer=DISCLAIMER_TEXT,
            )

        timing.standardise = int((time.perf_counter() - t0) * 1000)

        # -------------------------------------------------------------------
        # Step 2: Quality & OOD Gate (R2)
        # -------------------------------------------------------------------
        t0 = time.perf_counter()
        mock = os.environ.get("TB_MOCK") == "1"

        def reject_r2(gate=None):
            timing.total = int((time.perf_counter() - start_total) * 1000)
            return CaseResult(
                schema_version="1.0",
                case_id=case_id,
                status=CaseStatus.REJECTED_GATE,
                input=input_block,
                gate=gate,
                versions=versions,
                timing_ms=timing,
                disclaimer=DISCLAIMER_TEXT,
            )

        try:
            if mock and self.r2_gate is None:
                gate_block = GateBlock(ood_score=0.183)
            else:
                gate = self.r2_gate.gate(img512)
                if not mock and getattr(gate, "is_stub", False):
                    raise ValueError("Stub R2 gate results require mock mode")
                if not all(isinstance(flag, (bool, np.bool_)) for flag in (gate.quality_pass, gate.gate_pass)):
                    raise ValueError("R2 gate flags must be Boolean")
                reasons = getattr(gate, "reasons", getattr(gate, "quality_reasons", []))
                quality_pass = bool(gate.quality_pass)
                gate_block = GateBlock.model_validate(
                    {
                        "quality_pass": quality_pass,
                        "gate_pass": bool(gate.gate_pass) and quality_pass,
                        "quality_reasons": reasons,
                        # only a quality-passed image must carry a real OOD score
                        "ood_score": (_finite_number(gate.ood_score, "ood_score") if quality_pass
                                      else _score_or_none(gate.ood_score, "ood_score")),
                        "ood_threshold": _finite_number(gate.ood_threshold, "ood_threshold"),
                        "view": getattr(gate, "view", None),
                    },
                    strict=True,
                )
        except Exception as exc:
            logging.getLogger(__name__).warning("R2 gate unavailable or invalid: %s", type(exc).__name__)
            input_block.error = "R2 quality/OOD gate provider unavailable or invalid"
            timing.gate = int((time.perf_counter() - t0) * 1000)
            return reject_r2()

        timing.gate = int((time.perf_counter() - t0) * 1000)
        if not gate_block.gate_pass:
            return reject_r2(gate_block)

        # -------------------------------------------------------------------
        # Step 3: Lung ROI Segmentation (R1)
        # -------------------------------------------------------------------
        t0 = time.perf_counter()
        crop_box = [10, 0, 507, 493]
        fallback_full = False
        sanity_pass = True
        fail_reasons = []

        try:
            if self.r1 is not None and hasattr(self.r1, "lung_roi"):
                roi_res = self.r1.lung_roi(img512)
                sanity_pass = getattr(roi_res, "sanity_pass", True)
                fail_reasons = getattr(roi_res, "fail_reasons", [])
                crop_box = getattr(roi_res, "crop_box", crop_box)
                fallback_full = getattr(roi_res, "fallback_full", False)
        except Exception:
            pass

        if fallback_full or not sanity_pass:
            crop_box = [0, 0, 512, 512]
            fallback_full = True

        seg_block = SegmentationBlock(
            sanity_pass=sanity_pass,
            fail_reasons=fail_reasons if isinstance(fail_reasons, list) else [],
            crop_box=crop_box,
            fallback_full=fallback_full,
        )
        timing.segment = int((time.perf_counter() - t0) * 1000)

        # V2 masks the original frame internally. Legacy providers keep the ROI.
        full_frame = getattr(self.r2_cls, "REQUIRES_FULL_FRAME", False) is True
        x0, y0, x1, y1 = crop_box
        analysis_img = img512[y0:y1, x0:x1] if img512 is not None else np.zeros((512, 512), dtype=np.uint8)

        # -------------------------------------------------------------------
        # Step 4: Classifier (R2)
        # -------------------------------------------------------------------
        t0 = time.perf_counter()
        try:
            if mock and self.r2_cls is None:
                model_id = "radino_crop_m0.10_clahe0_bin"
                p_raw = 0.71
                three_class = ThreeClassProbs(healthy=0.12, sick_non_tb=0.27, tb=0.61)
            else:
                classifier = self.r2_cls.classify(img512 if full_frame else analysis_img)
                if not mock and getattr(classifier, "is_stub", False):
                    raise ValueError("Stub R2 classifier results require mock mode")
                model_id = classifier.model_id
                if not isinstance(model_id, str) or not model_id.strip():
                    raise ValueError("R2 classifier model ID is required")
                p_raw = _probability(classifier.p_tb_raw, "p_tb_raw")
                three_class = _three_class_probabilities(getattr(classifier, "three_class", None))
            p_cal = _probability(self.scaler.calibrate(p_raw, is_prob=True), "p_tb_cal")
            cls_block = ClassifierBlock(
                model_id=model_id,
                head="binary",
                p_tb_raw=round(p_raw, 4),
                p_tb_cal=round(p_cal, 4),
                temperature=self.temperature,
                three_class=three_class,
            )
        except Exception as exc:
            logging.getLogger(__name__).warning("R2 classifier unavailable or invalid: %s", type(exc).__name__)
            input_block.error = "R2 classifier provider unavailable or invalid"
            timing.classify = int((time.perf_counter() - t0) * 1000)
            return reject_r2()

        timing.classify = int((time.perf_counter() - t0) * 1000)

        # -------------------------------------------------------------------
        # Step 5: Detector (R3)
        # -------------------------------------------------------------------
        t0 = time.perf_counter()
        det_model_id = "unavailable"
        boxes_list = []
        n_lesions = 0
        detector_available = False

        try:
            if self.r3_det is not None and hasattr(self.r3_det, "detect"):
                if hasattr(self.r3_det, "detector_info"):
                    info = self.r3_det.detector_info()
                    det_model_id = info["model_id"]
                    threshold = float(info["conf_threshold"])
                    if info.get("locked") and not info.get("mock") and self.r3_detector_input_provider is None:
                        raise ValueError("Locked R3 detector requires its D24 input provider")
                else:
                    threshold = self.det_conf_threshold
                    if threshold is None:
                        raise ValueError("No detector confidence threshold (D18 not locked)")
                det_img, det_crop = img512, crop_box
                if self.r3_detector_input_provider is not None:
                    det_img, det_crop = self.r3_detector_input_provider(img512)
                det_res = self.r3_det.detect(det_img, det_crop)
                det_model_id = getattr(det_res, "model_id", det_model_id)
                raw_boxes = getattr(det_res, "boxes_full512", [])
                scores = getattr(det_res, "scores", [])
                if len(raw_boxes) != len(scores):
                    raise ValueError("Detector boxes and scores have different lengths")
                boxes_list = [
                    DetectedBox(xyxy=[int(v) for v in b], score=float(s))
                    for b, s in zip(raw_boxes, scores) if len(b) == 4 and float(s) >= threshold
                ]
                n_lesions = len(boxes_list)
                detector_available = True
        except Exception as exc:
            logging.getLogger(__name__).warning("Detector unavailable: %s", type(exc).__name__)
            boxes_list, n_lesions = [], 0

        det_block = DetectorBlock(
            model_id=det_model_id,
            conf_threshold=threshold,
            n_lesions=n_lesions,
            boxes=boxes_list,
        ) if detector_available else None
        timing.detect = int((time.perf_counter() - t0) * 1000)

        # -------------------------------------------------------------------
        # Step 6: Triage & Link Rule
        # -------------------------------------------------------------------
        triage_block = None
        if self.t_lower is not None and self.t_upper is not None:
            tr = triage_case(p_cal, n_lesions, self.t_lower, self.t_upper)
            triage_block = TriageBlock(
                t_lower=self.t_lower,
                t_upper=self.t_upper,
                category_pre_link=str(tr["category_pre_link"]),
                link_fired=bool(tr["link_fired"]),
                category_final=str(tr["category_final"]),
                screen_positive=bool(tr["screen_positive"]),
                operating_point="locked_default",
            )

        # -------------------------------------------------------------------
        # Step 7: Explainability (R3)
        # -------------------------------------------------------------------
        t0 = time.perf_counter()
        heatmap_path = None
        overlay_path = None
        heatmap = None

        try:
            if self.r3_xai is not None and hasattr(self.r3_xai, "explain"):
                heatmap = self.r3_xai.explain(img512, [0, 0, 512, 512] if full_frame else crop_box)
                from p3_xai.api import runs_root
                run_id = os.environ.get("TB_RUN_ID", "adhoc")
                if not run_id.replace("_", "").replace("-", "").isalnum():
                    raise ValueError("Invalid run id")
                target = runs_root() / run_id / f"{case_id}_cam.npy"
                target.parent.mkdir(parents=True, exist_ok=True)
                np.save(target, heatmap)
                heatmap_path = str(target)
            if self.r3_xai is not None and hasattr(self.r3_xai, "render_overlay"):
                if hasattr(self.r3_xai, "render_overlay_to"):
                    from p3_xai.api import runs_root
                    run_id = os.environ.get("TB_RUN_ID", "adhoc")
                    if not run_id.replace("_", "").replace("-", "").isalnum():
                        raise ValueError("Invalid run id")
                    overlay_p = self.r3_xai.render_overlay_to(img512, heatmap,
                        [b.model_dump() for b in boxes_list], case_id=case_id,
                        out_path=runs_root() / run_id / f"{case_id}_overlay.png")
                else:
                    overlay_p = self.r3_xai.render_overlay(img512, heatmap,
                        [b.model_dump() for b in boxes_list])
                overlay_path = str(overlay_p)
        except Exception as exc:
            logging.getLogger(__name__).warning("Explanation unavailable: %s", type(exc).__name__)

        exp_block = (ExplainabilityBlock(heatmap_path=heatmap_path, overlay_path=overlay_path)
                     if heatmap_path or overlay_path else None)
        timing.explain = int((time.perf_counter() - t0) * 1000)

        timing.total = int((time.perf_counter() - start_total) * 1000)

        return CaseResult(
            schema_version="1.0",
            case_id=case_id,
            status=CaseStatus.ANALYSED,
            input=input_block,
            gate=gate_block,
            segmentation=seg_block,
            classifier=cls_block,
            detector=det_block,
            triage=triage_block,
            explainability=exp_block,
            versions=versions,
            timing_ms=timing,
            disclaimer=DISCLAIMER_TEXT,
        )

    def process_batch(self, file_paths: List[str | Path]) -> List[CaseResult]:
        """Processes a list of CXR files with per-file error isolation."""
        results = []
        for fp in file_paths:
            res = self.process_file(fp)
            results.append(res)
        return results
