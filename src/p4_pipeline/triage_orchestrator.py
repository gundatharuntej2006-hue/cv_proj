"""Compatibility entry point for the retired in-memory triage pipeline."""

import time
from datetime import datetime, timezone

import numpy as np

from tbcore.enums import QualityStatus
from tbcore.schemas import InputCXR, PipelineResult, QualityGateResult
from p4_pipeline.conformal_triage import ConformalTriageEngine


class TriagePipelineOrchestrator:
    def __init__(self):
        # The P1 dashboard still writes its slider values to this attribute.
        self.triage_engine = ConformalTriageEngine()

    def process(self, image: np.ndarray, meta: InputCXR) -> PipelineResult:
        """Return an explicit rejection for callers of the retired API."""
        t0 = time.perf_counter()
        gate = QualityGateResult(
            image_id=meta.image_id,
            status=QualityStatus.REJECT,
            rejection_reasons=[
                "Legacy triage is unavailable. Use R4 run_case with configured providers."
            ],
        )
        return PipelineResult(
            image_id=meta.image_id,
            timestamp=datetime.now(timezone.utc).isoformat(),
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            quality_gate=gate,
        )
