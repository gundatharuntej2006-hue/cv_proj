"""Opt-in full V2 pipeline for P3 development timing and public PDF checks."""
from __future__ import annotations

import argparse
import os
from pathlib import Path


def _check_case(case):
    # R4 deliberately permits partial dashboard results. They cannot establish E6.
    if getattr(getattr(case, "input", None), "error", None) and case.status == "REJECTED_GATE":
        raise RuntimeError("Pipeline provider error during gate or classification")
    if case.status == "ANALYSED":
        xai = case.explainability
        if not (case.classifier and case.detector and xai and xai.heatmap_path and xai.overlay_path):
            raise RuntimeError("Incomplete analysed case: classifier, detector or Grad-CAM unavailable")


def factory():
    import torch  # noqa: F401  # after pyarrow (p3_ops/__init__.py), before the other native ML imports
    from p3_xai import api as xai
    from p4_pipeline.api import configured_providers
    from p4_pipeline.orchestrator import TriagePipelineOrchestrator

    class CheckedPipeline(TriagePipelineOrchestrator):
        def process_batch(self, file_paths):
            results = super().process_batch(file_paths)
            for case in results:
                _check_case(case)
            return results

    if not os.environ.get("TB_OVERLAY_DIR"):
        raise RuntimeError("Set TB_OVERLAY_DIR to a private local output folder")
    providers = configured_providers()
    if not providers.get("r3_det_module"):
        raise RuntimeError("Configure the four TB_P2 settings and verify the locked detector")
    return CheckedPipeline(**{**providers, "r3_xai_module": xai})


def main(argv=None):
    parser = argparse.ArgumentParser(description="Generate a sample PDF from one credited public X-ray")
    parser.add_argument("--public-image", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.out.exists() or args.out.suffix.lower() != ".pdf":
        parser.error("Choose a new .pdf output")
    import torch  # noqa: F401
    from p1_data.ingest import standardise
    from .latency import _p4_run_batch
    from .api import make_pdf_with_original

    batch = _p4_run_batch("p3_ops.verified_pipeline:factory")
    case, = batch([str(args.public_image)])
    if case.status != "ANALYSED" or not case.detector.boxes:
        raise RuntimeError("Choose a credited public image with real detector boxes")
    if case.triage is None:
        raise RuntimeError("Link-rule verification requires locked D22 and D23")
    make_pdf_with_original(case, image=standardise(args.public_image).img512, out_path=args.out)
    print(f"Public sample created. Boxes {len(case.detector.boxes)}, link fired {case.triage.link_fired}")


if __name__ == "__main__":
    main()
