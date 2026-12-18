from types import SimpleNamespace

import pytest

from p3_ops.verified_pipeline import _check_case


def test_checked_pipeline_refuses_missing_explanation_or_detector():
    _check_case(SimpleNamespace(status="REJECTED_GATE"))
    case = SimpleNamespace(status="ANALYSED", classifier=True, detector=True, explainability=None)
    with pytest.raises(RuntimeError, match="Incomplete"):
        _check_case(case)
    case.explainability = SimpleNamespace(heatmap_path="map.npy", overlay_path="overlay.png")
    _check_case(case)
    case.detector = None
    with pytest.raises(RuntimeError, match="Incomplete"):
        _check_case(case)
