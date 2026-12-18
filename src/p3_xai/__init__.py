"""P3 explainability: Grad-CAM for ViT, localisation metrics, overlay renderer; api.py = R3 explain/render_overlay."""

import sys as _sys

if _sys.platform == "win32":
    # On Windows, loading pyarrow after torch's CUDA libraries crashes the process when parquet is read.
    # Load pyarrow and pandas first so every P3 entry point is safe whatever it imports next.
    try:
        import pyarrow.parquet  # noqa: F401
        import pandas  # noqa: F401
    except ImportError:
        pass
