"""R1, the P1 runtime API (``contracts/README.md`` section 3).

* ``standardise(path) -> StdImage``: the P1-05 ingest (PNG, JPEG, DICOM with PHI removal),
  returning a 512x512 uint8 image or an explicit ``UNREADABLE`` status. It never raises
  for a bad input file.
* ``lung_roi(img512) -> Roi``: **interim, fail-safe.** Lung segmentation (P1-08) and the
  D03 sanity checks (P1-09) are not released yet. Until they are, ``lung_roi`` never
  invents a lung region: it returns an empty mask, ``sanity_pass=False``,
  ``fail_reasons=("SEGMENTATION_UNAVAILABLE",)``, the full-image crop and
  ``fallback_full=True``. Callers therefore analyse the whole image and can see why.

Crop boxes are ``(x0, y0, x1, y1)`` integer pixels in the 512x512 frame, half-open
(``0 <= x0 < x1 <= 512``, crop = ``img512[y0:y1, x0:x1]``). This follows the TA-22 draft,
which is not yet approved.

Note for R4 integration: ``StdImage.status`` is ``"OK"`` or ``"UNREADABLE"`` (P1-05). The
current P4 orchestrator compares ``status`` with lowercase ``"ok"``; that mismatch is
raised with P4 and is not changed here.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from p1_data.ingest import SIZE, standardise as _standardise
from p1_data.types import Roi, StdImage

__all__ = ["standardise", "lung_roi", "FULL_FRAME", "SEGMENTATION_UNAVAILABLE"]

FULL_FRAME: tuple[int, int, int, int] = (0, 0, SIZE, SIZE)
SEGMENTATION_UNAVAILABLE = "SEGMENTATION_UNAVAILABLE"


def standardise(path: str | Path) -> StdImage:
    """Read one image file and return the standardised 512x512 uint8 image (R1)."""
    return _standardise(path)


def _check_img512(img512: np.ndarray) -> None:
    if not isinstance(img512, np.ndarray):
        raise TypeError(f"img512 must be a numpy array, got {type(img512).__name__}")
    if img512.shape != (SIZE, SIZE) or img512.dtype != np.uint8:
        raise ValueError(f"img512 must be uint8 of shape ({SIZE}, {SIZE}); "
                         f"got {img512.dtype} {img512.shape}")


def lung_roi(img512: np.ndarray) -> Roi:
    """Lung region of interest for one standardised image (R1, interim fail-safe).

    Raises ``TypeError``/``ValueError`` for an input that is not a 512x512 uint8 array,
    because that is a caller bug rather than a property of the image.
    """
    _check_img512(img512)
    return Roi(
        mask=np.zeros((SIZE, SIZE), dtype=bool),
        sanity_pass=False,
        fail_reasons=(SEGMENTATION_UNAVAILABLE,),
        crop_box=FULL_FRAME,
        fallback_full=True,
    )
