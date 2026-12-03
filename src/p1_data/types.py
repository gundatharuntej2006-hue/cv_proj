"""Small, dependency-light types exchanged by the P1 runtime API."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np


@dataclass(frozen=True)
class StdImage:
    img512: np.ndarray
    status: Literal["OK", "UNREADABLE"]
    error: str | None
    phi_tags_removed: int
    src_format: str
    orig_h: int | None = None
    orig_w: int | None = None


@dataclass(frozen=True)
class Roi:
    mask: np.ndarray
    sanity_pass: bool
    fail_reasons: tuple[str, ...]
    crop_box: tuple[int, int, int, int]
    fallback_full: bool
