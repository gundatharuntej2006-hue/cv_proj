"""TA-36 canonical hashing definitions shared by P1, P3 and P4.

These three rules are the single source of truth; ``p1_data.store`` re-exports them.

* ``file_sha256``: SHA-256 of the exact file bytes. A missing or unreadable file raises.
* ``pixel_sha256``: SHA-256 of ``b"uint8[512,512]:" + array.tobytes()`` for one decoded
  ``uint8[512,512]`` image, so it does not depend on the PNG encoder or zlib version.
* ``pixel_digest``: sort by ``image_id``, serialise each row as ``image_id,pixel_sha256\\n``
  (LF), and hash the concatenated UTF-8 bytes with SHA-256.

The rule is written out in ``docs/p3_detector_preprocessing_protocol.md`` (TA-36 reference
hashes); ``tests/tbcore/test_hashing.py`` pins known-answer values on synthetic arrays.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Mapping

import numpy as np

PIXEL_SHAPE = (512, 512)
PIXEL_PREFIX = b"uint8[512,512]:"
_CHUNK = 1024 * 1024


def file_sha256(path: str | Path) -> str:
    """SHA-256 hex of the file bytes; raises ``FileNotFoundError``/``OSError`` if unreadable."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def pixel_sha256(img512: np.ndarray) -> str:
    """SHA-256 of the raw ``uint8[512,512]`` pixels; independent of PNG encoder/zlib version."""
    array = np.ascontiguousarray(img512)
    if array.shape != PIXEL_SHAPE or array.dtype != np.uint8:
        raise ValueError("img512 must be uint8[512,512]")
    return hashlib.sha256(PIXEL_PREFIX + array.tobytes()).hexdigest()


def pixel_digest(pixel_hashes: Mapping[str, str]) -> str:
    """Order-independent aggregate of per-image pixel hashes (``image_id,hash`` lines, sorted)."""
    lines = "".join(f"{image_id},{digest}\n" for image_id, digest in sorted(pixel_hashes.items()))
    return hashlib.sha256(lines.encode("utf-8")).hexdigest()
