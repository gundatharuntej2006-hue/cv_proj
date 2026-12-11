"""P1-08a: lung segmentation functions (TorchXRayVision ChestX-Det PSPNet), no I/O.

STATUS: P1-08a code only. The settings below were approved by the P1 lead for the
stub-based implementation and offline tests. They are P1-08 settings, NOT D03 values
and NOT the C05 contract: the output fields are a DRAFT (``MASK_SCHEMA_STATUS``).

Approved settings (P1-08a):
* model: ``torchxrayvision.baseline_models.chestx_det.PSPNet``, pretrained, eval, no training;
* library: ``torchxrayvision==1.5.7`` (pinned in ``requirements/p1.txt``);
* threshold: a pixel is lung when ``sigmoid(logit) > 0.5`` on "Left Lung" or "Right Lung";
* components: 8-connected, counted only when they have at least 2,622 pixels.

Weights are never downloaded here. ``load_pspnet`` refuses to build the model unless the
weights file is already on disk, because ``PSPNet()`` would otherwise fetch it from the
network (the download and the weights licence need a separate approval: P1-08b).
"""

from __future__ import annotations

import hashlib
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import numpy as np
from scipy import ndimage

SIZE = 512
FRAME_PX = SIZE * SIZE
SEG_VERSION = "v0"
SEG_MODEL = "torchxrayvision.baseline_models.chestx_det.PSPNet"
XRV_VERSION = "1.5.7"
SEG_THRESHOLD = 0.5
MIN_COMPONENT_PX = 2622  # at least 1% of the 512x512 frame (262,144 px), rounded up
CONNECTIVITY = 8
LEFT_TARGET, RIGHT_TARGET = "Left Lung", "Right Lung"
WEIGHTS_FILENAME = "pspnet_chestxray_best_model_4.pth"
MASK_SCHEMA_STATUS = "DRAFT / PENDING APPROVAL (P1-08 mask part only; not the C05 contract)"

# 8-connectivity: a pixel touches all eight neighbours, so diagonal contact joins components.
_STRUCTURE = np.ones((3, 3), dtype=bool)


class WeightsNotAvailable(RuntimeError):
    """The PSPNet weights file is not on disk; downloading it needs separate approval."""


def _check_img512(img512: np.ndarray) -> None:
    if not isinstance(img512, np.ndarray) or img512.shape != (SIZE, SIZE) or img512.dtype != np.uint8:
        raise ValueError("img512 must be a uint8[512,512] array")


def _check_mask(mask: np.ndarray) -> None:
    if not isinstance(mask, np.ndarray) or mask.shape != (SIZE, SIZE) or mask.dtype != np.bool_:
        raise ValueError("mask must be a bool[512,512] array")


def default_cache_dir() -> Path:
    """TorchXRayVision's own weights cache (``~/.torchxrayvision/models_data/``)."""
    return Path.home() / ".torchxrayvision" / "models_data"


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_pspnet(cache_dir: str | Path | None = None) -> tuple[Any, str]:
    """Build the pretrained PSPNet from an *existing* local weights file.

    Returns ``(model, weights_sha256)``. Raises ``WeightsNotAvailable`` (and never
    downloads) when the weights file is missing, and ``RuntimeError`` when the installed
    torchxrayvision is not the pinned version.
    """
    weights_dir = Path(cache_dir) if cache_dir is not None else default_cache_dir()
    weights = weights_dir / WEIGHTS_FILENAME
    if not weights.is_file():
        raise WeightsNotAvailable(
            f"{weights.as_posix()} not found. P1-08a never downloads weights; obtaining them "
            "and recording their licence is a separate approval (P1-08b).")
    import torchxrayvision as xrv  # deferred: heavy import, and only needed for a real run

    if xrv.__version__ != XRV_VERSION:
        raise RuntimeError(f"torchxrayvision {xrv.__version__} installed; {XRV_VERSION} is pinned")
    weights_sha256 = file_sha256(weights)
    model = xrv.baseline_models.chestx_det.PSPNet(cache_dir=str(weights_dir))
    model.eval()
    return model, weights_sha256


@contextmanager
def configure_determinism(threads: int = 1) -> Iterator[None]:
    """Deterministic CPU inference inside the ``with`` block: deterministic kernels, fixed threads.

    Both are process-wide torch settings, so the previous ones are restored when the block ends
    (also on error); code that runs after a mask build keeps its own thread count and kernels."""
    import torch

    was_on = torch.are_deterministic_algorithms_enabled()
    was_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    was_threads = torch.get_num_threads()
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(threads)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(was_on, warn_only=was_warn_only)
        torch.set_num_threads(was_threads)


def prepare_input(img512: np.ndarray):
    """C04 ``uint8[512,512]`` -> float32 tensor ``[1,1,512,512]`` in [-1024, 1024].

    Same arithmetic as ``torchxrayvision.utils.normalize(img, 255)``:
    ``(2 * img / 255 - 1) * 1024``. No resize: C04 images are already 512x512.
    """
    import torch

    _check_img512(img512)
    scaled = (2.0 * (img512.astype(np.float32) / np.float32(255.0)) - np.float32(1.0)) * np.float32(1024.0)
    return torch.from_numpy(np.ascontiguousarray(scaled, dtype=np.float32)).reshape(1, 1, SIZE, SIZE)


def lung_masks(model: Any, img512: np.ndarray, *,
               threshold: float = SEG_THRESHOLD) -> tuple[np.ndarray, np.ndarray]:
    """Run the segmenter once; return ``(left, right)`` as ``bool[512,512]``.

    ``model`` must be callable on a ``[1,1,512,512]`` float32 tensor, return logits of
    shape ``[1, len(model.targets), 512, 512]``, and list its output channels in
    ``model.targets``. A pixel belongs to a lung when ``sigmoid(logit) > threshold``.
    """
    import torch

    targets = list(getattr(model, "targets", []))
    if LEFT_TARGET not in targets or RIGHT_TARGET not in targets:
        raise ValueError(f"segmenter targets must include {LEFT_TARGET!r} and {RIGHT_TARGET!r}")
    with torch.no_grad():
        logits = model(prepare_input(img512))
    if tuple(logits.shape) != (1, len(targets), SIZE, SIZE):
        raise ValueError(f"segmenter returned shape {tuple(logits.shape)}, "
                         f"expected (1, {len(targets)}, {SIZE}, {SIZE})")
    probs = torch.sigmoid(logits[0].to(torch.float32))
    left = (probs[targets.index(LEFT_TARGET)] > threshold).cpu().numpy()
    right = (probs[targets.index(RIGHT_TARGET)] > threshold).cpu().numpy()
    return np.ascontiguousarray(left, dtype=bool), np.ascontiguousarray(right, dtype=bool)


def combine(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Union of the two lungs as the stored mask: ``uint8[512,512]`` with values {0, 255}."""
    _check_mask(left)
    _check_mask(right)
    return np.where(left | right, np.uint8(255), np.uint8(0))


def component_sizes(mask: np.ndarray) -> np.ndarray:
    """Pixel counts of the 8-connected foreground components of a ``bool[512,512]`` mask."""
    _check_mask(mask)
    labels, count = ndimage.label(mask, structure=_STRUCTURE)
    if count == 0:
        return np.zeros(0, dtype=np.int64)
    return np.bincount(labels.ravel(), minlength=count + 1)[1:]


def count_components(mask: np.ndarray, min_px: int = MIN_COMPONENT_PX) -> int:
    """Number of 8-connected components with at least ``min_px`` pixels."""
    return int((component_sizes(mask) >= min_px).sum())


def mask_measurements(left: np.ndarray, right: np.ndarray) -> dict[str, object]:
    """Raw measurements for P1-09. No pass/fail verdict is made here.

    * ``lung_area_frac``: foreground share of the 512x512 frame (all foreground pixels);
    * ``n_components``: 8-connected components of the union with >= 2,622 px;
    * ``left_present`` / ``right_present``: that lung's channel has at least one such component;
    * ``lung_x0, lung_y0, lung_x1, lung_y1``: tight box of all foreground pixels, half-open
      (``x1``/``y1`` exclusive); an empty mask gives (0, 0, 0, 0);
    * ``edges_touched``: how many image borders (0-4) the foreground touches.
    """
    _check_mask(left)
    _check_mask(right)
    union = left | right
    area = int(union.sum())
    if area:
        rows, cols = np.flatnonzero(union.any(axis=1)), np.flatnonzero(union.any(axis=0))
        box = (int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1)
    else:
        box = (0, 0, 0, 0)
    edges = int(union[0, :].any()) + int(union[-1, :].any()) + int(union[:, 0].any()) + int(union[:, -1].any())
    return {
        "lung_area_frac": float(np.float32(area / FRAME_PX)),
        "n_components": count_components(union),
        "left_present": count_components(left) > 0,
        "right_present": count_components(right) > 0,
        "lung_x0": box[0], "lung_y0": box[1], "lung_x1": box[2], "lung_y1": box[3],
        "edges_touched": edges,
    }


def measurements_from_stored(mask_uint8: np.ndarray) -> dict[str, object]:
    """Union-only measurements recomputed from a stored {0,255} mask (for validation).

    ``left_present`` / ``right_present`` need the per-lung channels, which are not stored,
    so they are not recomputed here.
    """
    _check_img512(mask_uint8)
    union = mask_uint8 == 255
    full = mask_measurements(union, np.zeros_like(union))
    return {k: v for k, v in full.items() if k not in ("left_present", "right_present")}
