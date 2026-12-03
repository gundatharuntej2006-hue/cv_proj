"""R1 (p1_data.api): standardise and the interim fail-safe lung_roi."""

import numpy as np
import pytest
from PIL import Image

from p1_data import api
from p1_data.types import Roi, StdImage


def test_standardise_reads_a_png_to_512_uint8(tmp_path):
    path = tmp_path / "cxr.png"
    Image.fromarray(np.tile(np.arange(300, dtype=np.uint8), (400, 1))).save(path)
    out = api.standardise(path)
    assert isinstance(out, StdImage)
    assert out.status == "OK" and out.error is None
    assert out.img512.shape == (512, 512) and out.img512.dtype == np.uint8
    assert (out.orig_h, out.orig_w) == (400, 300)


def test_standardise_never_raises_for_a_missing_file(tmp_path):
    out = api.standardise(tmp_path / "missing.png")
    assert out.status == "UNREADABLE"
    assert out.error == "file_not_found"


def test_lung_roi_is_an_explicit_full_frame_fallback_until_segmentation_is_released():
    roi = api.lung_roi(np.full((512, 512), 100, dtype=np.uint8))
    assert isinstance(roi, Roi)
    assert roi.sanity_pass is False
    assert roi.fallback_full is True
    assert roi.fail_reasons == (api.SEGMENTATION_UNAVAILABLE,)
    assert roi.crop_box == (0, 0, 512, 512)
    assert roi.mask.shape == (512, 512) and roi.mask.dtype == bool and not roi.mask.any()


def test_lung_roi_crop_box_is_half_open_and_inside_the_frame():
    x0, y0, x1, y1 = api.lung_roi(np.zeros((512, 512), dtype=np.uint8)).crop_box
    assert 0 <= x0 < x1 <= 512 and 0 <= y0 < y1 <= 512


@pytest.mark.parametrize("bad", [
    np.zeros((256, 256), dtype=np.uint8),
    np.zeros((512, 512), dtype=np.float32),
    np.zeros((512, 512, 3), dtype=np.uint8),
])
def test_lung_roi_rejects_inputs_that_are_not_img512(bad):
    with pytest.raises(ValueError):
        api.lung_roi(bad)


def test_lung_roi_rejects_non_arrays():
    with pytest.raises(TypeError):
        api.lung_roi([[0] * 512] * 512)
