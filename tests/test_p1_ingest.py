"""P1-05 regression tests: PNG/DICOM ingest, anonymisation and corrupt-file robustness.

Acceptance (work plan P1-05):
* a DICOM fixture with PatientName/ID/BirthDate leaves 0 identifier strings in any
  output or log (grep test);
* zero-byte, truncated and wrong-extension files return UNREADABLE with a message;
* output is uint8[512,512].
"""

from __future__ import annotations

import io
import logging
import warnings
from pathlib import Path

import numpy as np
import pydicom
import pytest
from PIL import Image
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, SecondaryCaptureImageStorage

from p1_data.ingest import PHI_KEYWORDS, standardise, strip_phi

PHI_VALUES = {
    "PatientName": "DOE^JOHNATHAN",
    "PatientID": "PID-7731-XQZ",
    "PatientBirthDate": "19620417",
    "ReferringPhysicianName": "HOUSE^GREGORY",
    "InstitutionName": "SAINT ELSEWHERE HOSPITAL",
    "AccessionNumber": "ACC99887766",
    "PatientAddress": "221B BAKER STREET",
}
NESTED_NAME = "NESTED^PERSONNAME"
PRIVATE_VALUE = "PRIVATE-SECRET-TAG"
ALL_IDENTIFIERS = [*PHI_VALUES.values(), NESTED_NAME, PRIVATE_VALUE,
                   "DOE", "JOHNATHAN", "7731", "1962-04-17"]
# Fixed instance UID. A random generate_uid() can contain an identifier substring such as "7731"
# by chance, which made the serialised-bytes check below fail about once in a few hundred runs.
TEST_INSTANCE_UID = "1.2.826.0.1.3680043.8.498.10"
assert not any(v in TEST_INSTANCE_UID for v in ALL_IDENTIFIERS)


def gradient(h: int = 600, w: int = 480, max_value: int = 4095) -> np.ndarray:
    """Horizontal ramp so intensity order (and its inversion) is easy to check."""
    row = np.linspace(0, max_value, w).astype(np.uint16)
    return np.tile(row, (h, 1))


def build_dicom(pixels: np.ndarray, photometric: str = "MONOCHROME2",
                window: tuple[float, float] | None = None) -> Dataset:
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
    meta.MediaStorageSOPInstanceUID = TEST_INSTANCE_UID
    meta.TransferSyntaxUID = ExplicitVRLittleEndian

    ds = Dataset()
    ds.file_meta = meta
    ds.preamble = b"\0" * 128
    ds.SOPClassUID = SecondaryCaptureImageStorage
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.Modality = "CR"
    for keyword, value in PHI_VALUES.items():
        setattr(ds, keyword, value)
    item = Dataset()
    item.PatientName = NESTED_NAME  # PN inside a sequence must also be removed
    ds.ReferencedStudySequence = [item]
    block = ds.private_block(0x0009, "ACME RADIOLOGY", create=True)
    block.add_new(0x10, "LO", PRIVATE_VALUE)

    ds.Rows, ds.Columns = pixels.shape
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = photometric
    ds.BitsAllocated = 16
    ds.BitsStored = 12
    ds.HighBit = 11
    ds.PixelRepresentation = 0
    if window is not None:
        ds.WindowCenter, ds.WindowWidth = window
    ds.PixelData = pixels.astype(np.uint16).tobytes()
    return ds


def write_dicom(path: Path, pixels: np.ndarray | None = None, **kwargs) -> Path:
    ds = build_dicom(gradient() if pixels is None else pixels, **kwargs)
    ds.save_as(path, enforce_file_format=True)
    return path


def write_png(path: Path, array: np.ndarray, fmt: str = "PNG") -> Path:
    Image.fromarray(array).save(path, format=fmt)
    return path


def assert_std(result) -> None:
    assert result.img512.dtype == np.uint8
    assert result.img512.shape == (512, 512)


# --------------------------------------------------------------------------- anonymisation


def test_strip_phi_deletes_identifiers_not_just_counts(tmp_path):
    ds = pydicom.dcmread(write_dicom(tmp_path / "x.dcm"))
    removed = strip_phi(ds)

    for keyword in PHI_KEYWORDS:
        assert keyword not in ds
    assert all(el.VR != "PN" for el in ds.iterall())
    assert not any(el.tag.is_private for el in ds.iterall())
    # 7 top-level + 1 nested PN + private creator + private value
    assert removed == len(PHI_VALUES) + 1 + 2

    buffer = io.BytesIO()
    ds.save_as(buffer, enforce_file_format=True)
    serialised = buffer.getvalue()
    for value in ALL_IDENTIFIERS:
        assert value.encode() not in serialised


def test_dicom_grep_no_identifiers_in_output_errors_or_logs(tmp_path, caplog, capsys):
    """Grep test: no identifier string anywhere in returned object, written PNG or logs."""
    good = write_dicom(tmp_path / "good.dcm")
    truncated = tmp_path / "truncated.dcm"
    truncated.write_bytes(good.read_bytes()[: good.stat().st_size // 2])

    caplog.set_level(logging.DEBUG)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ok = standardise(good)
        bad = standardise(truncated)

    assert ok.status == "OK" and ok.src_format == "dicom"
    assert ok.phi_tags_removed == len(PHI_VALUES) + 3
    assert bad.status == "UNREADABLE"

    out_png = tmp_path / "out.png"
    Image.fromarray(ok.img512).save(out_png)
    captured = capsys.readouterr()
    haystack = "\n".join([
        repr(ok), repr(bad), str(ok.error), str(bad.error),
        caplog.text, captured.out, captured.err,
        *(str(w.message) for w in caught),
        out_png.read_bytes().decode("latin-1"),
    ])
    for value in ALL_IDENTIFIERS:
        assert value not in haystack, f"identifier leaked: {value!r}"


# --------------------------------------------------------------------------- DICOM decoding


def test_monochrome1_is_inverted(tmp_path):
    mono2 = standardise(write_dicom(tmp_path / "m2.dcm", photometric="MONOCHROME2"))
    mono1 = standardise(write_dicom(tmp_path / "m1.dcm", photometric="MONOCHROME1"))
    assert mono2.status == mono1.status == "OK"
    assert_std(mono1)
    # Ramp: MONOCHROME2 dark→bright left→right; MONOCHROME1 must display bright→dark.
    assert mono2.img512[:, :10].mean() < 20 and mono2.img512[:, -10:].mean() > 235
    assert mono1.img512[:, :10].mean() > 235 and mono1.img512[:, -10:].mean() < 20
    np.testing.assert_array_equal(mono1.img512, 255 - mono2.img512)


def test_voi_window_is_applied(tmp_path):
    plain = standardise(write_dicom(tmp_path / "plain.dcm"))
    windowed = standardise(write_dicom(tmp_path / "win.dcm", window=(2048.0, 400.0)))
    assert windowed.status == "OK"
    assert_std(windowed)
    # A narrow window saturates most of the ramp to black or white.
    saturated = np.mean((windowed.img512 == 0) | (windowed.img512 == 255))
    assert saturated > 0.7
    assert np.mean((plain.img512 == 0) | (plain.img512 == 255)) < 0.05


@pytest.mark.parametrize("name", ["scan", "scan.bin", "IM000001", "scan.DCM", "scan.dicom"])
def test_dicom_detected_without_dcm_extension(tmp_path, name):
    result = standardise(write_dicom(tmp_path / name))
    assert result.status == "OK", result.error
    assert result.src_format == "dicom"
    assert result.phi_tags_removed > 0
    assert (result.orig_h, result.orig_w) == (600, 480)
    assert_std(result)


# --------------------------------------------------------------------------- raster decoding


@pytest.mark.parametrize("array, fmt, suffix", [
    (np.random.default_rng(0).integers(0, 256, (700, 500), dtype=np.uint8), "PNG", ".png"),
    (np.random.default_rng(1).integers(0, 256, (300, 900, 3), dtype=np.uint8), "PNG", ".png"),
    (np.random.default_rng(2).integers(0, 256, (256, 256, 4), dtype=np.uint8), "PNG", ".png"),
    (np.random.default_rng(3).integers(0, 256, (640, 480, 3), dtype=np.uint8), "JPEG", ".jpg"),
    (np.random.default_rng(4).integers(0, 256, (512, 512), dtype=np.uint8), "JPEG", ".jpeg"),
])
def test_raster_outputs_uint8_512(tmp_path, array, fmt, suffix):
    result = standardise(write_png(tmp_path / f"img{suffix}", array, fmt))
    assert result.status == "OK", result.error
    assert result.phi_tags_removed == 0
    assert (result.orig_h, result.orig_w) == array.shape[:2]
    assert_std(result)


def test_16bit_png_uses_full_range(tmp_path):
    path = write_png(tmp_path / "deep.png", gradient(max_value=60000))
    result = standardise(path)
    assert result.status == "OK"
    assert result.img512.min() == 0 and result.img512.max() == 255
    assert_std(result)


# --------------------------------------------------------------------------- corrupt files


def _png_bytes() -> bytes:
    buffer = io.BytesIO()
    noise = np.random.default_rng(5).integers(0, 256, (400, 400), dtype=np.uint8)
    Image.fromarray(noise).save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.mark.parametrize("name", ["empty.png", "empty.jpg", "empty.dcm", "empty"])
def test_zero_byte_files_unreadable(tmp_path, name):
    path = tmp_path / name
    path.write_bytes(b"")
    result = standardise(path)
    assert result.status == "UNREADABLE"
    assert result.error == "empty_file"
    assert_std(result)


@pytest.mark.parametrize("suffix", [".png", ".dcm", ""])
def test_truncated_files_unreadable(tmp_path, suffix):
    if suffix == ".png":
        full = _png_bytes()
    else:
        full = write_dicom(tmp_path / "full.dcm").read_bytes()
    path = tmp_path / f"truncated{suffix}"
    path.write_bytes(full[: len(full) // 2])
    result = standardise(path)
    assert result.status == "UNREADABLE"
    assert result.error and result.error.startswith("decode_error:")
    assert_std(result)


def test_wrong_extension_files_unreadable(tmp_path):
    png_as_jpg = tmp_path / "really_png.jpg"
    png_as_jpg.write_bytes(_png_bytes())
    dicom_as_png = tmp_path / "really_dicom.png"
    dicom_as_png.write_bytes(write_dicom(tmp_path / "d.dcm").read_bytes())
    png_as_dcm = tmp_path / "really_png.dcm"
    png_as_dcm.write_bytes(_png_bytes())

    for path in (png_as_jpg, dicom_as_png):
        result = standardise(path)
        assert result.status == "UNREADABLE"
        assert result.error == "extension_mismatch"
        assert_std(result)

    result = standardise(png_as_dcm)
    assert result.status == "UNREADABLE"
    assert result.error and result.error.startswith("decode_error:")


@pytest.mark.parametrize("make", [
    lambda d: (d / "notes.txt", b"hello world, definitely not an image"),
    lambda d: (d / "garbage.png", bytes(range(256)) * 40),
    lambda d: (d / "garbage.dcm", b"\0" * 128 + b"DICM" + bytes(range(256)) * 10),
    lambda d: (d / "noext", b"\x89PNG\r\n\x1a\n" + b"\0" * 64),
])
def test_corrupt_inputs_never_raise(tmp_path, make):
    path, payload = make(tmp_path)
    path.write_bytes(payload)
    result = standardise(path)
    assert result.status == "UNREADABLE"
    assert result.error
    assert str(tmp_path) not in result.error and path.name not in result.error
    assert_std(result)


@pytest.mark.parametrize("bad", [None, 12345, "", "does/not/exist.png"])
def test_bad_paths_never_raise(tmp_path, bad):
    result = standardise(bad)
    assert result.status == "UNREADABLE"
    assert result.error
    assert_std(result)


def test_directory_path_unreadable(tmp_path):
    result = standardise(tmp_path)
    assert result.status == "UNREADABLE" and result.error == "file_not_found"


def test_mixed_batch_completes(tmp_path):
    """A batch with good, corrupt and mismatched files completes; every output is uint8[512,512]."""
    (tmp_path / "zero.png").write_bytes(b"")
    paths = [
        write_dicom(tmp_path / "a.dcm"),
        write_png(tmp_path / "b.png", np.full((100, 80), 128, np.uint8)),
        tmp_path / "zero.png",
        tmp_path / "missing.dcm",
    ]
    results = [standardise(p) for p in paths]
    assert [r.status for r in results] == ["OK", "OK", "UNREADABLE", "UNREADABLE"]
    for r in results:
        assert_std(r)
