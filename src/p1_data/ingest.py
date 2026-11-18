"""Safe, metadata-free conversion of supported radiographs to uint8 grayscale (P1-05).

Guarantees of :func:`standardise`:

* never raises for any input path; failures return ``status="UNREADABLE"`` with a
  short error code that never contains a path, tag value or decoder message;
* identity-bearing DICOM elements are deleted from the dataset on ingest (before
  any pixel processing) and their count is reported in ``phi_tags_removed``;
* every returned ``img512`` is ``uint8[512, 512]``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from p1_data.types import StdImage

SIZE = 512
RASTER_SUFFIXES = {".png": "PNG", ".jpg": "JPEG", ".jpeg": "JPEG"}
DICOM_SUFFIXES = {".dcm", ".dicom"}
DICOM_MAGIC_OFFSET = 128
DICOM_MAGIC = b"DICM"

# Identity-bearing elements removed on ingest. Every element with VR "PN" (person
# name) is removed as well, wherever it appears, including inside sequences.
PHI_KEYWORDS = frozenset({
    "PatientName", "PatientID", "IssuerOfPatientID", "PatientBirthDate",
    "PatientBirthTime", "PatientBirthName", "PatientMotherBirthName",
    "PatientAddress", "PatientTelephoneNumbers", "OtherPatientIDs",
    "OtherPatientIDsSequence", "OtherPatientNames", "PatientComments",
    "MedicalRecordLocator", "AccessionNumber", "StudyID",
    "InstitutionName", "InstitutionAddress", "InstitutionalDepartmentName",
    "ReferringPhysicianName", "ReferringPhysicianAddress",
    "ReferringPhysicianTelephoneNumbers", "PerformingPhysicianName",
    "RequestingPhysician", "OperatorsName", "StationName", "DeviceSerialNumber",
})


class _ExtensionMismatch(ValueError):
    """File content does not match its extension."""


def _blank() -> np.ndarray:
    return np.zeros((SIZE, SIZE), dtype=np.uint8)


def _unreadable(error: str, src_format: str) -> StdImage:
    return StdImage(_blank(), "UNREADABLE", error, 0, src_format)


def _uint8_scale(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    finite = np.isfinite(values)
    if not finite.any():
        raise ValueError("no finite pixels")
    lo = float(values[finite].min())
    hi = float(values[finite].max())
    if hi <= lo:
        return np.zeros(values.shape, dtype=np.uint8)
    scaled = (values - lo) * (255.0 / (hi - lo))
    return np.nan_to_num(np.clip(scaled, 0, 255)).astype(np.uint8)


def has_dicom_signature(path: Path) -> bool:
    """True if the file carries the DICOM Part 10 signature ("DICM" at byte 128)."""
    try:
        with path.open("rb") as stream:
            header = stream.read(DICOM_MAGIC_OFFSET + len(DICOM_MAGIC))
    except OSError:
        return False
    return header[DICOM_MAGIC_OFFSET:] == DICOM_MAGIC


def strip_phi(dataset: object) -> int:
    """Delete identity-bearing elements (recursively) and private tags; return the count removed."""
    removed = 0
    for element in list(dataset):  # type: ignore[arg-type]
        if element.keyword in PHI_KEYWORDS or element.VR == "PN":
            del dataset[element.tag]  # type: ignore[index]
            removed += 1
        elif element.VR == "SQ" and element.value:
            for item in element.value:
                removed += strip_phi(item)
    before = len(dataset)  # type: ignore[arg-type]
    dataset.remove_private_tags()  # type: ignore[attr-defined]
    removed += before - len(dataset)  # type: ignore[arg-type]
    return removed


def _to_grayscale_2d(pixels: np.ndarray, samples_per_pixel: int) -> np.ndarray:
    if samples_per_pixel == 3 and pixels.ndim == 3 and pixels.shape[-1] == 3:
        return pixels.astype(np.float32).mean(axis=-1)
    if pixels.ndim == 3:
        if pixels.shape[0] != 1:
            raise ValueError("multi-frame DICOM is not supported")
        pixels = pixels[0]
    if pixels.ndim != 2:
        raise ValueError("DICOM pixel data must be two-dimensional")
    return pixels


def _read_dicom(path: Path) -> tuple[np.ndarray, int, int, int]:
    import pydicom
    from pydicom.pixels import apply_modality_lut, apply_voi_lut

    dataset = pydicom.dcmread(path, force=False)
    # Anonymise first: identifiers are gone before any pixel handling can fail or log.
    phi_removed = strip_phi(dataset)
    photometric = str(getattr(dataset, "PhotometricInterpretation", "")).upper()
    samples = int(getattr(dataset, "SamplesPerPixel", 1) or 1)
    pixels = _to_grayscale_2d(np.asarray(dataset.pixel_array), samples)
    height, width = pixels.shape
    if samples == 1:
        pixels = np.asarray(apply_modality_lut(pixels, dataset))
        if "VOILUTSequence" in dataset or "WindowCenter" in dataset:
            pixels = np.asarray(apply_voi_lut(pixels, dataset))
    image = _uint8_scale(pixels)
    if photometric == "MONOCHROME1":
        image = 255 - image
    return image, height, width, phi_removed


def _read_raster(path: Path, expected_format: str) -> tuple[np.ndarray, int, int]:
    with Image.open(path) as source:
        if source.format != expected_format:
            raise _ExtensionMismatch()
        image = ImageOps.exif_transpose(source)
        width, height = image.size
        if image.mode in {"I;16", "I;16B", "I;16L", "I", "F"}:
            pixels = _uint8_scale(np.asarray(image))
        else:
            pixels = np.asarray(image.convert("L"), dtype=np.uint8)
        return pixels, height, width


def _resize(pixels: np.ndarray) -> np.ndarray:
    image = Image.fromarray(np.ascontiguousarray(pixels, dtype=np.uint8))
    out = np.asarray(image.resize((SIZE, SIZE), Image.Resampling.BILINEAR), dtype=np.uint8)
    if out.shape != (SIZE, SIZE) or out.dtype != np.uint8:
        raise ValueError("standardised image is not uint8[512,512]")
    return out


def src_format_for(suffix: str) -> str:
    if suffix in DICOM_SUFFIXES:
        return "dicom"
    if suffix == ".png":
        return "png"
    if suffix in {".jpg", ".jpeg"}:
        return "jpg"
    return "unknown"


def standardise(path: str | Path) -> StdImage:
    """Decode one PNG/JPEG/DICOM to anonymised ``uint8[512,512]``; never raises.

    Format selection: ``.png``/``.jpg``/``.jpeg`` must contain that raster encoding
    (otherwise ``extension_mismatch``). Any other file (no extension or an unknown
    one) is decoded as DICOM if it carries the DICOM signature. ``.dcm``/``.dicom``
    are always attempted as DICOM so preamble-less files still decode.

    Error codes: ``file_not_found``, ``empty_file``, ``unsupported_format``,
    ``extension_mismatch``, ``decode_error:<ExceptionClass>``.
    """
    src_format = "unknown"
    try:
        source = Path(path)
        suffix = source.suffix.lower()
        src_format = src_format_for(suffix)
        if not source.is_file():
            return _unreadable("file_not_found", src_format)
        if source.stat().st_size == 0:
            return _unreadable("empty_file", src_format)

        if suffix in RASTER_SUFFIXES:
            try:
                pixels, orig_h, orig_w = _read_raster(source, RASTER_SUFFIXES[suffix])
            except _ExtensionMismatch:
                return _unreadable("extension_mismatch", src_format)
            except UnidentifiedImageError:
                if has_dicom_signature(source):
                    return _unreadable("extension_mismatch", src_format)
                raise
            phi_removed = 0
        elif suffix in DICOM_SUFFIXES or has_dicom_signature(source):
            src_format = "dicom"
            pixels, orig_h, orig_w, phi_removed = _read_dicom(source)
        else:
            return _unreadable("unsupported_format", src_format)

        return StdImage(_resize(pixels), "OK", None, phi_removed, src_format, orig_h, orig_w)
    except Exception as exc:  # noqa: BLE001 - corrupt-file robustness: never raise
        # Exception class only: never include a path, tag value or decoder message.
        return _unreadable(f"decode_error:{type(exc).__name__}", src_format)


def apply_clahe(img512: np.ndarray) -> np.ndarray:
    """Apply the preregistered CLAHE settings (clip 2.0, 8x8 tiles)."""
    import cv2

    if img512.shape != (SIZE, SIZE) or img512.dtype != np.uint8:
        raise ValueError("CLAHE expects uint8[512,512]")
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(img512)
