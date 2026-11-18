"""Safe, metadata-free conversion of supported radiographs to uint8 grayscale."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from p1_data.types import StdImage

SIZE = 512
SUPPORTED = {".png", ".jpg", ".jpeg", ".dcm", ".dicom"}
PHI_KEYWORDS = {
    "PatientName", "PatientID", "IssuerOfPatientID", "PatientBirthDate",
    "PatientBirthTime", "PatientAddress", "PatientTelephoneNumbers",
    "OtherPatientIDs", "OtherPatientNames", "AccessionNumber", "InstitutionName",
    "InstitutionAddress", "ReferringPhysicianName", "PerformingPhysicianName",
    "OperatorsName", "StudyID", "MedicalRecordLocator",
}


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


def _count_phi_elements(dataset: object) -> int:
    """Count identity-bearing DICOM elements; no source metadata is returned or saved."""
    count = 0
    for element in list(dataset):  # type: ignore[arg-type]
        if element.keyword in PHI_KEYWORDS or element.VR == "PN":
            count += 1
        elif element.VR == "SQ":
            count += sum(_count_phi_elements(item) for item in element.value)
    return count


def _read_dicom(path: Path) -> tuple[np.ndarray, int, int, int]:
    try:
        import pydicom
        try:
            from pydicom.pixels import apply_modality_lut, apply_voi_lut
        except ImportError:  # pydicom 2.x compatibility
            from pydicom.pixel_data_handlers.util import apply_modality_lut, apply_voi_lut
    except ImportError as exc:
        raise RuntimeError("pydicom is required to read DICOM files") from exc

    dataset = pydicom.dcmread(path, force=False)
    phi_count = _count_phi_elements(dataset)
    pixels = np.asarray(dataset.pixel_array)
    if pixels.ndim == 3:
        if pixels.shape[0] != 1:
            raise ValueError("multi-frame DICOM is not supported")
        pixels = pixels[0]
    if pixels.ndim != 2:
        raise ValueError("DICOM pixel data must be two-dimensional")
    height, width = pixels.shape
    pixels = np.asarray(apply_modality_lut(pixels, dataset))
    if hasattr(dataset, "VOILUTSequence") or hasattr(dataset, "WindowCenter"):
        pixels = np.asarray(apply_voi_lut(pixels, dataset))
    image = _uint8_scale(pixels)
    if str(getattr(dataset, "PhotometricInterpretation", "")).upper() == "MONOCHROME1":
        image = 255 - image
    return image, height, width, phi_count


def _read_raster(path: Path) -> tuple[np.ndarray, int, int]:
    with Image.open(path) as source:
        expected = ".png" if source.format == "PNG" else ".jpg" if source.format == "JPEG" else None
        if expected != path.suffix.lower() and not (expected == ".jpg" and path.suffix.lower() == ".jpeg"):
            raise ValueError("file extension does not match raster encoding")
        image = ImageOps.exif_transpose(source)
        width, height = image.size
        if image.mode in {"I;16", "I", "F"}:
            pixels = _uint8_scale(np.asarray(image))
            image = Image.fromarray(pixels, mode="L")
        else:
            image = image.convert("L")
        return np.asarray(image, dtype=np.uint8), height, width


def standardise(path: str | Path) -> StdImage:
    """Decode one PNG/JPEG/DICOM without persisting DICOM metadata.

    Errors intentionally omit the path and exception message so filenames or
    decoder details cannot leak patient identifiers into logs.
    """
    source = Path(path)
    suffix = source.suffix.lower()
    if suffix not in SUPPORTED:
        return StdImage(np.zeros((SIZE, SIZE), np.uint8), "UNREADABLE", "unsupported_format", 0, "unknown")
    try:
        if suffix in {".dcm", ".dicom"}:
            pixels, orig_h, orig_w, phi_count = _read_dicom(source)
            src_format = "dicom"
        else:
            pixels, orig_h, orig_w = _read_raster(source)
            phi_count = 0
            src_format = "png" if suffix == ".png" else "jpg"
        resized = Image.fromarray(pixels, mode="L").resize((SIZE, SIZE), Image.Resampling.BILINEAR)
        return StdImage(np.asarray(resized, dtype=np.uint8), "OK", None, phi_count, src_format, orig_h, orig_w)
    except Exception as exc:
        # Exception class only: never include a path, tag value, or decoder message.
        return StdImage(np.zeros((SIZE, SIZE), np.uint8), "UNREADABLE", f"decode_error:{type(exc).__name__}", 0, src_format_for(suffix))


def src_format_for(suffix: str) -> str:
    if suffix in {".dcm", ".dicom"}:
        return "dicom"
    if suffix == ".png":
        return "png"
    if suffix in {".jpg", ".jpeg"}:
        return "jpg"
    return "unknown"


def apply_clahe(img512: np.ndarray) -> np.ndarray:
    """Apply the preregistered CLAHE settings (clip 2.0, 8×8 tiles)."""
    import cv2

    if img512.shape != (SIZE, SIZE) or img512.dtype != np.uint8:
        raise ValueError("CLAHE expects uint8[512,512]")
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(img512)
