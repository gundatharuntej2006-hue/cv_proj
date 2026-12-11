"""P3-04: data paths, detector preprocessing candidates and the sealed-split guard.

Real releases resolve their contract files through P1's release index.
Explicit study candidates and fixture defaults remain provisional.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
PROVISIONAL_MARGIN = 0.10
PROVISIONAL_CLAHE = False
MARGINS = (0.0, 0.05, 0.10, 0.15)
INPUT_SIZES = (512, 640)

OPEN_SPLITS = ("train", "development", "calibration")
SEALED_SPLITS = ("internal_test", "challenge_test", "external_test")
NEVER_SPLITS = ("excluded_duplicate",)
C04_MANIFESTS = {version: f"data/processed/{version}/manifest.parquet" for version in ("v0", "v1")}
D24_FILE = "p3_detector_preprocessing.json"
RELEASE_INDEX = "data/releases/tbx11k.json"
MOCK_INDEX_FORMAT = "P1 release index, DRAFT TA-34/35 v3 (not approved)"


class SealedSplitError(PermissionError):
    """Raised when a sealed split is requested without the gate's unlock token."""


@dataclass(frozen=True)
class DetectorPreprocessing:
    """An explicit provisional candidate. A missing margin means full image."""

    margin: float | None
    clahe: bool

    def __post_init__(self) -> None:
        if self.margin is not None and (isinstance(self.margin, bool) or self.margin not in MARGINS):
            raise ValueError(f"lung crop margin must be one of {MARGINS}")
        if not isinstance(self.clahe, bool):
            raise ValueError("candidate CLAHE must be true or false")


def check_split(split: str, dataset: str = "tbx11k") -> None:
    """Allow open splits; sealed splits only if tbcore.guard says so. Fails closed."""
    if split in OPEN_SPLITS:
        return
    if split in SEALED_SPLITS:
        from p3_ops import _tbcore_adapter
        try:                                   # tbcore.guard raises if no single-use token exists (README 4.1)
            _tbcore_adapter.require_unlocked(split=split, dataset=dataset, purpose="p3_det")
        except _tbcore_adapter.TbcoreUnavailable as e:   # guard unreachable: refuse (fail closed)
            raise SealedSplitError(f"split '{split}' is sealed and the tbcore guard is not available ({e}); "
                                   "refusing") from None
        except PermissionError as e:
            raise SealedSplitError(f"split '{split}' is sealed: {e}") from e
        return
    raise SealedSplitError(f"split '{split}' may not be loaded by the detector adapter")


@dataclass(frozen=True)
class C01Snapshot:
    """The exact split CSV bytes checked against P1's published digest."""

    path: Path
    sha256: str
    content: bytes = field(repr=False)

    @classmethod
    def verify(cls, path: Path, expected: str) -> "C01Snapshot":
        content, digest = _verified_bytes(path, expected, "C01")
        return cls(path, digest, content)


def _verified_bytes(path: Path, expected: str, contract: str) -> tuple[bytes, str]:
    if not re.fullmatch(r"[0-9a-fA-F]{64}", expected):
        raise ValueError(f"{contract} SHA-256 must contain exactly 64 hexadecimal characters")
    content = path.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    if digest != expected.lower():
        raise ValueError(f"{contract} SHA-256 mismatch: expected {expected.lower()}, found {digest}")
    return content, digest


@dataclass(frozen=True)
class C04Snapshot:
    """The exact C04 manifest bytes checked against P1's published digest."""

    version: str
    sha256: str
    content: bytes = field(repr=False)

    @classmethod
    def verify(cls, root: Path, version: str, expected: str) -> "C04Snapshot":
        content, digest = _verified_bytes(root / C04_MANIFESTS[version], expected, "C04")
        return cls(version, digest, content)


@dataclass(frozen=True)
class ReleaseIndex:
    path: Path
    sha256: str
    files: dict
    other_files: tuple[str, ...] = ()       # declared non-data files in an extract (NOTICE, hash manifest)

    @classmethod
    def load(cls, path: Path, *, mock_release_id: str | None = None) -> "ReleaseIndex":
        raw = path.read_bytes()
        record = json.loads(raw)
        if mock_release_id is not None:
            if (not isinstance(record, dict) or record.get("format") != MOCK_INDEX_FORMAT
                    or record.get("release_id") != mock_release_id or record.get("mock") is not True
                    or record.get("status") != "provisional"):
                raise ValueError(f"{path}: expected the selected provisional mock release")
            return cls(path, hashlib.sha256(raw).hexdigest(), cls._mock_files(record, path))
        if (not isinstance(record, dict) or record.get("format") != "tbx11k_release_v1"
                or record.get("mock") is True):
            raise ValueError(f"{path}: expected release index format tbx11k_release_v1")
        files = record.get("files")
        if not isinstance(files, dict):
            raise ValueError(f"{path}: expected a files mapping")
        other = record.get("other_files", [])
        if not isinstance(other, list) or not all(isinstance(item, str) and item for item in other):
            raise ValueError(f"{path}: other_files must be a list of relative paths")
        return cls(path, hashlib.sha256(raw).hexdigest(), files, tuple(other))

    @staticmethod
    def _mock_files(record: dict, path: Path) -> dict:
        entries = record.get("entries")
        if not isinstance(entries, list):
            raise ValueError(f"{path}: expected a mock entries list")
        files = {}
        for item in entries:
            if not isinstance(item, dict):
                raise ValueError(f"{path}: invalid mock entry")
            contract, split, margin = (item.get(key) for key in ("contract", "split", "margin"))
            if contract in ("C01", "C02", "C04", "C05") and split is None and margin is None:
                key = contract.lower()
            elif contract == "C06" and split in OPEN_SPLITS:
                if margin == "full":
                    key = f"c06.{split}.full"
                elif not isinstance(margin, bool) and margin in MARGINS:
                    key = f"c06.{split}.m{margin:.2f}"
                else:
                    raise ValueError(f"{path}: invalid C06 mock margin {margin!r}")
            else:
                raise ValueError(f"{path}: invalid mock contract {contract!r} for split {split!r}")
            if key in files:
                raise ValueError(f"{path}: duplicate mock entry {key}")
            files[key] = item
        return files

    def entry(self, root: Path, key: str) -> tuple[Path, str]:
        entry = self.files.get(key)
        if not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
            raise ValueError(f"{self.path}: missing release file {key}")
        rel = Path(entry["path"])
        path = (root / rel).resolve()
        if rel.anchor or not path.is_relative_to(root.resolve()) or path == root.resolve():
            raise ValueError(f"{self.path}: {key} must be a file under the P1 data root")
        digest = entry.get("sha256")
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", digest):
            raise ValueError(f"{self.path}: invalid SHA-256 for {key}")
        return path, digest


@dataclass(frozen=True)
class DataPaths:
    root: Path
    c01: C01Snapshot | None = None
    c04: C04Snapshot | None = None
    release: ReleaseIndex | None = None

    @classmethod
    def default(cls, *, root: Path | None = None, require_release: bool = False) -> "DataPaths":
        base = Path(root or os.environ.get("TB_DATA_ROOT", REPO))
        if os.environ.get("TB_MOCK") == "1":
            if require_release:
                raise ValueError("A real P1 release cannot be loaded in mock mode")
            root = base / "mock"
            current = root / "data/releases/CURRENT"
            if not current.is_file():
                return cls(root)
            release_id = current.read_text(encoding="ascii").strip()
            if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", release_id):
                raise ValueError(f"{current}: invalid mock release ID")
            index = current.with_name(f"{release_id}.json")
            return cls(root, release=ReleaseIndex.load(index, mock_release_id=release_id))
        configured = os.environ.get("TB_P1_RELEASE_INDEX")
        index = Path(configured) if configured else base / RELEASE_INDEX
        if configured or require_release or index.is_file():
            return cls(base, release=ReleaseIndex.load(index))
        return cls(base)

    def _path(self, key: str, fixture_path: str) -> Path:
        if self.release is not None:
            return self.release.entry(self.root, key)[0]
        return self.root / fixture_path

    def source_bytes(self, key: str, path: Path) -> bytes:
        if self.release is None:
            return path.read_bytes()
        indexed_path, digest = self.release.entry(self.root, key)
        return _verified_bytes(indexed_path, digest, key)[0]

    @property
    def splits(self) -> Path:
        if self.c01 is not None:
            return self.c01.path
        return self._path("c01", "data/splits/tbx11k_splits_v1.csv")

    def open_splits(self):
        if self.c01 is not None:
            return io.StringIO(self.c01.content.decode("utf-8-sig"), newline="")
        if self.release is not None:
            return io.StringIO(self.source_bytes("c01", self.splits).decode("utf-8-sig"), newline="")
        return self.splits.open(newline="")

    @property
    def manifest(self) -> Path:
        return self._path("c04", C04_MANIFESTS[self.c04.version if self.c04 is not None else "v1"])

    def manifest_source(self) -> Path | io.BytesIO:
        if self.c04 is not None:
            return io.BytesIO(self.c04.content)
        return self.parquet_source("c04", self.manifest)

    @property
    def lung_roi(self) -> Path:
        return self._path("c05", "data/processed/v1/lung_roi.parquet")

    def parquet_source(self, key: str, path: Path) -> Path | io.BytesIO:
        return io.BytesIO(self.source_bytes(key, path)) if self.release is not None else path

    def full_boxes(self, split: str) -> Path:
        return self._path(f"c06.{split}.full", f"data/boxes/v1/coco_{split}_full.json")

    def coco(self, split: str, margin: float) -> Path:
        return self._path(f"c06.{split}.m{margin:.2f}", f"data/boxes/v1/coco_{split}_m{margin:.2f}.json")


def resolve_preprocessing(margin: float | None = None, clahe: bool | None = None,
                          decisions_dir: Path | None = None) -> tuple[float | None, bool, bool]:
    """Return (margin, clahe, provisional) for the detector only."""
    from ..decisions import reviewed_lock_problem

    ddir = decisions_dir or Path(os.environ.get("TB_DECISIONS_DIR", REPO / "decisions"))
    path = ddir / D24_FILE
    record = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if record.get("locked") is True:
        problem = reviewed_lock_problem(path)
        if problem:
            raise ValueError(problem)
        value = record["value"]
        view, locked_margin, locked_clahe = value.get("view"), value.get("margin"), value.get("clahe")
        if record.get("decision_id") != "D24" or "margin" not in value or (
            view != ("full" if locked_margin is None else "lung")
        ):
            raise ValueError("Invalid D24 detector view or margin")
        DetectorPreprocessing(locked_margin, locked_clahe)
        if (margin is not None and margin != locked_margin) or (clahe is not None and clahe != locked_clahe):
            raise ValueError("Explicit detector settings conflict with locked D24")
        return locked_margin, locked_clahe, False
    candidate = DetectorPreprocessing(PROVISIONAL_MARGIN if margin is None else margin,
                                      PROVISIONAL_CLAHE if clahe is None else clahe)
    warnings.warn("PROVISIONAL detector preprocessing: D24 is not locked", stacklevel=2)
    return candidate.margin, candidate.clahe, True
