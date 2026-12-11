"""Sealed-run prerequisite record: frozen exclusions and eligible denominator for one split.

Format and review steps: docs/p4_sealed_prerequisites.md. The gate (``p4_eval.gate``) refuses
to issue a sealed-split token unless this record exists, validates against the C01 file that
will be scored, and its SHA-256 matches the value recorded at review time.

Error messages report counts only, never image IDs.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

from tbcore.hashing import file_sha256
from tbcore.validators import ContractValidationError, validate_c01_splits

RECORD_TYPE = "p4_sealed_exclusions"
FORMAT_VERSION = 1
# Only C01 splits are covered. external_test / ood_eval need their own manifest rules first.
SUPPORTED_SPLITS = ("internal_test", "challenge_test")
REQUIRED_FIELDS = ("record_type", "format_version", "split", "c01_version", "c01_sha256",
                   "frozen_at", "viewer_exclusions", "duplicate_exclusions",
                   "n_split_rows", "n_excluded", "eligible_denominator")
_HEX64 = re.compile(r"[0-9a-f]{64}")


class SealedPrerequisiteError(Exception):
    """The sealed-run prerequisite record is missing, malformed or inconsistent."""


def _is_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _parse_utc(text) -> datetime | None:
    if not isinstance(text, str):
        return None
    try:
        ts = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    return ts if ts.tzinfo is not None else None


def _entry_errors(entries, name: str, extra_key: str | None) -> list[str]:
    if not isinstance(entries, list):
        return [f"{name} must be a list"]
    errors = []
    for pos, entry in enumerate(entries):
        keys = ("image_id", "reason") + ((extra_key,) if extra_key else ())
        if not isinstance(entry, dict) or any(
                not isinstance(entry.get(k), str) or not entry.get(k).strip() for k in keys):
            errors.append(f"{name}[{pos}] needs non-empty string fields {list(keys)}")
    return errors


def load_exclusions_record(record_path: str | Path, split: str, *,
                           expected_sha256: str | None = None,
                           now: datetime | None = None) -> tuple[dict, str]:
    """Load the record and hash the same bytes that were parsed, without reading C01."""
    if split not in SUPPORTED_SPLITS:
        raise SealedPrerequisiteError(
            f"no sealed prerequisite format is defined for '{split}'; "
            f"supported: {', '.join(SUPPORTED_SPLITS)}")
    try:
        record_bytes = Path(record_path).read_bytes()
    except FileNotFoundError as e:
        raise SealedPrerequisiteError("exclusions record not found") from e
    except OSError as e:
        raise SealedPrerequisiteError("exclusions record is unreadable") from e
    record_sha = hashlib.sha256(record_bytes).hexdigest()
    if expected_sha256 is not None and record_sha != expected_sha256:
        raise SealedPrerequisiteError(
            "exclusions record SHA-256 does not match the recorded value; the file changed "
            "after review")
    try:
        rec = json.loads(record_bytes.decode("utf-8"))
    except ValueError as e:
        raise SealedPrerequisiteError("exclusions record is not valid JSON") from e
    if not isinstance(rec, dict):
        raise SealedPrerequisiteError("exclusions record must be a JSON object")

    errors = [f"missing field '{k}'" for k in REQUIRED_FIELDS if k not in rec]
    if errors:
        raise SealedPrerequisiteError("; ".join(errors))
    if rec["record_type"] != RECORD_TYPE or rec["format_version"] != FORMAT_VERSION:
        errors.append(f"record_type/format_version must be {RECORD_TYPE!r}/{FORMAT_VERSION}")
    if rec["split"] != split:
        errors.append(f"record is for split other than '{split}'")
    if rec["c01_version"] != "v1":
        errors.append("c01_version must be 'v1'")
    if not isinstance(rec["c01_sha256"], str) or not _HEX64.fullmatch(rec["c01_sha256"]):
        errors.append("c01_sha256 must be 64 lowercase hex")
    frozen = _parse_utc(rec["frozen_at"])
    now = now or datetime.now(timezone.utc)
    if frozen is None:
        errors.append("frozen_at must be an ISO-8601 timestamp with a timezone")
    elif frozen > now:
        errors.append("frozen_at is in the future")
    errors += _entry_errors(rec["viewer_exclusions"], "viewer_exclusions", None)
    errors += _entry_errors(rec["duplicate_exclusions"], "duplicate_exclusions", "duplicate_of")
    for k in ("n_split_rows", "n_excluded", "eligible_denominator"):
        if not _is_int(rec[k]) or rec[k] < 0:
            errors.append(f"{k} must be a non-negative integer")
    if errors:
        raise SealedPrerequisiteError("; ".join(errors))

    return rec, record_sha


def validate_exclusions_record(record_path: str | Path, c01_path: str | Path, split: str,
                               expected_sha256: str | None, now: datetime | None = None) -> dict:
    """Validate the record against C01; return a summary (SHA-256s and counts, no IDs)."""
    if not expected_sha256 or not _HEX64.fullmatch(expected_sha256):
        raise SealedPrerequisiteError(
            "the reviewed SHA-256 of the exclusions record must be supplied (64 lowercase hex)")
    rec, record_sha = load_exclusions_record(record_path, split, expected_sha256=expected_sha256,
                                            now=now)
    c01_path = Path(c01_path)
    if not c01_path.is_file():
        raise SealedPrerequisiteError(f"C01 file not found: {c01_path}")
    c01_sha = file_sha256(c01_path)
    if c01_sha != rec["c01_sha256"]:
        raise SealedPrerequisiteError(
            "C01 file SHA-256 does not match the exclusions record (split SHA check failed)")
    try:
        c01 = validate_c01_splits(c01_path)
    except ContractValidationError as e:
        raise SealedPrerequisiteError(f"C01 file is invalid: {e}") from e
    errors = []
    if set(c01["split_version"].astype(str)) != {"v1"}:
        errors.append("C01 split_version is not 'v1' in every row")

    ids = c01["image_id"].astype(str)
    split_ids = set(ids[c01["split"].astype(str) == split])
    all_ids = set(ids)
    viewer = [e["image_id"] for e in rec["viewer_exclusions"]]
    dups = [e["image_id"] for e in rec["duplicate_exclusions"]]
    excluded = viewer + dups
    if len(set(excluded)) != len(excluded):
        errors.append(f"{len(excluded) - len(set(excluded))} image(s) are listed more than once")
    outside = sum(1 for i in set(excluded) if i not in split_ids)
    if outside:
        errors.append(f"{outside} excluded image(s) are not {split} rows of this C01")
    unknown_kept = sum(1 for e in rec["duplicate_exclusions"] if e["duplicate_of"] not in all_ids)
    if unknown_kept:
        errors.append(f"{unknown_kept} duplicate_of reference(s) are not in this C01")
    if rec["n_split_rows"] != len(split_ids):
        errors.append(f"n_split_rows is {rec['n_split_rows']} but C01 has {len(split_ids)} {split} rows")
    if rec["n_excluded"] != len(set(excluded)):
        errors.append(f"n_excluded is {rec['n_excluded']} but {len(set(excluded))} images are listed")
    if rec["eligible_denominator"] != len(split_ids) - len(split_ids & set(excluded)):
        errors.append("eligible_denominator != n_split_rows - n_excluded")
    if errors:
        raise SealedPrerequisiteError("; ".join(errors))

    return {"split": split, "exclusions_sha256": record_sha, "c01_sha256": c01_sha,
            "frozen_at": rec["frozen_at"], "n_split_rows": rec["n_split_rows"],
            "n_viewer_excluded": len(viewer), "n_duplicate_excluded": len(dups),
            "eligible_denominator": rec["eligible_denominator"]}
