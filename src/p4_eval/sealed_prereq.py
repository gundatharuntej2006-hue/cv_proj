"""Sealed-run prerequisite record: frozen exclusions and eligible denominator for one split.

Format and review steps: docs/p4_sealed_prerequisites.md. The gate (``p4_eval.gate``) refuses
to issue a sealed-split token unless this record exists, validates against the C01 file that
will be scored, and its SHA-256 matches the value recorded at review time.

Error messages report counts only, never image IDs.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import tempfile
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from tbcore.paths import get_repo_root
from tbcore.validators import ContractValidationError, validate_c01_frame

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
    c01 = _read_c01(c01_path, rec["c01_sha256"])
    return _validate_exclusion_counts(rec, record_sha, c01, split)


def _read_c01(path: str | Path, expected_sha: str) -> pd.DataFrame:
    if not _HEX64.fullmatch(expected_sha):
        raise SealedPrerequisiteError("the approved C01 SHA-256 must be 64 lowercase hex")
    try:
        data = Path(path).read_bytes()
    except OSError as e:
        raise SealedPrerequisiteError("C01 file is missing or unreadable") from e
    if hashlib.sha256(data).hexdigest() != expected_sha:
        raise SealedPrerequisiteError("C01 file SHA-256 mismatch (split SHA check failed)")
    try:
        frame = pd.read_csv(io.BytesIO(data))
        # IDs stay text: pandas 3.1 turns an ID such as "NA" into NaN before converters run.
        frame["image_id"] = pd.read_csv(io.BytesIO(data), usecols=["image_id"], dtype=str,
                                        keep_default_na=False)["image_id"]
        c01 = validate_c01_frame(frame)
    except (ContractValidationError, ValueError) as e:
        raise SealedPrerequisiteError("C01 file is not a valid split manifest") from e
    if set(c01["split_version"]) != {"v1"}:
        raise SealedPrerequisiteError("C01 split_version is not 'v1' in every row")
    if c01["image_id"].str.strip().eq("").any():
        raise SealedPrerequisiteError("C01 contains blank image IDs")
    return c01


def _validate_exclusion_counts(rec: dict, record_sha: str, c01: pd.DataFrame, split: str) -> dict:
    errors = []
    ids = c01["image_id"]
    split_ids = set(ids[c01["split"] == split])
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

    return {"split": split, "exclusions_sha256": record_sha, "c01_sha256": rec["c01_sha256"],
            "frozen_at": rec["frozen_at"], "n_split_rows": rec["n_split_rows"],
            "n_viewer_excluded": len(viewer), "n_duplicate_excluded": len(dups),
            "eligible_denominator": rec["eligible_denominator"]}


def _read_csv(path: Path, label: str) -> tuple[pd.DataFrame, str]:
    try:
        data = path.read_bytes()
        rows = pd.read_csv(io.BytesIO(data), dtype=str, keep_default_na=False)
    except (OSError, ValueError) as e:
        raise SealedPrerequisiteError(f"{label} CSV is unreadable or invalid") from e
    return rows, hashlib.sha256(data).hexdigest()


def _require_columns(rows: pd.DataFrame, columns: tuple[str, ...], label: str) -> None:
    if not set(columns).issubset(rows.columns):
        raise SealedPrerequisiteError(f"{label} CSV needs columns {', '.join(columns)}")
    if any(rows[column].str.strip().eq("").any() for column in columns):
        raise SealedPrerequisiteError(f"{label} CSV has blank required fields")


def _exposed_groups(exposed: set[str], pairs: pd.DataFrame) -> dict[str, str]:
    """Map every connected duplicate to a directly exposed member of its group."""
    neighbors: dict[str, set[str]] = defaultdict(set)
    for left, right in zip(pairs["image_id"], pairs["duplicate_of"]):
        neighbors[left].add(right)
        neighbors[right].add(left)
    sources = {image_id: image_id for image_id in sorted(exposed)}
    pending = deque(sources)
    while pending:
        current = pending.popleft()
        for neighbor in sorted(neighbors[current] - sources.keys()):
            sources[neighbor] = sources[current]
            pending.append(neighbor)
    return sources


def build_exclusions_record(c01_path: Path, c01_sha256: str, split: str,
                            exposure_paths: list[Path], out: Path,
                            confirmed_duplicates: Path | None = None) -> dict:
    """Freeze reviewed image-level exposure and confirmed duplicate groups into a local record."""
    if split not in SUPPORTED_SPLITS:
        raise SealedPrerequisiteError("the exclusions builder requires a supported C01 sealed split")
    if not exposure_paths:
        raise SealedPrerequisiteError("supply at least one reviewed image-level exposure CSV")
    target = out.resolve()
    root = get_repo_root().resolve()
    if target.is_relative_to(root) and (target == root / "runs" or not target.is_relative_to(root / "runs")):
        raise SealedPrerequisiteError("keep exclusions under the gitignored runs directory or outside the repository")
    if out.exists() or out.is_symlink():
        raise SealedPrerequisiteError("the exclusions output already exists")

    c01 = _read_c01(c01_path, c01_sha256)
    all_ids = set(c01["image_id"])
    split_ids = set(c01.loc[c01["split"] == split, "image_id"])
    if not split_ids:
        raise SealedPrerequisiteError(f"approved C01 v1 has no {split} rows")

    exposed: set[str] = set()
    exposure_hashes = []
    for path in exposure_paths:
        rows, digest = _read_csv(path, "exposure")
        columns = ("image_id", "member") if "member" in rows.columns else ("image_id", "who", "what")
        _require_columns(rows, columns, "exposure")
        exposed.update(rows["image_id"])
        exposure_hashes.append(digest)
    unknown = exposed - all_ids
    if unknown:
        raise SealedPrerequisiteError(f"{len(unknown)} exposure image(s) are outside the approved C01")

    pair_columns = ("image_id", "duplicate_of")
    pairs = pd.DataFrame(columns=list(pair_columns))
    duplicates_sha = None
    if confirmed_duplicates is not None:
        pairs, duplicates_sha = _read_csv(confirmed_duplicates, "confirmed duplicate")
        _require_columns(pairs, pair_columns, "confirmed duplicate")
        unknown = (set(pairs["image_id"]) | set(pairs["duplicate_of"])) - all_ids
        if unknown:
            raise SealedPrerequisiteError(f"{len(unknown)} confirmed duplicate image(s) are outside the approved C01")
        if pairs["image_id"].eq(pairs["duplicate_of"]).any():
            raise SealedPrerequisiteError("confirmed duplicate CSV contains a self-reference")

    sources = _exposed_groups(exposed, pairs)
    direct_ids = split_ids & exposed
    duplicate_ids = (split_ids & sources.keys()) - direct_ids
    excluded = len(direct_ids) + len(duplicate_ids)
    rec = {
        "record_type": RECORD_TYPE, "format_version": FORMAT_VERSION, "split": split,
        "c01_version": "v1", "c01_sha256": c01_sha256,
        "frozen_at": datetime.now(timezone.utc).isoformat(),
        "viewer_exclusions": [{"image_id": i, "reason": "Reviewed image-level exposure"}
                              for i in sorted(direct_ids)],
        "duplicate_exclusions": [{"image_id": i, "duplicate_of": sources[i],
                                  "reason": "Confirmed duplicate of an exposed image"}
                                 for i in sorted(duplicate_ids)],
        "n_split_rows": len(split_ids), "n_excluded": excluded,
        "eligible_denominator": len(split_ids) - excluded,
        "source_sha256": {"exposure_csvs": sorted(set(exposure_hashes)),
                          "confirmed_duplicates_csv": duplicates_sha},
    }
    data = (json.dumps(rec, indent=2) + "\n").encode("utf-8")
    digest = hashlib.sha256(data).hexdigest()
    summary = _validate_exclusion_counts(rec, digest, c01, split)
    tmp = None
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=out.parent, prefix=".exclusions-", delete=False) as staged:
            tmp = Path(staged.name)
            staged.write(data)
            staged.flush()
            os.fsync(staged.fileno())
        os.link(tmp, out)
    except FileExistsError as e:
        raise SealedPrerequisiteError("the exclusions output already exists") from e
    except OSError as e:
        raise SealedPrerequisiteError("could not publish the local exclusions record") from e
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    return summary
