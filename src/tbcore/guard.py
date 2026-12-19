"""Sealed-split guard enforcing no-test-tuning governance on test and OOD datasets."""

import json
import os
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
from tbcore.paths import get_repo_root, resolve_path

SEALED_SPLITS = {"internal_test", "challenge_test", "external_test"}
SEALED_ROLES = {"ood_eval"}

# The P4 gate (p4_eval.gate.issue_token) appends one JSON line with these fields to AUDIT_NAME,
# in the token folder, before it writes the token. A token without its line was not gate-issued.
AUDIT_NAME = "gate_audit.jsonl"
AUDIT_FIELDS = ("token_id", "split", "issued_at", "git_sha",
                "c01_sha256", "exclusions_sha256", "decisions_hash")


@dataclass
class _ActiveClaim:
    dataset: str
    split: str
    token_dir: Path
    token: dict
    active: bool = True


_active_claim: ContextVar[_ActiveClaim | None] = ContextVar("active_sealed_claim", default=None)


def in_sealed_scope(dataset: str, split: str, *, token_dir: Path | None = None,
                    token: dict | None = None) -> bool:
    """Check the live claim, optionally binding it to the exact token and directory."""
    claim = _active_claim.get()
    return (claim is not None and claim.active and (claim.dataset, claim.split) == (dataset, split)
            and (token_dir is None or claim.token_dir == Path(token_dir).resolve())
            and (token is None or claim.token is token))


@contextmanager
def claimed_split_scope(dataset: str, split: str, token_dir: Path, *, expected_token_fields: dict):
    """Consume a gate token and grant access for the lifetime of this execution scope."""
    if split not in SEALED_SPLITS:
        raise ValueError("Not a sealed split")
    root = Path(token_dir).resolve()
    check_split_access(split, token_dir=root, expected_token_fields=expected_token_fields)
    token = json.loads((root / f"token_{split}.json").read_text(encoding="utf-8"))
    claim = _ActiveClaim(dataset, split, root, token)
    context = _active_claim.set(claim)
    try:
        yield token
    finally:
        claim.active = False
        _active_claim.reset(context)


class SealedSplitAccessError(PermissionError):
    """Raised when attempting to access sealed test data without an active unlock token."""
    pass


def check_split_access(
    split_name: str,
    role: Optional[str] = None,
    purpose: Optional[str] = None,
    token_dir: Optional[Path] = None,
    consume_token: bool = True,
    *,
    expected_token_fields: Optional[dict] = None,
) -> bool:
    """
    Checks whether access to a given dataset split or role is permitted under governance rules.
    
    Rules:
    - 'train', 'development', 'calibration' splits and unsealed roles are always accessible.
    - If purpose == 'dedup', image loading without labels is permitted for all splits.
    - Sealed splits ('internal_test', 'challenge_test', 'external_test') and role 'ood_eval'
      strictly require a valid, unconsumed single-use token issued by the P4 gate.
    - Expected token fields are checked on the audited token before the single-use claim.
    """
    # Exemption for dedup purpose (images only, no labels)
    if purpose == "dedup":
        return True

    is_sealed = (split_name in SEALED_SPLITS) or (role in SEALED_ROLES)
    if not is_sealed:
        return True

    target_key = role if (role in SEALED_ROLES) else split_name

    # Look for gate token
    if token_dir is None:
        token_dir = resolve_path("artifacts/p4/gate")

    token_file = token_dir / f"token_{target_key}.json"
    if not token_file.exists():
        raise SealedSplitAccessError(
            f"Access to sealed split/role '{target_key}' is blocked. "
            f"No gate token found at {token_file}. "
            f"Run 'python -m p4_eval.gate unlock {target_key}' after locking all decisions D01-D24 and recording the sealed-run prerequisites (docs/p4_sealed_prerequisites.md)."
        )

    try:
        with open(token_file, "r", encoding="utf-8") as f:
            token_data = json.load(f)
    except Exception as e:
        raise SealedSplitAccessError(f"Failed to read gate token {token_file}: {e}")

    if token_data.get("split") != target_key:
        raise SealedSplitAccessError(
            f"Token mismatch: token is for '{token_data.get('split')}', requested '{target_key}'."
        )

    # The claim file is the atomic record of consumption: it is created with O_EXCL, so of
    # several concurrent consumers exactly one succeeds. The JSON flag is updated after it.
    claim_file = token_file.with_name(token_file.name + ".consumed")
    if token_data.get("consumed", False) or claim_file.exists():
        raise SealedSplitAccessError(
            f"Gate token for '{target_key}' has already been consumed at {token_data.get('consumed_at')}."
        )

    require_gate_audit_line(token_dir, token_data, target_key)
    for field, expected in (expected_token_fields or {}).items():
        actual = token_data.get(field)
        if type(actual) is not type(expected) or actual != expected:
            raise SealedSplitAccessError(f"P4 gate token does not match the scorer's {field}.")

    if consume_token:
        consumed_at = datetime.now(timezone.utc).isoformat()
        try:
            fd = os.open(claim_file, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            raise SealedSplitAccessError(
                f"Gate token for '{target_key}' was consumed by a concurrent attempt."
            )
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(consumed_at + "\n")
        token_data["consumed"] = True
        token_data["consumed_at"] = consumed_at
        # Replace, not rewrite in place: a crash mid-write must not leave an unreadable token,
        # since the claimed token is what proves a challenge submission was paid for.
        tmp = token_file.with_name(f".{token_file.name}.{os.getpid()}.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(token_data, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, token_file)

    return True


def require_gate_audit_line(token_dir: Path, token_data: dict, target_key: str) -> None:
    """Refuse a token that has no exactly matching line in the gate audit next to it.

    A hand-written token file has no such line; a missing or unreadable audit refuses too."""
    audit_path = Path(token_dir) / AUDIT_NAME
    try:
        lines = audit_path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as e:
        raise SealedSplitAccessError(
            f"Gate token for '{target_key}' refused: the gate audit {audit_path} is missing or "
            f"unreadable ({type(e).__name__}). Only 'python -m p4_eval.gate unlock' issues tokens.")
    record = {k: token_data.get(k) for k in AUDIT_FIELDS}
    missing = [k for k, v in record.items() if not isinstance(v, str) or not v]
    if missing:
        raise SealedSplitAccessError(
            f"Gate token for '{target_key}' refused: it lacks the issuer fields "
            f"{', '.join(missing)}. Only 'python -m p4_eval.gate unlock' issues tokens.")
    for n, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
        except ValueError:
            entry = None
        if not isinstance(entry, dict):
            raise SealedSplitAccessError(
                f"Gate token for '{target_key}' refused: line {n} of {audit_path} is unreadable.")
        if all(entry.get(k) == v for k, v in record.items()):
            return
    raise SealedSplitAccessError(
        f"Gate token for '{target_key}' refused: no line in {audit_path} matches its token_id, "
        f"split and recorded hashes, so it was not issued by the P4 gate.")
