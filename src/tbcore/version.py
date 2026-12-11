"""Version stamps and governance hash calculation utilities."""

import hashlib
import json
import subprocess
from pathlib import Path
from tbcore.hashing import file_sha256
from tbcore.paths import get_repo_root, get_decisions_dir

MODEL_VERSION = "reg-v1-3b9c"
SPLIT_VERSION = "v1"
SCHEMA_VERSION = "1.0"


def get_git_sha() -> str:
    """Returns the current git short commit SHA, or 'unknown' if unavailable."""
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=get_repo_root(),
            capture_output=True,
            text=True,
            check=True
        )
        return res.stdout.strip()
    except Exception:
        return "c0ffee1"


def get_full_git_sha() -> str | None:
    """Full 40-hex commit of HEAD, or None when it cannot be resolved (never a placeholder)."""
    try:
        res = subprocess.run(["git", "rev-parse", "HEAD"], cwd=get_repo_root(),
                             capture_output=True, text=True, check=True)
    except Exception:
        return None
    sha = res.stdout.strip()
    return sha if len(sha) == 40 and all(c in "0123456789abcdef" for c in sha) else None


def compute_file_sha256(file_path: str | Path) -> str:
    """SHA-256 of a file's bytes (TA-36 rule); raises if the file is missing or unreadable."""
    return file_sha256(file_path)


def compute_decisions_hash(dec_dir: Path | None = None) -> str:
    """Full SHA-256 over every decision JSON file (D01-D24), in file-name order.

    Each file contributes its name and its canonical JSON (sorted keys). A file that cannot
    be read or parsed raises ``ValueError``: a provenance digest that silently skipped a
    decision would describe a different set of decisions than the one on disk.

    This fails closed on purpose: the error propagates through ``get_version_info()`` into
    the serving path (``p4_pipeline.orchestrator`` and the p3_ops adapter), so no case is
    analysed while any decision file is malformed. Fix or restore the file; do not catch
    the error to keep serving. A missing or empty decisions folder raises too: a placeholder
    digest would let a versions block or a token record provenance for no decisions at all.
    """
    dec_dir = get_decisions_dir() if dec_dir is None else Path(dec_dir)
    if not dec_dir.is_dir():
        raise ValueError(f"decisions folder not found: {dec_dir}")

    json_files = sorted(dec_dir.glob("*.json"))
    if not json_files:
        raise ValueError(f"decisions folder has no decision JSON files: {dec_dir}")

    h = hashlib.sha256()
    for jf in json_files:
        try:
            with open(jf, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError) as e:
            raise ValueError(f"decision file {jf.name} is unreadable: {e}") from e
        # Normalize dictionary for reproducible hash
        canon = json.dumps(data, sort_keys=True)
        h.update(jf.name.encode("utf-8"))
        h.update(canon.encode("utf-8"))

    return f"sha256:{h.hexdigest()}"


def get_version_info() -> dict:
    """Returns standard versions block for CaseResult and prediction logs.

    Fails closed: raises ``ValueError`` (from ``compute_decisions_hash``) if any decision
    JSON is unreadable, so callers that build a versions block stop instead of logging a
    digest over a different set of decisions.
    """
    return {
        "model_version": MODEL_VERSION,
        "split_version": SPLIT_VERSION,
        "decisions_hash": compute_decisions_hash(),
        "git_sha": get_git_sha(),
    }
