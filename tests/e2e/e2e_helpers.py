"""Black-box helpers for tests/e2e: run the team CLIs in a fresh process, as the docs tell people to."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tests"))


def cli(*args: str, cwd: Path | None = None, src: Path | None = None, timeout: int = 900,
        env: dict | None = None) -> subprocess.CompletedProcess:
    """``py -3 -m <module> ...`` (or ``py -3 <script> ...``) with ``src`` on PYTHONPATH and no TB_* overrides."""
    base = {k: v for k, v in os.environ.items() if not k.startswith("TB_")}
    base["PYTHONPATH"] = str(src or REPO / "src")
    base["PYTHONIOENCODING"] = "utf-8"
    base.update(env or {})
    return subprocess.run([sys.executable, *args], cwd=str(cwd or REPO), env=base, capture_output=True,
                          text=True, encoding="utf-8", errors="replace", timeout=timeout)


def ok(proc: subprocess.CompletedProcess) -> str:
    """The process output; fails the test with the tail of both streams when the exit code is not 0."""
    assert proc.returncode == 0, f"exit {proc.returncode}\n{proc.stdout[-2500:]}\n{proc.stderr[-2500:]}"
    return proc.stdout + proc.stderr
