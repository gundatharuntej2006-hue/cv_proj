"""P1 tooling tests: the `make p1-test` target (M7) and encoding-safe CLI output (M5)."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _recipe(target: str) -> str:
    text = (ROOT / "mk" / "p1.mk").read_text(encoding="utf-8")
    match = re.search(rf"^{re.escape(target)}:.*\n((?:\t.*\n?)+)", text, re.M)
    assert match, f"target {target} not found"
    return match.group(1)


def test_p1_test_target_covers_every_p1_test_file():
    text = (ROOT / "mk" / "p1.mk").read_text(encoding="utf-8")
    assert re.search(r"^P1_TESTS\s*:=\s*\$\(sort \$\(wildcard tests/test_p1_\*\.py\)\)", text, re.M)
    recipe = _recipe("p1-test")
    assert "$(P1_TESTS)" in recipe
    # the shared checks the target ran before are still included
    assert "tests/test_tbcore.py" in recipe and "tests/test_contracts.py" in recipe
    p1_files = sorted(p.name for p in (ROOT / "tests").glob("test_p1_*.py"))
    assert {"test_p1_data.py", "test_p1_ingest.py", "test_p1_splits.py", "test_p1_store.py",
            "test_p1_tooling.py"} <= set(p1_files)


def test_cli_output_never_fails_on_console_encoding():
    """Check names contain '≈'/'±'; a cp1252 console must not abort a run mid-publish."""
    import io

    from p1_data.artifacts import say
    raw = io.BytesIO()
    stream = io.TextIOWrapper(raw, encoding="cp1252")
    say("PASS calibration TB ≈ 100 (±5)", stream=stream)
    stream.flush()
    assert raw.getvalue().decode("cp1252").startswith("PASS calibration TB ? 100 (")


def test_root_makefile_includes_every_role_fragment():
    """mk/p2.mk, mk/p3.mk and mk/p4.mk say the root Makefile includes them; it must."""
    import shutil
    import subprocess
    includes = re.findall(r"^-?include\s+(.+)$", (ROOT / "Makefile").read_text(encoding="utf-8"), re.M)
    included = {f for line in includes for f in line.split()}
    assert {"mk/p1.mk", "mk/p2.mk", "mk/p3.mk", "mk/p4.mk"} <= included
    make = shutil.which("make")
    if make:
        proc = subprocess.run([make, "-n", "gate-check", "p2-01", "p3-test", "p1-test"], cwd=ROOT,
                              capture_output=True, text=True)
        assert proc.returncode == 0, proc.stderr
        assert "p4_eval.gate check" in proc.stdout and "p2_01_vram_feasibility" in proc.stdout
