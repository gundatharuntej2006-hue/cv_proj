"""`python -m tbcore.mock_p4 --help` must only print help, never regenerate the tracked mocks."""

import subprocess
import sys
from pathlib import Path

import pytest

from tbcore import mock_p4

ROOT = Path(__file__).resolve().parents[2]


def test_help_prints_usage_and_writes_nothing(tmp_path, monkeypatch, capsys):
    called = []
    monkeypatch.setattr(mock_p4, "generate_all_p4_mocks", lambda *a, **k: called.append(a))
    with pytest.raises(SystemExit) as e:
        mock_p4.main(["--help"])
    assert e.value.code == 0
    assert "usage" in capsys.readouterr().out.lower()
    assert called == []


def test_help_as_a_module_leaves_mock_untouched():
    mock_dir = ROOT / "mock"
    before = {p: p.stat().st_mtime_ns for p in mock_dir.rglob("*") if p.is_file()}
    r = subprocess.run([sys.executable, "-m", "tbcore.mock_p4", "--help"], cwd=ROOT,
                       capture_output=True, text=True, env={**__import__("os").environ,
                                                            "PYTHONPATH": str(ROOT / "src")})
    assert r.returncode == 0 and "usage" in r.stdout.lower()
    after = {p: p.stat().st_mtime_ns for p in mock_dir.rglob("*") if p.is_file()}
    assert after == before


def test_unknown_argument_is_refused(monkeypatch):
    monkeypatch.setattr(mock_p4, "generate_all_p4_mocks", lambda *a, **k: pytest.fail("ran"))
    with pytest.raises(SystemExit) as e:
        mock_p4.main(["--bogus"])
    assert e.value.code == 2


def test_base_dir_redirects_output(tmp_path):
    mock_p4.main(["--base-dir", str(tmp_path)])
    assert len(list((tmp_path / "mock" / "fixtures" / "case_results").glob("*.json"))) == 7
