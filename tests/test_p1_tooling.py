"""P1 tooling tests: the `make p1-test` target (M7) and encoding-safe CLI output (M5)."""

from __future__ import annotations


def test_cli_output_never_fails_on_console_encoding():
    """Check names contain '≈'/'±'; a cp1252 console must not abort a run mid-publish."""
    import io

    from p1_data.artifacts import say
    raw = io.BytesIO()
    stream = io.TextIOWrapper(raw, encoding="cp1252")
    say("PASS calibration TB ≈ 100 (±5)", stream=stream)
    stream.flush()
    assert raw.getvalue().decode("cp1252").startswith("PASS calibration TB ? 100 (")
