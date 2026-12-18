# -*- coding: utf-8 -*-
"""P2-16: assemble report/main.md from the per-person section files, in methodology order.

Each section file stays the single source of its text; this only orders them, shifts every heading
down one level under the report title, and puts a status table at the top: which sections still
hold "TBD" placeholders or carry a legacy-example banner (numbers that are not results). Rerun after
any section changes:

    py -3 scripts/p2_49_build_main_report.py          # writes report/main.md
    py -3 scripts/p2_49_build_main_report.py --check  # exit 1 if main.md is out of date
"""
import argparse
import re
import sys
from pathlib import Path

REPORT = Path(__file__).resolve().parents[1] / "report"
TITLE = "Explainable Tuberculosis Triage from Chest X-Rays with Lesion Localisation"

# (file, owner) in reading order: front matter, data, gate, classifier, detector, explanation,
# calibration and triage, the app, operations, evaluation, comparison, limitations, conclusion.
SECTIONS = [
    ("p2_00_abstract_intro.md", "P2"),
    ("p1_01_data_and_splits.md", "P1"),
    ("p1_02_preprocessing_and_roi.md", "P1"),
    ("p2_04_gate.md", "P2"),
    ("p2_05_final_system.md", "P2"),
    ("p2_06_classification.md", "P2"),
    ("p3_detector.md", "P3"),
    ("p3_explainability.md", "P3"),
    ("p4_calibration.md", "P4"),
    ("p4_triage.md", "P4"),
    ("p1_03_dashboard_and_usability.md", "P1"),
    ("p3_operations.md", "P3"),
    ("p4_eval.md", "P4"),
    ("p4_external.md", "P4"),
    ("p4_comparisons.md", "P4"),
    ("p2_17_research_comparison.md", "P2"),
    ("p3_limitations.md", "P3"),
    ("p4_limitations.md", "P4"),
    ("p2_99_conclusion.md", "P2"),
]
LEGACY = re.compile(r"unverified legacy|legacy example|not approved sealed", re.I)
PLACEHOLDER = re.compile(r"\bTBD\b|\[To be filled", re.I)


def demote(text):
    """Shift ATX headings down one level, leaving fenced code untouched."""
    out, fenced = [], False
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            fenced = not fenced
        out.append("#" + line if (not fenced and re.match(r"#{1,5} ", line)) else line)
    return "\n".join(out)


def build():
    rows, body = [], []
    for name, owner in SECTIONS:
        text = (REPORT / name).read_text(encoding="utf-8")
        title = next((l.lstrip("# ").strip() for l in text.splitlines() if l.startswith("# ")), name)
        status = "legacy example numbers, not results" if LEGACY.search(text) else ""
        n_tbd = len(PLACEHOLDER.findall(text))
        if n_tbd:
            status = (status + "; " if status else "") + "%d placeholder(s)" % n_tbd
        rows.append("| %s | %s | `%s` | %s |" % (title, owner, name, status or "ready"))
        body.append("<!-- source: report/%s -->\n\n%s\n" % (name, demote(text).strip()))
    head = ["# " + TITLE, "",
            "*Assembled by `scripts/p2_49_build_main_report.py` from the section files below; edit the "
            "section file, never this one, then rerun the script.*", "",
            "## Assembly status", "",
            "| Section | Owner | Source | Status |", "|---|---|---|---|", *rows, ""]
    return "\n".join(head) + "\n" + "\n\n".join(body) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="fail if report/main.md is out of date")
    a = ap.parse_args(argv)
    text, out = build(), REPORT / "main.md"
    if a.check:
        ok = out.is_file() and out.read_text(encoding="utf-8") == text
        print("report/main.md is %s" % ("up to date" if ok else "out of date"))
        return 0 if ok else 1
    out.write_text(text, encoding="utf-8", newline="\n")
    print("wrote %s (%d sections)" % (out, len(SECTIONS)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
