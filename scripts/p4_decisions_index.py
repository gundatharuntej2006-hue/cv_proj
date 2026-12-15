"""Regenerate the status table in decisions/README.md from the decision JSON files.

    py -3 scripts/p4_decisions_index.py          # rewrite the table
    py -3 scripts/p4_decisions_index.py --check  # exit 1 if the README has drifted

Only the block between the markers is generated; the JSON files are never changed.
"""

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BEGIN = "<!-- BEGIN GENERATED: scripts/p4_decisions_index.py -->"
END = "<!-- END GENERATED -->"
_HEX40 = re.compile(r"[0-9a-f]{40}")


def _cell(text) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def render_table(dec_dir: Path) -> str:
    rows = []
    for path in sorted(dec_dir.glob("*.json")):
        d = json.loads(path.read_text(encoding="utf-8"))
        rows.append((d.get("decision_id", ""), path.name, d))
    rows.sort(key=lambda r: (r[0], r[1]))
    lines = ["| ID | File | Owner | Title | data_used | locked | git_sha | reviewed_by |",
             "|---|---|---|---|---|---|---|---|"]
    for d_id, name, d in rows:
        sha = d.get("git_sha")
        sha_cell = "none" if not sha else (f"`{sha[:12]}`" if _HEX40.fullmatch(sha)
                                           else f"`{sha}` (placeholder)")
        lines.append("| " + " | ".join([
            f"**{_cell(d_id)}**", f"`{name}`", _cell(str(d.get("owner", "")).upper()),
            _cell(d.get("title", "")), _cell(", ".join(d.get("data_used") or []) or "(empty)"),
            "LOCKED" if d.get("locked") is True else "unlocked",
            sha_cell, _cell(d.get("reviewed_by") or "pending"),
        ]) + " |")
    return "\n".join(lines)


def updated_readme(readme: str, table: str) -> str:
    if readme.count(BEGIN) != 1 or readme.count(END) != 1:
        raise ValueError("README must contain the generated-table markers exactly once")
    head, rest = readme.split(BEGIN)
    _, tail = rest.split(END)
    return f"{head}{BEGIN}\n{table}\n{END}{tail}"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--decisions", type=Path, default=ROOT / "decisions")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    readme_path = args.decisions / "README.md"
    readme = readme_path.read_text(encoding="utf-8")
    new = updated_readme(readme, render_table(args.decisions))
    if args.check:
        if new != readme:
            print("decisions/README.md is out of date; run scripts/p4_decisions_index.py",
                  file=sys.stderr)
            return 1
        return 0
    with open(readme_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(new)
    return 0


if __name__ == "__main__":
    sys.exit(main())
