"""P1-11: C04 store for the external cohorts (Shenzhen, Montgomery), built only under the P4 gate.

D04 fixes that the external images are resampled to 512x512 at evaluation time, under the P4
``external_test`` gate token, and that P1 decodes no external pixels before that. The sealed
scorers (P2-14, P3 ``sealed_run``, P4-14) read images from C04 (``path_img512``), so this module
writes the external C04 rows and PNGs *inside* that sealed window:

* the guard (``tbcore.guard.check_split_access``) is checked first; without a granted, unused
  ``external_test`` token nothing is read and nothing is written;
* the token is **not** consumed here, so the scorer that runs next can still spend it once
  (the same rule as ``p1_data.dataset``);
* images go through the same ``p1_data.ingest.standardise`` as TBX11K (decode, greyscale,
  512x512), written by ``p1_data.store.build_store`` with one ``dataset`` per source;
* plain ``img512`` only: D08 and D24 both lock CLAHE off;
* the manifest is separate from the TBX11K manifest (``data/processed/<v>/external_manifest.parquet``)
  so the published TBX11K C04 and its recorded digests are unchanged;
* the report holds counts and check results only, never image IDs or pixel values.

Usage (only during the sealed run, after P4 has issued the ``external_test`` token)::

    python -m p1_data.external_store --c02 data/splits/external_v1.csv --raw-root <RAW> \\
        [--version v1] [--token-dir artifacts/p4/gate]
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from p1_data.artifacts import environment, say
from p1_data.external import EXTERNAL_SPLIT, SOURCE_DIRS, validate_external
from p1_data.store import build_store, conform, manifest_content_sha256, validate_store, write_manifest

DEFAULT_VERSION = "v1"


def manifest_path(project_root: str | Path, version: str = DEFAULT_VERSION) -> Path:
    return Path(project_root) / "data" / "processed" / version / "external_manifest.parquet"


def build_external_store(c02: pd.DataFrame, *, raw_root: str | Path, project_root: str | Path,
                         version: str = DEFAULT_VERSION, token_dir: str | Path | None = None) -> pd.DataFrame:
    """Write the external C04 PNGs and return their manifest. Refused without the P4 token."""
    from tbcore.guard import check_split_access

    check_split_access(EXTERNAL_SPLIT, token_dir=Path(token_dir) if token_dir else None,
                       consume_token=False)
    errors = validate_external(c02)
    if errors:
        raise ValueError("C02 is not valid: " + "; ".join(errors))
    if manifest_path(project_root, version).exists():
        raise FileExistsError("an external C04 manifest already exists; the external store is built once")
    parts = [build_store(c02[c02.source == source], raw_root=raw_root, project_root=project_root,
                         dataset=source, version=version)
             for source in SOURCE_DIRS]
    return conform(pd.concat(parts, ignore_index=True))


def summary(manifest: pd.DataFrame, check: dict[str, object]) -> dict[str, object]:
    """Counts and check results only: no image IDs."""
    return {
        "contract": "C04 (external)", "split": EXTERNAL_SPLIT,
        "rows_by_dataset": {k: int(v) for k, v in manifest.dataset.value_counts().sort_index().items()},
        "decode_status": check["decode_status"], "n_rows": check["n_rows"],
        "manifest_content_sha256": manifest_content_sha256(manifest),
        "checks": check["checks"], "all_pass": check["all_pass"],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build the external C04 store (P1-11), under the P4 token.")
    ap.add_argument("--c02", default="data/splits/external_v1.csv")
    ap.add_argument("--raw-root", required=True, help="folder that contains shenzhen/ and montgomery/")
    ap.add_argument("--project-root", default=".")
    ap.add_argument("--version", default=DEFAULT_VERSION)
    ap.add_argument("--token-dir", default=None, help="P4 gate folder (default artifacts/p4/gate)")
    ap.add_argument("--expect-c02-sha256", default=None,
                    help="refuse unless C02 has this SHA-256 (D04 records 3f2c51db...)")
    args = ap.parse_args(argv)

    c02_bytes = Path(args.c02).read_bytes()
    c02_sha = hashlib.sha256(c02_bytes).hexdigest()
    if args.expect_c02_sha256 and c02_sha != args.expect_c02_sha256:
        say("C02 SHA-256 does not match the expected value; nothing read")
        return 1
    c02 = pd.read_csv(args.c02, dtype={"image_id": str, "rel_path": str, "source": str, "split": str})
    manifest = build_external_store(c02, raw_root=args.raw_root, project_root=args.project_root,
                                    version=args.version, token_dir=args.token_dir)
    out = manifest_path(args.project_root, args.version)
    write_manifest(manifest, out)
    check = validate_store(manifest, c02, raw_root=args.raw_root, project_root=args.project_root,
                           version=args.version)
    report = {**summary(manifest, check), "c02_sha256": c02_sha, "manifest": out.as_posix(),
              "generated_at": datetime.now(timezone.utc).isoformat(), "environment": environment()}
    report_path = out.with_name("external_manifest_validation.json")
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    say(f"external C04 {'PASS' if check['all_pass'] else 'FAIL'}: {check['n_rows']} rows "
        f"{report['rows_by_dataset']}; report {report_path.as_posix()}")
    return 0 if check["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
