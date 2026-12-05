"""Export C15 logs and per-case PDFs for the verified development cohort."""
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

from . import _tbcore_adapter, api, logger
from .latency import _p4_run_batch, development_inputs


def export(out_dir: Path, *, orchestrator_factory: str) -> Path:
    out_dir = out_dir.resolve()
    if out_dir.exists():
        raise FileExistsError(out_dir)
    batch = _p4_run_batch(orchestrator_factory)
    inputs = development_inputs(None, require_release=True)
    if not inputs or any(not path.is_file() for path in inputs):
        raise FileNotFoundError("Development reports require every readable raw C01 development input")

    out_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".p3-development-", dir=out_dir.parent) as staging:
        output = Path(staging) / "reports"
        output.mkdir()
        log_path = output / "predictions.jsonl"
        case_ids = set()
        with log_path.open("x", encoding="utf-8") as log:
            for path in inputs:
                cases = batch([str(path)])
                if len(cases) != 1:
                    raise ValueError("R4 must return exactly one result per development case")
                case = api._as_dict(cases[0])
                if not _tbcore_adapter.validate("C14", case):
                    raise _tbcore_adapter.TbcoreUnavailable("C14 validation is required for development reports")
                record = logger.build_record(case, "locked_default")
                case_id = record["case_id"]
                if case_id in case_ids:
                    raise ValueError(f"Duplicate development case ID {case_id}")
                case_ids.add(case_id)
                if case["status"] == "ANALYSED" and (
                    not case.get("detector") or api._overlay_file(case) is None
                ):
                    raise ValueError(f"{case_id}: missing detector or explainability evidence from R4")
                api.make_pdf_with_original(case, out_path=output / f"{case_id}.pdf")
                log.write(json.dumps(record, allow_nan=False) + "\n")
        if not _tbcore_adapter.validate("C15", log_path):
            raise _tbcore_adapter.TbcoreUnavailable("C15 validation is required for development reports")
        output.rename(out_dir)
    return out_dir


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--orchestrator-factory", required=True, metavar="MODULE:CALLABLE")
    args = parser.parse_args(argv)
    print(export(args.out, orchestrator_factory=args.orchestrator_factory))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
