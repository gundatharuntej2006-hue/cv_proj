# -*- coding: utf-8 -*-
"""Case flags for P3's development C12 (src/p3_xai/development_c12.py --case-flags).

C12 needs, for every development C08 case, whether the R2 gate passed (C09 gate_pass) and whether
the lung ROI passed its sanity check (C05 sanity_pass). Nothing produced that file. This writes it:

    py -3 scripts/p2_49_case_flags_c12.py --c01 <C01 csv> --c01-sha256 <sha> \\
        --c08 <run dir>/c08_development.parquet --c09 <C09 development parquet> \\
        --c05 data/processed/v1/lung_roi.parquet --out <run dir>/case_flags_development.parquet

Output: image_id, split (= development), gate_pass, sanity_pass (both bool), one row per C08 case,
plus a .json sidecar with its SHA-256 (pass both to development_c12 as --case-flags and
--case-flags-sha256). Development only: a C08 case that C01 does not place in development, or a C09
row for a case that is not labelled development, is refused. Every case must have exactly one C09 and
one C05 row. Errors and output report counts, never image IDs.
"""
import argparse
import hashlib
import json
from pathlib import Path


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _bool_col(df, col, what):
    v = df[col]
    if v.isna().any():
        raise SystemExit("%s: %d rows have no %s" % (what, int(v.isna().sum()), col))
    if v.dtype != bool:
        ok = v.astype(str).str.lower().isin(["true", "false", "1", "0"])
        if not ok.all():
            raise SystemExit("%s: %d rows have a non-boolean %s" % (what, int((~ok).sum()), col))
        v = v.astype(str).str.lower().isin(["true", "1"])
    return v.astype(bool)


def build_flags(c01_path, c01_sha256, c08, c09, c05, out):
    import pandas as pd
    s = sha(c01_path)
    if s != c01_sha256.strip().lower():
        raise SystemExit("C01 SHA-256 mismatch: file is %s, expected %s" % (s, c01_sha256))
    c01 = pd.read_csv(c01_path, dtype={"image_id": str}, usecols=["image_id", "split"])
    split_of = dict(zip(c01.image_id, c01.split))
    cases = pd.read_parquet(c08, columns=["image_id", "split"])
    if set(cases.split) != {"development"}:
        raise SystemExit("C08 must be development-only")
    ids = cases.image_id.astype(str).drop_duplicates()
    not_dev = int((ids.map(split_of) != "development").sum())
    if not_dev:
        raise SystemExit("%d C08 cases are not in C01 development" % not_dev)

    def one_row_each(df, what):
        df = df.assign(image_id=df.image_id.astype(str))
        df = df[df.image_id.isin(set(ids))]
        dup = int(df.image_id.duplicated().sum())
        missing = len(set(ids) - set(df.image_id))
        if dup or missing:
            raise SystemExit("%s: %d cases missing, %d duplicated" % (what, missing, dup))
        return df.set_index("image_id")

    g = pd.read_parquet(c09) if str(c09).endswith(".parquet") else pd.read_csv(c09, dtype={"image_id": str})
    g = one_row_each(g, "C09")
    if "split_or_role" in g and (g.split_or_role != "development").any():
        raise SystemExit("C09: %d case rows are not labelled development" % int((g.split_or_role != "development").sum()))
    r = pd.read_parquet(c05) if str(c05).endswith(".parquet") else pd.read_csv(c05, dtype={"image_id": str})
    r = one_row_each(r, "C05")
    flags = pd.DataFrame({"image_id": ids.to_numpy(), "split": "development"})
    flags["gate_pass"] = _bool_col(g, "gate_pass", "C09").reindex(flags.image_id).to_numpy()
    flags["sanity_pass"] = _bool_col(r, "sanity_pass", "C05").reindex(flags.image_id).to_numpy()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    flags.to_parquet(out, index=False)
    side = {"rows": len(flags), "gate_pass": int(flags.gate_pass.sum()), "sanity_pass": int(flags.sanity_pass.sum()),
            "c01_file": Path(c01_path).name, "c01_sha256": s,
            "inputs_sha256": {"c08": sha(c08), "c09": sha(c09), "c05": sha(c05)},
            "sha256": sha(out), "use": "development_c12 --case-flags <this parquet> --case-flags-sha256 <sha256>"}
    Path(str(out) + ".json").write_text(json.dumps(side, indent=1) + "\n", encoding="utf-8")
    return side


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("c01", "c01-sha256", "c08", "c09", "c05", "out"):
        ap.add_argument("--" + name, required=True)
    a = ap.parse_args(argv)
    side = build_flags(a.c01, a.c01_sha256, a.c08, a.c09, a.c05, a.out)
    print("wrote %s: %d cases, gate_pass %d, sanity_pass %d, sha256 %s"
          % (a.out, side["rows"], side["gate_pass"], side["sanity_pass"], side["sha256"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
