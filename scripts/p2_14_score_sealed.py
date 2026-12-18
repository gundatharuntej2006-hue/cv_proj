# -*- coding: utf-8 -*-
"""P2-14 driver: seal a model, then score the held-out internal test split exactly once.

The sealed workflow has three steps, followed by local reporting.

    # 1. Person 2, after D08/D09/D11 are locked and before the test split is touched:
    py -3 scripts/p2_14_score_sealed.py seal --seal-id primary_v1 --c01-sha256 <published C01 SHA-256>

    # 2. Person 4 reviews the seal before issuing tokens:
    py -3 scripts/p2_14_score_sealed.py review-seal --seal-id primary_v1 --c01-sha256 <reviewed C01 SHA-256>
    py -3 scripts/p2_14_score_sealed.py issue --seal-id primary_v1 --ttl 24

    # 3. Person 2, once, with the token:
    py -3 scripts/p2_14_score_sealed.py score --seal-id primary_v1 \
        --token artifacts/p2/sealed/gate_primary_v1.json --split <approved C01 v1 CSV> \
        --exclusions <frozen exclusions JSON>

    # 4. Person 4, from the saved scores and summary:
    py -3 scripts/p2_14_score_sealed.py tables --seal-id primary_v1

`score` refuses unless the token is valid for this exact configuration and the seal has not
been scored before. It reads the internal_test embeddings only after every check passes.

The key is read from TB_SEAL_KEY (or --key-file). It must not live in the repository: the
whole arrangement depends on Person 2 not holding it.
"""
import argparse
import hashlib
import io
import json
import os
import re
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from p2_cls import registry as R                                   # noqa: E402
from p2_cls import sealed as SL                                     # noqa: E402
from p2_cls import selection as SEL                                 # noqa: E402
from p4_eval.sealed_prereq import SealedPrerequisiteError, load_exclusions_record  # noqa: E402

SEAL_DIR = ROOT / "artifacts/p2/sealed"
BUNDLE = ROOT / "artifacts/p2/bundle"
DEFAULT_SPLIT = ROOT / "artifacts/p2/dryrun/provisional_c01.csv"
SCORE_SUBDIR = Path("runs/p4-sealed-scores")
SPEC_REPORT = 0.70          # WHO screening operating point — the headline number
SPEC_SELECT = 0.95          # the specificity the criterion was amended to select at


def get_key(args):
    if args.key_file:
        return Path(args.key_file).read_text(encoding="utf-8").strip()
    k = os.environ.get("TB_SEAL_KEY", "").strip()
    if not k:
        raise SystemExit("no signing key: set TB_SEAL_KEY or pass --key-file. Person 2 is "
                         "not supposed to have it; ask the key holder to run `issue`.")
    return k


def load_bundle_entry():
    meta = json.load(open(BUNDLE / "bundle.json", encoding="utf-8"))
    entry = R.RegistryEntry(**meta["model"])
    entry.weight_path = str(BUNDLE / "head.npz")
    entry.weight_sha256 = SL.file_sha256(entry.weight_path)
    thr = {k: meta.get(k) for k in
           ("temperature", "t_lower", "t_upper", "ood_threshold", "alpha_fnr", "ood_alpha")}
    return meta, entry, thr


# ------------------------------------------------------------------------- subcommands
def cmd_seal(args):
    meta, entry, thr = load_bundle_entry()
    split = None if args.c01_sha256 is not None else Path(args.split or DEFAULT_SPLIT)
    if split is not None and not split.exists():
        raise SystemExit("split file not found: %s" % split)
    if meta.get("provisional", True) and not args.allow_provisional:
        raise SystemExit("this bundle is marked provisional (not Person 1's C01, and the "
                         "thresholds are not Person 4's fitted values). Sealing it would "
                         "spend the one-shot test read on a model that is not final. "
                         "Pass --allow-provisional only for a rehearsal.")
    try:
        s = SL.seal(args.seal_id, entry, thr, split, SEAL_DIR, note=args.note,
                    split_sha256=args.c01_sha256)
    except SL.SealError as e:
        print(f"REFUSED: {e}")
        return 2
    print("sealed %s" % s.seal_id)
    print("  model      %s (%s)" % (s.model_id, s.variant))
    print("  weights    %s" % s.weight_sha256[:16])
    print("  split      %s" % s.split_sha256[:16])
    print("  thresholds %s" % json.dumps(s.thresholds))
    print("  config_sha %s" % s.config_sha)
    print("\nSend the config_sha to the key holder. Nothing is scored until they issue a "
          "token for it.")


def cmd_review_seal(args):
    """Check the seal against locked decisions and the reviewed C01 digest."""
    from p4_eval.gate import GateValidationError, check_all_decisions

    try:
        if not re.fullmatch(r"[0-9a-f]{64}", args.c01_sha256):
            raise SL.SealError("the reviewed C01 SHA-256 must be 64 lowercase hexadecimal characters")
        seal = SL.load_seal(SEAL_DIR / f"seal_{args.seal_id}.json")
        if seal.seal_id != args.seal_id or seal.split_sha256 != args.c01_sha256:
            raise SL.SealError("the seal does not match the requested seal ID and reviewed C01 SHA-256")
        decisions = check_all_decisions()
        if decisions["D14"].value.get(seal.model_id) != seal.weight_sha256:
            raise SL.SealError("the sealed model and weight SHA-256 do not match locked D14")
        for decision, field in (("D22", "temperature"), ("D23", "t_lower"), ("D23", "t_upper")):
            expected = decisions[decision].value.get(field)
            actual = seal.thresholds.get(field)
            if (type(expected) not in (int, float) or type(actual) not in (int, float)
                    or not np.isfinite(expected) or actual != expected):
                raise SL.SealError(f"the sealed {field} does not match locked {decision}")
    except (SL.SealError, GateValidationError) as e:
        print(f"[SEAL REVIEW FAIL] {e}")
        return 2
    except (OSError, ValueError, TypeError) as e:
        print(f"[SEAL REVIEW FAIL] Could not load the seal ({type(e).__name__}).")
        return 2

    print("[SEAL REVIEW PASS] Decisions are locked and C01, D14, D22 and D23 match the seal.")
    print(f"config_sha {seal.config_sha}")
    return 0


def cmd_issue(args):
    s = SL.load_seal(SEAL_DIR / ("seal_%s.json" % args.seal_id))
    if SL.already_scored(s.seal_id, SEAL_DIR):
        raise SystemExit("seal %r was already scored; issuing another token would "
                         "authorise a second read of the held-out split." % s.seal_id)
    t = SL.issue_token(s, get_key(args), ttl_hours=args.ttl, issuer=args.issuer)
    p = SL.save_token(t, SEAL_DIR / ("gate_%s.json" % args.seal_id))
    print("token issued for %s (config %s), valid %g h" % (s.seal_id, s.config_sha[:12], args.ttl))
    print("  %s" % p)


def cmd_score(args):
    _, entry, _ = load_bundle_entry()
    s = SL.load_seal(SEAL_DIR / ("seal_%s.json" % args.seal_id))
    token = SL.load_token(args.token) if args.token else None

    try:
        record, record_sha = load_exclusions_record(args.exclusions, "internal_test")
        if record["c01_sha256"] != s.split_sha256:
            raise SL.SealError("the exclusions record and model seal refer to different C01 manifests")
        expected_count = record["eligible_denominator"]
        if expected_count == 0:
            raise SL.SealError("the exclusions record leaves no eligible internal_test cases")
    except (SL.SealError, SealedPrerequisiteError) as e:
        print("REFUSED: %s" % e)
        return 2

    excluded = {
        row["image_id"]
        for field in ("viewer_exclusions", "duplicate_exclusions")
        for row in record[field]
    }
    score_dir = ROOT / SCORE_SUBDIR
    score_path = score_dir / f"scores_{s.config_sha}.csv"

    def score_fn(manifest):
        """Only ever called after the gate passes, with the C01 bytes the seal verified."""
        import pandas as pd
        from p2_cls import heads as H

        c01 = pd.read_csv(io.BytesIO(manifest))
        # IDs stay text: pandas 3.1 turns an ID such as "NA" into NaN before converters run.
        c01["image_id"] = pd.read_csv(io.BytesIO(manifest), usecols=["image_id"], dtype=str,
                                      keep_default_na=False)["image_id"]
        split = c01.loc[c01["split"] == "internal_test"]
        split_ids = split["image_id"].astype(str)
        eligible = split.loc[~split_ids.isin(excluded)]
        eligible_ids = eligible["image_id"].astype(str)
        if (len(split_ids) != record["n_split_rows"] or split_ids.duplicated().any()
                or len(split_ids) - len(eligible_ids) != record["n_excluded"]
                or len(eligible_ids) != expected_count):
            raise SL.SealError(
                f"frozen cohort mismatch: expected {expected_count} eligible internal_test "
                f"cases, found {len(eligible_ids)} after exclusions"
            )

        emb_path = ROOT / ("artifacts/p2/emb/radino_tbx11k_%s_c04_v1.npz" % s.variant)
        if not emb_path.exists():
            emb_path = ROOT / ("artifacts/p2/emb/radino_tbx11k_%s_v1.npz" % s.variant)
        with np.load(emb_path) as z:
            ids = pd.Index(z["image_id"].astype(str))
            emb = z["emb"]
            if len(ids) != len(emb):
                raise SL.SealError("embedding IDs and rows have different counts")
            eligible_mask = ids.isin(eligible_ids)
            eligible_embeddings = ids[eligible_mask]
            if eligible_embeddings.has_duplicates:
                raise SL.SealError("duplicate embeddings for eligible internal_test cases")
            positions = eligible_embeddings.get_indexer(eligible_ids)
            missing = int((positions < 0).sum())
            if missing:
                raise SL.SealError(
                    f"found embeddings for {expected_count - missing} of "
                    f"{expected_count} eligible internal_test cases"
                )
            features = emb[np.flatnonzero(eligible_mask)[positions]].astype(np.float32)
        y = H.binary_labels(eligible["category"].tolist())
        if np.unique(y).size != 2:
            raise SL.SealError("the eligible internal_test cohort must contain both classes")

        p_raw = R.classify_embeddings(entry, features)
        if p_raw.shape != (expected_count,) or not np.isfinite(p_raw).all():
            raise SL.SealError(f"expected {expected_count} finite internal_test predictions")
        T = s.thresholds.get("temperature") or 1.0
        lg = np.log(np.clip(p_raw, 1e-6, 1 - 1e-6) / (1 - np.clip(p_raw, 1e-6, 1 - 1e-6)))
        p = 1 / (1 + np.exp(-lg / T))
        if not np.isfinite(p).all():
            raise SL.SealError("calibration produced non-finite internal_test predictions")

        tl, tu = s.thresholds.get("t_lower"), s.thresholds.get("t_upper")
        screen_pos = p >= (tl if tl is not None else 0.5)
        sens = float(screen_pos[y == 1].mean())
        spec = float((~screen_pos)[y == 0].mean())
        lo, hi = SEL.wilson_ci(int(screen_pos[y == 1].sum()), int((y == 1).sum()))

        def at(spec):
            sens, thr, n_pos, tp = SEL.sensitivity_at_specificity(y, p, spec)
            cl, ch = SEL.wilson_ci(tp, n_pos)
            return {"sensitivity": round(float(sens), 4),
                    "ci95": [round(cl, 4), round(ch, 4)],
                    "threshold": round(float(thr), 6)}

        metrics = {
            "n": int(len(y)), "n_tb": int((y == 1).sum()),
            "auc": round(float(SEL.auc(y, p)), 4),
            "sens_at_spec_%.2f" % SPEC_REPORT: at(SPEC_REPORT),
            "sens_at_spec_%.2f" % SPEC_SELECT: at(SPEC_SELECT),
            "operating_point": {"t_lower": tl, "t_upper": tu,
                                "sensitivity": round(sens, 4),
                                "sensitivity_ci95": [round(lo, 4), round(hi, 4)],
                                "specificity": round(spec, 4)},
            "triage_counts": {
                "TB": int((p >= (tu if tu is not None else 1.01)).sum()),
                "NOT_TB": int((p < (tl if tl is not None else 0.0)).sum()),
            },
        }
        scores = pd.DataFrame({
            "image_id": eligible_ids.to_numpy(),
            "tb_label": y,
            "active_tb_label": eligible["active_tb_label"].to_numpy(),
            "p_tb_raw": p_raw,
            "p_tb_cal": p,
        })
        try:
            with staging_path.open("w", encoding="utf-8", newline="") as output:
                scores.to_csv(output, index=False)
                output.flush()
                os.fsync(output.fileno())
            metrics["per_image_scores_sha256"] = SL.file_sha256(staging_path)
            # Publish the complete CSV without replacing a previous export.
            os.link(staging_path, score_path)
        except OSError as e:
            raise SL.SealError(f"could not save local per-image scores ({type(e).__name__})") from e
        return metrics

    staging_path = None
    try:
        if not score_dir.resolve().is_relative_to(ROOT / "runs"):
            raise SL.SealError("the score directory must resolve inside the local runs directory")
        score_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        if score_path.exists() or score_path.is_symlink():
            raise SL.SealError("a local score export for this seal already exists")
        fd, name = tempfile.mkstemp(dir=score_dir, prefix=".scores-", suffix=".tmp")
        staging_path = Path(name)
        os.close(fd)
        res = SL.score_sealed(s, token, get_key(args), score_fn, SEAL_DIR,
                              weight_path=entry.weight_path,
                              split_path=args.split or DEFAULT_SPLIT,
                              expected_gate_fields={
                                  "c01_sha256": s.split_sha256,
                                  "exclusions_sha256": record_sha,
                                  "eligible_denominator": expected_count,
                              })
    except SL.SealError as e:
        print("REFUSED: %s" % e)
        return 2
    except OSError as e:
        print(f"REFUSED: scoring filesystem error ({type(e).__name__})")
        return 2
    finally:
        if staging_path is not None:
            staging_path.unlink(missing_ok=True)
    print("scored %s -> %s" % (s.seal_id, res["path"]))
    print(json.dumps(res["metrics"], indent=1))
    print(f"Local per-image scores: {score_path}")
    print("\nLedger row written. This seal cannot be scored again.")


def cmd_tables(args):
    """Generate aggregate P4 tables from one finished scoring run."""
    import pandas as pd
    from p4_eval.tables import generate_table_12_1_classification, generate_table_12_2_calibration
    from p4_stats.ci import d21_derived_seed

    try:
        summary_path = SEAL_DIR / f"sealed_result_{args.seal_id}.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        seal = SL.Seal(**summary["seal"])
        if seal.seal_id != args.seal_id or seal.compute_sha() != seal.config_sha:
            raise SL.SealError("the saved summary does not match the requested seal")
        metrics = summary["metrics"]
        if not isinstance(metrics, dict):
            raise SL.SealError("the sealed summary has invalid scoring metrics")
        expected_sha = metrics.get("per_image_scores_sha256")
        if not expected_sha:
            raise SL.SealError("the saved summary has no per-image score export")

        score_dir = ROOT / SCORE_SUBDIR
        csv_bytes = (score_dir / f"scores_{seal.config_sha}.csv").read_bytes()
        if hashlib.sha256(csv_bytes).hexdigest() != expected_sha:
            raise SL.SealError("the saved scores SHA-256 does not match the sealed summary")

        probability_columns = ["p_tb_raw", "p_tb_cal"]
        scores = pd.read_csv(io.BytesIO(csv_bytes), dtype={"image_id": str},
                             usecols=["image_id", "tb_label", "active_tb_label", *probability_columns])
        if len(scores) != metrics["n"]:
            raise SL.SealError("the saved score row count does not match the eligible count")
        ids = scores["image_id"]
        if ids.isna().any() or ids.str.strip().eq("").any() or ids.duplicated().any():
            raise SL.SealError("the saved scores need a unique image ID in every row")
        labels = scores["tb_label"]
        if set(labels) != {0, 1} or int(labels.sum()) != metrics["n_tb"]:
            raise SL.SealError("the saved score labels do not match the sealed class counts")
        if not scores["active_tb_label"].dropna().isin([0, 1]).all():
            raise SL.SealError("the saved scores contain invalid active TB labels")
        probabilities = scores[probability_columns].to_numpy(dtype=float)
        if not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
            raise SL.SealError("the saved scores contain invalid probabilities")
        temperature = seal.thresholds.get("temperature") or 1.0
        if not np.isfinite(temperature) or temperature <= 0:
            raise SL.SealError("the sealed temperature must be positive and finite")

        tables = {
            "t12_1_classification.csv": generate_table_12_1_classification(
                scores, model_id=seal.model_id, seed=d21_derived_seed("p4_t12_1_internal_test_v1")
            ),
            "t12_2_calibration.csv": generate_table_12_2_calibration(
                scores, temperature=temperature, model_id=seal.model_id,
                seed=d21_derived_seed("p4_t12_2_internal_test_v1")
            ),
        }
        csv_outputs = {
            name: table.to_csv(index=False, lineterminator="\n").encode("utf-8")
            for name, table in tables.items()
        }
        output_dir = score_dir / f"tables_{seal.config_sha}"
        if not output_dir.exists():
            # Publish the pair together so a failed write leaves neither table behind.
            with tempfile.TemporaryDirectory(dir=score_dir, prefix=".tables-") as tmp:
                staged = Path(tmp) / "tables"
                staged.mkdir()
                for name, content in csv_outputs.items():
                    (staged / name).write_bytes(content)
                try:
                    staged.rename(output_dir)
                except OSError:
                    if not output_dir.is_dir():
                        raise
        if any((output_dir / name).read_bytes() != content for name, content in csv_outputs.items()):
            raise SL.SealError("existing P4 tables differ from the regenerated pair")
    except SL.SealError as e:
        print(f"REFUSED: {e}")
        return 2
    except (OSError, ValueError, TypeError, KeyError) as e:
        print(f"REFUSED: could not generate P4 tables from the saved run ({type(e).__name__})")
        return 2

    for name in csv_outputs:
        print(output_dir / name)
    return 0


def cmd_status(args):
    seals = sorted(SEAL_DIR.glob("seal_*.json"))
    rows = {r["seal_id"]: r for r in SL.ledger_entries(SEAL_DIR)}
    if not seals:
        print("no seals yet (%s)" % SEAL_DIR)
        return
    for p in seals:
        s = SL.load_seal(p)
        r = rows.get(s.seal_id)
        print("%-14s %-18s %s" % (s.seal_id, s.variant,
                                  ("SCORED %s" % r["scored_utc"]) if r else "sealed, unscored"))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("seal", help="freeze a model + thresholds + split (Person 2)")
    a.add_argument("--seal-id", required=True)
    source = a.add_mutually_exclusive_group()
    source.add_argument("--split")
    source.add_argument("--c01-sha256", help="published C01 SHA-256, without reading the manifest")
    a.add_argument("--note", default="")
    a.add_argument("--allow-provisional", action="store_true",
                   help="rehearsal only: seal a bundle that is not final")
    a.set_defaults(fn=cmd_seal)

    review = sub.add_parser("review-seal", help="check the seal against approved C01 and locked decisions")
    review.add_argument("--seal-id", required=True)
    review.add_argument("--c01-sha256", required=True, help="reviewed C01 SHA-256")
    review.set_defaults(fn=cmd_review_seal)

    b = sub.add_parser("issue", help="sign a one-shot gate token (key holder)")
    b.add_argument("--seal-id", required=True)
    b.add_argument("--ttl", type=float, default=24.0)
    b.add_argument("--issuer", default="person4")
    b.add_argument("--key-file")
    b.set_defaults(fn=cmd_issue)

    c = sub.add_parser("score", help="read internal_test once, with a token (Person 2)")
    c.add_argument("--seal-id", required=True)
    c.add_argument("--token")
    c.add_argument("--split")
    c.add_argument("--exclusions", type=Path, required=True,
                   help="the frozen exclusions JSON approved by the P4 gate")
    c.add_argument("--key-file")
    c.set_defaults(fn=cmd_score)

    d = sub.add_parser("status", help="which seals exist and which have been spent")
    d.set_defaults(fn=cmd_status)

    tables = sub.add_parser("tables", help="generate P4 Tables 12.1 and 12.2 from saved scores")
    tables.add_argument("--seal-id", required=True)
    tables.set_defaults(fn=cmd_tables)

    args = ap.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
