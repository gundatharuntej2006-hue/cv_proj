"""P4-12 combined release scoring, called inside the P3 runner's single token scope."""

import math
import os
import re
from pathlib import Path

import pandas as pd

from p2_cls import api_v2, sealed_v2
from p4_eval import challenge, tables
from p4_eval.sealed_prereq import _read_c01, _validate_exclusion_counts, load_exclusions_record
from p4_stats.ci import d21_derived_seed
from p4_stats.temperature import TemperatureScaler
from p4_stats.triage import triage_case
from tbcore.paths import get_decisions_dir
from tbcore.version import compute_decisions_hash


class CombinedEvaluation:
    def __init__(self, split, paths, model_id, bundle, decisions, exclusions_path, exclusions_sha256):
        self.split = split
        self.bundle = bundle
        self.model_id = model_id
        if paths.release is None:
            raise ValueError("Combined scoring requires a P1 release index")
        self.c01_path, c01_sha = paths.release.entry(paths.root, "c01")
        self.exclusions, self.exclusions_sha = load_exclusions_record(
            exclusions_path, split, expected_sha256=exclusions_sha256)
        if c01_sha.lower() != self.exclusions["c01_sha256"]:
            raise ValueError("The P1 release and reviewed exclusions pin different C01 files")
        if self.exclusions["eligible_denominator"] < 1:
            raise ValueError("The frozen cohort is empty")
        self.token_fields = {
            "c01_sha256": self.exclusions["c01_sha256"],
            "exclusions_sha256": self.exclusions_sha,
            "eligible_denominator": self.exclusions["eligible_denominator"],
            "decisions_hash": compute_decisions_hash(get_decisions_dir()),
        }
        self.head_sha = decisions["D14"].value.get(model_id)
        model = api_v2.load(bundle)["meta"]["model"]
        if not self.head_sha or (model["model_id"], model["weight_sha256"]) != (model_id, self.head_sha):
            raise ValueError("The served classifier must match the locked D14 registry")
        gate_sha = decisions["D14"].value.get("gate_c01_v1_bank")
        if not gate_sha or os.environ.get("TB_P2_GATE_BANK_SHA256") != gate_sha:
            raise ValueError("The served gate bank must match the locked D14 registry")
        _, (_, ood_threshold) = sealed_v2._gate()
        expected_ood = decisions["D13"].value["ood_threshold"]
        if not isinstance(ood_threshold, (int, float)) or ood_threshold != expected_ood:
            raise ValueError("The served gate threshold must match locked D13")
        self.temperature = float(decisions["D22"].value["temperature"])
        d23 = decisions["D23"].value
        self.lower = float(d23["t_lower"])
        self.upper = float(d23["t_upper"])
        self.link_enabled = d23["link_rule_enabled"]
        if (not math.isfinite(self.temperature) or self.temperature <= 0
                or not 0 <= self.lower < self.upper <= 1 or type(self.link_enabled) is not bool):
            raise ValueError("Invalid locked D22 temperature or D23 triage settings")
        self.scaler = TemperatureScaler(self.temperature)
        self.c08 = []
        self.c09 = []
        self.scores = []

    def cohort(self):
        manifest = _read_c01(self.c01_path, self.token_fields["c01_sha256"])
        _validate_exclusion_counts(self.exclusions, self.exclusions_sha, manifest, self.split)
        excluded = {row["image_id"] for key in ("viewer_exclusions", "duplicate_exclusions")
                    for row in self.exclusions[key]}
        eligible = manifest.loc[manifest["split"].eq(self.split) & ~manifest["image_id"].isin(excluded)]
        if len(eligible) != self.token_fields["eligible_denominator"]:
            raise ValueError("The eligible cohort differs from the frozen denominator")
        if not all(re.fullmatch(r"[A-Za-z0-9_-]+", iid) for iid in eligible["image_id"]):
            raise ValueError("The eligible cohort contains an unsafe image ID")
        if self.split == "internal_test":
            if set(eligible["tb_label"]) != {0, 1} or not eligible["active_tb_label"].dropna().isin([0, 1]).all():
                raise ValueError("The eligible internal test must have valid labels and both classes")
        return eligible.set_index("image_id").to_dict("index")

    def score(self, image, image_id, label, detection):
        c08, c09 = sealed_v2.score_image(image, image_id, "tbx11k", self.split, self.bundle)
        if (c08["image_id"], c09["image_id"], c08["model_id"], c08["model_sha"]) != (
                image_id, image_id, self.model_id, self.head_sha):
            raise ValueError("Scorer output does not match the frozen image and model")
        p_raw = float(c08["p_tb_raw"])
        if not 0 <= p_raw <= 1 or not math.isfinite(c08["logit_tb"]):
            raise ValueError("The served classifier returned an invalid score")
        self.c08.append(c08)
        self.c09.append(c09)
        if self.split == "internal_test":
            p_cal = self.scaler.calibrate(p_raw)
            lesions = detection["n_lesions_above_thr"] if self.link_enabled else 0
            self.scores.append({
                "image_id": image_id, "tb_label": label["tb_label"], "active_tb_label": label["active_tb_label"],
                "p_tb_raw": p_raw, "p_tb_cal": p_cal, "gate_pass": c09["gate_pass"],
                **triage_case(p_cal, lesions, self.lower, self.upper),
            })

    def write(self, out_dir, detections_doc, git_sha):
        expected = self.token_fields["eligible_denominator"]
        if len(self.c08) != expected or len(self.c09) != expected:
            raise ValueError("Combined prediction count differs from the frozen denominator")
        sealed_v2.write_tables(self.c08, self.c09, out_dir, "tbx11k", self.split)
        if self.split == "challenge_test":
            challenge._write_combined_submission(pd.DataFrame(self.c08), detections_doc, out_dir, git_sha)
        else:
            score_path = out_dir / "eligible_scores.csv"
            pd.DataFrame(self.scores).to_csv(score_path, index=False, mode="x")
            self._write_internal_tables(score_path)
        return sorted(out_dir.iterdir())

    def _write_internal_tables(self, score_path: Path):
        # P4 uses the same persisted predictions as the report handoff.
        scores = pd.read_csv(score_path, dtype={"image_id": str}, keep_default_na=False,
                             na_values={"active_tb_label": [""]}, float_precision="round_trip")
        if len(scores) != self.token_fields["eligible_denominator"] or not scores["image_id"].is_unique:
            raise ValueError("Saved predictions differ from the frozen cohort size")
        common = {"model_id": self.model_id}
        classification = tables.generate_table_12_1_classification(
            scores, seed=d21_derived_seed("p4_t12_1_internal_test_v1"), **common)
        calibration = tables.generate_table_12_2_calibration(
            scores, self.temperature, seed=d21_derived_seed("p4_t12_2_internal_test_v1"), **common)
        triage = tables.generate_table_12_3_triage(scores.drop(columns="tb_label"), scores, **common)
        for filename, table in (("t12_1_classification.csv", classification),
                                ("t12_2_calibration.csv", calibration), ("t12_3_triage.csv", triage)):
            table.to_csv(score_path.with_name(filename), index=False, mode="x")
