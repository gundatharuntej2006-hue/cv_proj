"""P1-07 -> C01 v1 builder (p1_data.c01_v1). Synthetic manifests and ledgers only."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from p1_data import c01_v1 as v1mod
from p1_data.c01_v1 import (EXCLUDE_REASON, EXCLUDED, MOVE_REASON, NeedsTeamDecision, ReviewIncomplete,
                            apply_review, c01_csv_bytes, compare_releases, frozen_rows_sha256,
                            read_c01, validate_v1)
from p1_data.splits import C01_COLUMNS, write_manifest
from tbcore.validators import validate_c01_splits

IMAGES = {  # image_id: (official_split, split, category)
    "tr1": ("train", "train", "healthy"), "tr2": ("train", "train", "sick_non_tb"),
    "tr3": ("train", "train", "active_tb"), "tr4": ("train", "train", "healthy"),
    "dv1": ("train", "development", "healthy"), "dv2": ("train", "development", "latent_tb"),
    "ca1": ("val", "calibration", "healthy"), "ca2": ("val", "calibration", "active_tb"),
    "ca3": ("val", "calibration", "sick_non_tb"),
    "it1": ("val", "internal_test", "healthy"), "it2": ("val", "internal_test", "active_latent_tb"),
    "it3": ("val", "internal_test", "sick_non_tb"),
}
TB = {"active_tb": (1, 1), "active_latent_tb": (1, 1), "latent_tb": (1, None),
      "healthy": (0, 0), "sick_non_tb": (0, 0)}


@pytest.fixture
def v0_path(tmp_path):
    rows = []
    for image, (official, split, category) in IMAGES.items():
        tb, active = TB[category]
        rows.append({"image_id": image, "rel_path": f"imgs/{image}.png", "official_split": official,
                     "split": split, "category": category, "tb_label": tb, "active_tb_label": active,
                     "has_boxes": tb == 1, "n_boxes": int(tb == 1), "dup_of": None,
                     "split_version": "v0", "seed": 7})
    frame = pd.DataFrame(rows)[C01_COLUMNS]
    frame["active_tb_label"] = frame["active_tb_label"].astype("Int8")
    path = tmp_path / "tbx11k_splits_v0.csv"
    write_manifest(frame, path)
    return path


@pytest.fixture
def v0(v0_path):
    return read_c01(v0_path)


def ledger(*pairs):
    """pairs: (image_a, image_b, verdict); splits are taken from IMAGES."""
    return pd.DataFrame([{"candidate_id": f"C{i:03d}", "image_id_a": a, "split_a": IMAGES[a][1],
                          "image_id_b": b, "split_b": IMAGES[b][1], "cosine_similarity": "0.99",
                          "duplicate_verdict": verdict} for i, (a, b, verdict) in enumerate(pairs)])


def build(v0, frame, **kwargs):
    """apply_review with the ledger's own candidates as the inventory, unless one is given."""
    kwargs.setdefault("inventory", frame.drop_duplicates("candidate_id"))
    return apply_review(v0, frame, **kwargs)


def split(result, image):
    return result.manifest.set_index("image_id").split[image]


def assert_valid(result, v0):
    report = validate_v1(result.manifest, v0, result.changes)
    assert report["all_pass"], [c for c in report["checks"] if not c["pass"]]
    return report


# --------------------------------------------------------------------------- outcomes


def test_not_duplicate_changes_nothing_but_the_version(v0, v0_path):
    result = build(v0, ledger(("tr1", "it1", "NOT_DUPLICATE"), ("tr2", "tr3", "NOT_DUPLICATE")))
    assert result.changes.empty
    assert result.manifest.drop(columns="split_version").equals(v0.drop(columns="split_version"))
    expected = v0_path.read_bytes().replace(b",v0,", b",v1,")
    assert c01_csv_bytes(result.manifest) == expected  # unchanged rows serialise byte-for-byte
    assert_valid(result, v0)


def test_cross_split_duplicate_excludes_the_later_split_image(v0):
    result = build(v0, ledger(("tr1", "it1", "DUPLICATE")))
    assert split(result, "it1") == EXCLUDED and split(result, "tr1") == "train"
    assert result.manifest.set_index("image_id").dup_of["it1"] == "tr1"
    change = result.changes.iloc[0]
    assert (change.image_id, change.from_split, change.to_split, change.reason) == (
        "it1", "internal_test", EXCLUDED, EXCLUDE_REASON)
    report = assert_valid(result, v0)
    assert report["n_excluded"] == 1 and report["split_sizes"]["internal_test"] == 2


def test_within_split_duplicate_excludes_image_b(v0):
    result = build(v0, ledger(("tr2", "tr3", "DUPLICATE")))
    assert split(result, "tr3") == EXCLUDED and split(result, "tr2") == "train"
    assert_valid(result, v0)


def test_unresolved_pair_moves_to_the_earlier_split_and_is_never_excluded(v0):
    result = build(v0, ledger(("tr1", "ca1", "INCONCLUSIVE")))
    assert split(result, "ca1") == "train" and split(result, "tr1") == "train"
    assert not result.manifest.split.eq(EXCLUDED).any()
    change = result.changes.iloc[0]
    assert (change.image_id, change.from_split, change.to_split, change.reason) == (
        "ca1", "calibration", "train", MOVE_REASON)
    assert_valid(result, v0)


def test_connected_unresolved_group_moves_together_to_its_earliest_split(v0):
    result = build(v0, ledger(("dv1", "ca1", "INCONCLUSIVE"), ("ca1", "it1", "INCONCLUSIVE")))
    assert {split(result, i) for i in ("dv1", "ca1", "it1")} == {"development"}
    moved = result.changes.set_index("image_id")
    assert set(moved.index) == {"ca1", "it1"}
    assert moved.candidate_ids["ca1"] == "C000;C001"  # ca1 is in both pairs
    assert_valid(result, v0)


def test_unresolved_pair_within_one_split_stays(v0):
    result = build(v0, ledger(("it1", "it2", "INCONCLUSIVE")))
    assert result.changes.empty
    assert_valid(result, v0)


def test_v1_passes_the_tbcore_c01_validator(v0, tmp_path):
    result = build(v0, ledger(("tr1", "it1", "DUPLICATE"), ("dv1", "ca2", "INCONCLUSIVE")))
    path = tmp_path / "v1.csv"
    path.write_bytes(c01_csv_bytes(result.manifest))
    validate_c01_splits(path)


# --------------------------------------------------------------------------- pending and gaps


def test_pending_pairs_block_v1(v0):
    with pytest.raises(ReviewIncomplete, match="1 pair"):
        build(v0, ledger(("tr1", "it1", "DUPLICATE"), ("tr2", "tr3", "PENDING")))


def test_pending_train_only_pairs_allowed_only_with_the_flag(v0):
    pairs = ledger(("tr1", "it1", "NOT_DUPLICATE"), ("tr2", "tr3", "PENDING"))
    result = build(v0, pairs, allow_pending_train_only=True)
    assert result.pending_train_only == ["C001"] and result.changes.empty
    with pytest.raises(ReviewIncomplete):  # pending pairs in evaluation splits still block
        build(v0, ledger(("it1", "it2", "PENDING")), allow_pending_train_only=True)
    with pytest.raises(ReviewIncomplete):
        build(v0, ledger(("tr1", "ca1", "PENDING")), allow_pending_train_only=True)


@pytest.mark.parametrize("pairs", [
    [("tr1", "ca1", "DUPLICATE"), ("ca1", "it1", "DUPLICATE")],      # duplicate chain
    [("tr1", "ca1", "DUPLICATE"), ("ca1", "it1", "INCONCLUSIVE")],   # duplicate meets unresolved
])
def test_cases_the_rules_do_not_cover_need_a_team_decision(v0, pairs):
    with pytest.raises(NeedsTeamDecision):
        build(v0, ledger(*pairs))


def test_duplicate_sharing_an_image_with_a_pending_pair_needs_a_decision(v0):
    with pytest.raises(NeedsTeamDecision):
        build(v0, ledger(("tr1", "tr2", "DUPLICATE"), ("tr2", "tr3", "PENDING")),
                     allow_pending_train_only=True)


def test_not_duplicate_may_share_an_image_with_a_duplicate(v0):
    result = build(v0, ledger(("tr1", "it1", "DUPLICATE"), ("it1", "it2", "NOT_DUPLICATE")))
    assert split(result, "it1") == EXCLUDED and split(result, "it2") == "internal_test"
    assert_valid(result, v0)


# --------------------------------------------------------------------------- ledger checks


def _bad(frame, **edit):
    frame = frame.copy()
    for column, value in edit.items():
        frame.loc[0, column] = value
    return frame


@pytest.mark.parametrize("edit, message", [
    ({"split_b": "calibration"}, "ledger says calibration"),
    ({"image_id_b": "zz9"}, "not in C01 v0"),
    ({"duplicate_verdict": "MAYBE"}, "unknown verdict"),
    ({"image_id_b": "tr1", "split_b": "train"}, "self-pair"),
])
def test_ledger_rows_are_checked_against_v0(v0, edit, message):
    with pytest.raises(ValueError, match=message):
        build(v0, _bad(ledger(("tr1", "it1", "DUPLICATE")), **edit))


def test_pair_order_must_follow_the_split_order(v0):
    frame = ledger(("it1", "tr1", "DUPLICATE"))
    with pytest.raises(ValueError, match="pair order"):
        build(v0, frame)


def test_repeated_candidates_and_pairs_are_rejected(v0):
    frame = ledger(("tr1", "it1", "DUPLICATE"), ("tr2", "it2", "NOT_DUPLICATE"))
    frame.loc[1, "candidate_id"] = "C000"
    with pytest.raises(ValueError, match="duplicate candidate_id"):
        build(v0, frame)
    with pytest.raises(ValueError, match="more than once"):
        build(v0, ledger(("tr1", "it1", "DUPLICATE"), ("tr1", "it1", "NOT_DUPLICATE")))


def test_v0_with_excluded_rows_is_refused(v0):
    done = build(v0, ledger(("tr1", "it1", "DUPLICATE"))).manifest
    with pytest.raises(ValueError, match="starts from v0"):
        build(done, ledger(("tr2", "tr3", "NOT_DUPLICATE")))


# --------------------------------------------------------------------------- validator catches tampering


def test_validator_flags_an_unlisted_change(v0):
    result = build(v0, ledger(("tr1", "it1", "DUPLICATE")))
    result.manifest.loc[result.manifest.image_id.eq("ca3"), "split"] = "train"
    assert not validate_v1(result.manifest, v0, result.changes)["all_pass"]


def test_validator_flags_a_move_to_a_later_split(v0):
    result = build(v0, ledger(("tr1", "ca1", "INCONCLUSIVE")))
    result.manifest.loc[result.manifest.image_id.eq("ca1"), "split"] = "internal_test"
    result.changes.loc[0, "to_split"] = "internal_test"
    assert not validate_v1(result.manifest, v0, result.changes)["all_pass"]


def test_validator_flags_exclusion_pointing_at_an_excluded_image(v0):
    result = build(v0, ledger(("tr1", "it1", "DUPLICATE")))
    result.manifest.loc[result.manifest.image_id.eq("it1"), "dup_of"] = "it1"
    result.changes.loc[0, "dup_of"] = "it1"
    assert not validate_v1(result.manifest, v0, result.changes)["all_pass"]


def test_validator_flags_a_changed_label(v0):
    result = build(v0, ledger(("tr1", "it1", "NOT_DUPLICATE")))
    result.manifest.loc[0, "category"] = "active_tb"
    assert not validate_v1(result.manifest, v0, result.changes)["all_pass"]


# --------------------------------------------------------------------------- CLI


def _args(tmp_path, v0_path, ledger_path, *extra):
    return ["--v0", str(v0_path), "--ledger", str(ledger_path), "--out", str(tmp_path / "out" / "v1.csv"),
            "--changes", str(tmp_path / "out" / "changes.csv"),
            "--report", str(tmp_path / "out" / "report.json"), *extra,
            *([] if "--inventory" in extra else ["--inventory", str(ledger_path)])]


def test_cli_publishes_validated_outputs_and_is_idempotent(tmp_path, v0_path):
    path = tmp_path / "ledger.csv"
    ledger(("tr1", "it1", "DUPLICATE"), ("dv1", "ca1", "INCONCLUSIVE")).to_csv(path, index=False)
    assert v1mod.main(_args(tmp_path, v0_path, path)) == 0
    report = json.loads((tmp_path / "out" / "report.json").read_text(encoding="utf-8"))
    assert report["all_pass"] and report["n_moved"] == 1 and report["n_excluded"] == 1
    assert report["publish"] == {"manifest": "created", "changes": "created"}
    assert report["rules"]["duplicate"].startswith("agreed")
    assert v1mod.main(_args(tmp_path, v0_path, path)) == 0
    report = json.loads((tmp_path / "out" / "report.json").read_text(encoding="utf-8"))
    assert report["publish"] == {"manifest": "unchanged", "changes": "unchanged"}


def test_cli_refuses_to_overwrite_different_outputs(tmp_path, v0_path):
    path = tmp_path / "ledger.csv"
    ledger(("tr1", "it1", "DUPLICATE")).to_csv(path, index=False)
    assert v1mod.main(_args(tmp_path, v0_path, path)) == 0
    ledger(("tr1", "it1", "NOT_DUPLICATE")).to_csv(path, index=False)
    before = (tmp_path / "out" / "v1.csv").read_bytes()
    assert v1mod.main(_args(tmp_path, v0_path, path)) == 2
    assert (tmp_path / "out" / "v1.csv").read_bytes() == before
    assert v1mod.main(_args(tmp_path, v0_path, path, "--force")) == 0


def test_cli_writes_nothing_when_review_is_incomplete(tmp_path, v0_path):
    path = tmp_path / "ledger.csv"
    ledger(("tr1", "it1", "PENDING")).to_csv(path, index=False)
    assert v1mod.main(_args(tmp_path, v0_path, path)) == 1
    out = tmp_path / "out"
    assert not (out / "v1.csv").exists() and not (out / "changes.csv").exists()
    assert not (out / "report.json").exists()
    failed = json.loads((out / "report.FAILED.json").read_text(encoding="utf-8"))
    assert failed["error"].startswith("ReviewIncomplete")


# --------------------------------------------------------------------------- follow-up release (v1.1)


V1_PAIRS = [("tr1", "it1", "DUPLICATE"), ("dv1", "ca1", "INCONCLUSIVE"), ("it2", "it3", "NOT_DUPLICATE")]


def _v1(v0):
    return build(v0, ledger(*V1_PAIRS, ("tr2", "tr3", "PENDING")),
                        allow_pending_train_only=True).manifest


def test_v1_1_with_train_only_outcomes_keeps_evaluation_rows_identical(v0):
    previous = _v1(v0)
    current = build(v0, ledger(*V1_PAIRS, ("tr2", "tr3", "DUPLICATE")), split_version="v1.1").manifest
    report = compare_releases(previous, current)
    assert report["all_pass"], [c for c in report["checks"] if not c["pass"]]
    assert report["n_changed_since_previous"] == 1
    assert frozen_rows_sha256(previous) == frozen_rows_sha256(current)


def test_v1_1_may_not_change_an_evaluation_row(v0):
    previous = _v1(v0)
    current = build(v0, ledger(*V1_PAIRS[:2], ("it2", "it3", "DUPLICATE"), ("tr2", "tr3", "DUPLICATE")),
                           split_version="v1.1").manifest
    report = compare_releases(previous, current)
    failed = {c["check"] for c in report["checks"] if not c["pass"]}
    assert not report["all_pass"]
    assert any("byte-for-byte" in name for name in failed)
    assert any("only previous train rows" in name for name in failed)


def test_v1_1_may_not_undo_an_earlier_exclusion(v0):
    previous = _v1(v0)
    current = previous.copy()
    current["split_version"] = "v1.1"
    current.loc[current.image_id.eq("it1"), ["split", "dup_of"]] = ["internal_test", None]
    assert not compare_releases(previous, current)["all_pass"]


def test_v1_1_must_have_a_new_split_version(v0):
    previous = _v1(v0)
    assert not compare_releases(previous, previous.copy())["all_pass"]


def test_cli_previous_release_check(tmp_path, v0_path, v0):
    previous = tmp_path / "v1.csv"
    previous.write_bytes(c01_csv_bytes(_v1(v0)))
    good, bad = tmp_path / "good.csv", tmp_path / "bad.csv"
    ledger(*V1_PAIRS, ("tr2", "tr3", "DUPLICATE")).to_csv(good, index=False)
    ledger(*V1_PAIRS[:2], ("it2", "it3", "DUPLICATE"), ("tr2", "tr3", "DUPLICATE")).to_csv(bad, index=False)
    extra = ["--split-version", "v1.1", "--previous", str(previous)]
    assert v1mod.main(_args(tmp_path, v0_path, good, *extra)) == 0
    report = json.loads((tmp_path / "out" / "report.json").read_text(encoding="utf-8"))
    assert report["previous"]["n_changed_since_previous"] == 1
    assert report["frozen_rows_sha256"] == frozen_rows_sha256(_v1(v0))
    out = tmp_path / "bad_out"
    args = ["--v0", str(v0_path), "--ledger", str(bad), "--out", str(out / "v1.csv"),
            "--changes", str(out / "changes.csv"), "--report", str(out / "report.json"), *extra,
            "--inventory", str(good)]
    assert v1mod.main(args) == 1
    assert not (out / "v1.csv").exists() and (out / "report.FAILED.json").exists()


# --------------------------------------------------------------------------- inventory coverage (P4, PR #7)

INVENTORY = ledger(("tr1", "it1", "PENDING"), ("dv1", "ca1", "PENDING"), ("tr2", "tr3", "PENDING"))


def _verdicts(*verdicts):
    frame = INVENTORY.copy()
    frame["duplicate_verdict"] = list(verdicts)
    return frame


def test_header_only_ledger_is_rejected(v0):
    with pytest.raises(ReviewIncomplete, match="3 of 3 inventory candidate"):
        apply_review(v0, INVENTORY.iloc[0:0], inventory=INVENTORY)


def test_ledger_missing_a_candidate_is_rejected_even_if_train_only(v0):
    complete = _verdicts("NOT_DUPLICATE", "NOT_DUPLICATE", "PENDING")
    for dropped in range(3):
        partial = complete.drop(index=dropped)
        with pytest.raises(ReviewIncomplete, match="1 of 3 inventory candidate"):
            apply_review(v0, partial, inventory=INVENTORY, allow_pending_train_only=True)


def test_train_only_deferral_still_works_when_the_row_is_present(v0):
    result = apply_review(v0, _verdicts("NOT_DUPLICATE", "NOT_DUPLICATE", "PENDING"), inventory=INVENTORY,
                          allow_pending_train_only=True)
    assert result.pending_train_only == ["C002"]
    with pytest.raises(ReviewIncomplete):
        apply_review(v0, _verdicts("NOT_DUPLICATE", "NOT_DUPLICATE", "PENDING"), inventory=INVENTORY)


def test_candidate_outside_the_inventory_is_rejected(v0):
    frame = pd.concat([_verdicts("NOT_DUPLICATE", "NOT_DUPLICATE", "NOT_DUPLICATE"),
                       ledger(("tr4", "ca3", "NOT_DUPLICATE")).assign(candidate_id="C999")], ignore_index=True)
    with pytest.raises(ValueError, match="not in the agreed inventory"):
        apply_review(v0, frame, inventory=INVENTORY)


def test_candidate_with_a_different_pair_is_rejected(v0):
    frame = _verdicts("NOT_DUPLICATE", "NOT_DUPLICATE", "NOT_DUPLICATE")
    frame.loc[0, ["image_id_b", "split_b"]] = ["it2", "internal_test"]
    with pytest.raises(ValueError, match="differ from the inventory pair"):
        apply_review(v0, frame, inventory=INVENTORY)


def test_empty_inventory_is_rejected(v0):
    with pytest.raises(ValueError, match="inventory is empty"):
        apply_review(v0, _verdicts("NOT_DUPLICATE", "NOT_DUPLICATE", "NOT_DUPLICATE"), inventory=INVENTORY.iloc[0:0])


def test_cli_header_only_ledger_publishes_nothing(tmp_path, v0_path):
    inventory, empty = tmp_path / "inventory.csv", tmp_path / "empty.csv"
    INVENTORY.to_csv(inventory, index=False)
    INVENTORY.iloc[0:0].to_csv(empty, index=False)
    args = _args(tmp_path, v0_path, empty, "--inventory", str(inventory))
    assert v1mod.main(args) == 1
    out = tmp_path / "out"
    assert not (out / "v1.csv").exists() and not (out / "changes.csv").exists()
    assert not (out / "report.json").exists()
    failed = json.loads((out / "report.FAILED.json").read_text(encoding="utf-8"))
    assert failed["error"].startswith("ReviewIncomplete") and failed["inputs"]["inventory_candidates"] == 3


def test_cli_incomplete_ledger_publishes_nothing(tmp_path, v0_path):
    inventory, partial = tmp_path / "inventory.csv", tmp_path / "partial.csv"
    INVENTORY.to_csv(inventory, index=False)
    _verdicts("NOT_DUPLICATE", "NOT_DUPLICATE", "PENDING").iloc[:2].to_csv(partial, index=False)
    args = _args(tmp_path, v0_path, partial, "--inventory", str(inventory), "--allow-pending-train-only")
    assert v1mod.main(args) == 1
    assert not (tmp_path / "out" / "v1.csv").exists()
