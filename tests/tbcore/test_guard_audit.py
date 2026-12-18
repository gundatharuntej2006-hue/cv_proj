"""The guard accepts only gate-issued tokens: an exact matching line in gate_audit.jsonl next to it."""
import json

import pytest

from tbcore.guard import AUDIT_FIELDS, AUDIT_NAME, SealedSplitAccessError, check_split_access
from tests.gate_tokens import write_gate_token

CLAIM = "token_internal_test.json.consumed"


def _refused(d, match, consume=True):
    with pytest.raises(SealedSplitAccessError, match=match):
        check_split_access("internal_test", token_dir=d, consume_token=consume)
    assert not (d / CLAIM).exists()                       # a refusal spends nothing
    assert json.loads((d / "token_internal_test.json").read_text(encoding="utf-8"))["consumed"] is False


def test_the_helper_token_is_accepted(tmp_path):
    write_gate_token(tmp_path)
    assert check_split_access("internal_test", token_dir=tmp_path, consume_token=False)


@pytest.mark.parametrize("consume", [False, True])
def test_a_hand_written_token_is_refused(tmp_path, consume):
    tmp_path.mkdir(exist_ok=True)
    (tmp_path / "token_internal_test.json").write_text(json.dumps(
        {"token_id": "tok", "split": "internal_test", "consumed": False, "consumed_at": None}),
        encoding="utf-8")
    _refused(tmp_path, "missing or unreadable", consume)


def test_a_hand_written_token_with_every_field_but_no_audit_line_is_refused(tmp_path):
    path = write_gate_token(tmp_path)
    (tmp_path / AUDIT_NAME).write_text("", encoding="utf-8")   # the folder's audit has no line for it
    assert path.exists()
    _refused(tmp_path, "no line in")


@pytest.mark.parametrize("field", AUDIT_FIELDS)
def test_an_audit_line_differing_in_any_recorded_field_is_refused(tmp_path, field):
    write_gate_token(tmp_path, audit_overrides={field: "other"})
    _refused(tmp_path, "no line in")


# Editing the split is refused earlier, as a token mismatch (test_guard_refusals).
@pytest.mark.parametrize("field", [f for f in AUDIT_FIELDS if f != "split"])
def test_editing_a_recorded_field_of_an_issued_token_is_refused(tmp_path, field):
    path = write_gate_token(tmp_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    data[field] = data[field] + "0"
    path.write_text(json.dumps(data), encoding="utf-8")
    _refused(tmp_path, "no line in")


@pytest.mark.parametrize("field", [f for f in AUDIT_FIELDS if f != "split"])
def test_a_token_lacking_a_recorded_field_is_refused_even_with_a_matching_line(tmp_path, field):
    write_gate_token(tmp_path, **{field: None})            # the audit line carries the same null
    _refused(tmp_path, "lacks the issuer fields")


def test_a_line_for_another_split_does_not_open_this_one(tmp_path):
    write_gate_token(tmp_path, "challenge_test")           # gate-issued, other split
    path = write_gate_token(tmp_path, "internal_test", audit_overrides={"split": "challenge_test"})
    assert path.name == "token_internal_test.json"
    _refused(tmp_path, "no line in")


def test_the_audit_must_be_in_the_token_folder(tmp_path):
    write_gate_token(tmp_path / "elsewhere")
    d = tmp_path / "tokens"
    d.mkdir()
    (tmp_path / "elsewhere" / "token_internal_test.json").replace(d / "token_internal_test.json")
    _refused(d, "missing or unreadable")


@pytest.mark.parametrize("content", [b"{not json\n", b"[1, 2]\n", b"\xff\xfe\x00bad\n"])
def test_an_unreadable_audit_line_is_refused(tmp_path, content):
    write_gate_token(tmp_path)                             # the matching line comes after the bad one
    good = (tmp_path / AUDIT_NAME).read_bytes()
    (tmp_path / AUDIT_NAME).write_bytes(content + good)
    _refused(tmp_path, "unreadable")


def test_an_audit_that_is_not_a_file_is_refused(tmp_path):
    write_gate_token(tmp_path)
    (tmp_path / AUDIT_NAME).unlink()
    (tmp_path / AUDIT_NAME).mkdir()
    _refused(tmp_path, "missing or unreadable")


def test_refusal_messages_name_no_token_values(tmp_path):
    write_gate_token(tmp_path, token_id="tok_secret_value", audit_overrides={"token_id": "x"})
    with pytest.raises(SealedSplitAccessError) as e:
        check_split_access("internal_test", token_dir=tmp_path, consume_token=False)
    assert "tok_secret_value" not in str(e.value)


def test_the_consumed_token_is_replaced_whole_and_still_matches_its_line(tmp_path):
    write_gate_token(tmp_path)
    assert check_split_access("internal_test", token_dir=tmp_path, consume_token=True)
    data = json.loads((tmp_path / "token_internal_test.json").read_text(encoding="utf-8"))
    assert data["consumed"] is True and data["consumed_at"]
    assert sorted(p.name for p in tmp_path.iterdir()) == [AUDIT_NAME, "token_internal_test.json", CLAIM]
    with pytest.raises(SealedSplitAccessError, match="already been consumed"):
        check_split_access("internal_test", token_dir=tmp_path, consume_token=False)
