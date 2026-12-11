"""Sealed-split guard refusals that do not depend on the consuming path."""

import pytest

from tbcore.guard import SealedSplitAccessError, check_split_access
from tests.gate_tokens import write_gate_token


def _token(d, **fields):
    """A gate-issued internal_test token file (with its audit line); fields override the token."""
    write_gate_token(d, fields.pop("split", "internal_test"), file_split="internal_test", **fields)


def test_check_only_access_is_refused_once_the_token_is_claimed(tmp_path):
    # The claim file is the record of consumption; a check that does not consume (scoring
    # with the token checked) must honour it even when the JSON still says unconsumed.
    _token(tmp_path)
    (tmp_path / "token_internal_test.json.consumed").write_text("x", encoding="utf-8")
    with pytest.raises(SealedSplitAccessError, match="already been consumed"):
        check_split_access("internal_test", token_dir=tmp_path, consume_token=False)


def test_hand_reset_consumed_flag_does_not_reopen_the_split(tmp_path):
    _token(tmp_path)
    assert check_split_access("internal_test", token_dir=tmp_path, consume_token=True)
    _token(tmp_path)   # JSON edited back to consumed=false; the claim file remains
    for consume in (False, True):
        with pytest.raises(SealedSplitAccessError, match="already been consumed"):
            check_split_access("internal_test", token_dir=tmp_path, consume_token=consume)


def test_token_for_another_split_is_refused(tmp_path):
    _token(tmp_path, split="challenge_test")
    with pytest.raises(SealedSplitAccessError, match="Token mismatch"):
        check_split_access("internal_test", token_dir=tmp_path, consume_token=False)
    assert not (tmp_path / "token_internal_test.json.consumed").exists()


def test_unreadable_token_is_refused(tmp_path):
    tmp_path.mkdir(exist_ok=True)
    (tmp_path / "token_internal_test.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(SealedSplitAccessError, match="Failed to read"):
        check_split_access("internal_test", token_dir=tmp_path)


def test_ood_role_needs_its_own_token_whatever_the_split(tmp_path):
    _token(tmp_path)   # an internal_test token does not open the ood_eval role
    with pytest.raises(SealedSplitAccessError, match="ood_eval"):
        check_split_access("development", role="ood_eval", token_dir=tmp_path)
