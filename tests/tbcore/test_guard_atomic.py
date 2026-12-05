"""P4 gate token consumption is atomic: of several concurrent consumers exactly one wins."""
import json
import threading

import pytest

from tbcore.guard import SealedSplitAccessError, check_split_access


def _token(d):
    d.mkdir(parents=True, exist_ok=True)
    (d / "token_internal_test.json").write_text(json.dumps(
        {"token_id": "tok", "split": "internal_test", "consumed": False, "consumed_at": None}),
        encoding="utf-8")


def test_a_claim_by_another_process_refuses_even_if_the_json_is_not_yet_updated(tmp_path):
    _token(tmp_path)
    (tmp_path / "token_internal_test.json.consumed").write_text("x", encoding="utf-8")
    with pytest.raises(SealedSplitAccessError, match="consumed"):
        check_split_access("internal_test", token_dir=tmp_path, consume_token=True)


def test_concurrent_consumers_exactly_one_wins(tmp_path):
    _token(tmp_path)
    n = 8
    barrier = threading.Barrier(n)
    wins, refusals = [], []

    def consume():
        barrier.wait()
        try:
            check_split_access("internal_test", token_dir=tmp_path, consume_token=True)
            wins.append(1)
        except SealedSplitAccessError:
            refusals.append(1)

    threads = [threading.Thread(target=consume) for _ in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(wins) == 1 and len(refusals) == n - 1
    tok = json.loads((tmp_path / "token_internal_test.json").read_text(encoding="utf-8"))
    assert tok["consumed"] is True
