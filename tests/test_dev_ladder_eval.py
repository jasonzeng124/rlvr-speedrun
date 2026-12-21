import importlib.util
from pathlib import Path

import pytest

from rlvr_speedrun import benchmark

SPEC = importlib.util.spec_from_file_location(
    "dev_ladder_eval", Path(__file__).resolve().parents[1] / "scripts/research/dev_ladder_eval.py")
dev_ladder_eval = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(dev_ladder_eval)


@pytest.fixture(autouse=True)
def keep_cap(monkeypatch):
    monkeypatch.setattr(benchmark, "V3_MAX_NEW_TOKENS", 1024)


def test_cap_unchanged_without_the_flag():
    assert dev_ladder_eval.lift_token_cap(["--model", "m", "--out", "o.json"]) == 1024


def test_cap_follows_an_explicit_request_in_either_spelling():
    assert dev_ladder_eval.lift_token_cap(["--max-new-tokens", "2048"]) == 2048
    benchmark.V3_MAX_NEW_TOKENS = 1024
    assert dev_ladder_eval.lift_token_cap(["--max-new-tokens=3072"]) == 3072


def test_shorter_request_keeps_the_cap_and_huge_request_fails():
    assert dev_ladder_eval.lift_token_cap(["--max-new-tokens", "512"]) == 1024
    with pytest.raises(SystemExit):
        dev_ladder_eval.lift_token_cap(["--max-new-tokens", "8192"])
