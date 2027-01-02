"""The 2024 server API adapter used by the #14 reproduction."""

import math
import sys
from pathlib import Path
from typing import Any

import pytest

# regressions/ is a plain directory at the repo root, not an installed package, and pytest
# only puts tests/ on the path; the scripts themselves run with `python -m` from the root.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from regressions.common import compare_runs
from regressions.legacy import (
    Interner,
    legacy_argv,
    legacy_params,
    legacy_to_dict,
    parse_legacy,
)


def _reply(tokens: list[tuple[str, list[tuple[str, float]]]], **extra: Any) -> dict[str, Any]:
    """A reply shaped like send_final_response at e5ca3937 (non-streamed, n_probs > 0)."""
    return {
        "content": "".join(t for t, _ in tokens),
        "slot_id": 0,
        "stop": True,
        "tokens_predicted": len(tokens),
        "tokens_evaluated": 7,
        "tokens_cached": 7 + len(tokens),
        "stopped_eos": False,
        "stopped_limit": True,
        "stopped_word": False,
        "timings": {"prompt_n": 7, "predicted_n": len(tokens)},
        "completion_probabilities": [
            {"content": t, "probs": [{"tok_str": s, "prob": p} for s, p in probs]}
            for t, probs in tokens
        ],
        **extra,
    }


def test_argv_uses_only_flags_from_the_2024_help() -> None:
    argv = legacy_argv(Path("bin/server"), Path("m.gguf"))(8123)
    flags = {a for a in argv if a.startswith("--")}
    assert flags == {
        "--model", "--host", "--port", "--parallel", "--ctx-size", "--threads", "--batch-size",
    }  # fmt: skip
    assert argv[argv.index("--host") + 1] == "127.0.0.1"
    assert argv[argv.index("--port") + 1] == "8123"


def test_params_use_slot_id_and_greedy_temperature() -> None:
    params = legacy_params("hi", cache_prompt=True, n_predict=4)
    assert params["slot_id"] == 0
    assert params["temperature"] == 0.0
    assert params["n_probs"] > 0
    assert not {"id_slot", "samplers", "return_tokens"} & params.keys()


def test_neutral_penalties_turn_off_every_repetition_penalty() -> None:
    params = legacy_params("hi", cache_prompt=False, n_predict=4, neutral_penalties=True)
    assert params["repeat_last_n"] == 0
    assert params["repeat_penalty"] == 1.0
    assert params["frequency_penalty"] == params["presence_penalty"] == 0.0
    assert "repeat_penalty" not in legacy_params("hi", cache_prompt=False, n_predict=4)


def test_parse_converts_probabilities_to_logprobs() -> None:
    reply = _reply([(" the", [(" the", 0.5), (" a", 0.25)]), (" cat", [(" cat", 1.0)])])
    comp = parse_legacy(reply, Interner())
    assert comp.token_strs == (" the", " cat")
    assert comp.logprobs[0] == pytest.approx(math.log(0.5))
    assert comp.logprobs[1] == pytest.approx(0.0)
    assert comp.top_logprobs[0][1]["logprob"] == pytest.approx(math.log(0.25))
    assert (comp.tokens_cached, comp.tokens_evaluated, comp.prompt_n) == (9, 7, 7)
    assert legacy_to_dict(comp)["stopped_limit"] is True


def test_zero_probability_has_no_logprob() -> None:
    comp = parse_legacy(_reply([("x", [("x", 1.0), ("y", 0.0)])]), Interner())
    assert comp.top_logprobs[0][1]["logprob"] is None


def test_shared_interner_lets_compare_runs_find_the_divergence() -> None:
    intern = Interner()
    base = parse_legacy(_reply([("a", [("a", 0.6), ("b", 0.4)]), ("c", [("c", 0.9)])]), intern)
    state = parse_legacy(
        _reply([("a", [("a", 0.6), ("b", 0.4)]), ("d", [("d", 0.7), ("c", 0.3)])]), intern
    )
    result = compare_runs(
        base.generated_token_ids, (base.logprobs, base.top_logprobs),
        state.generated_token_ids, (state.logprobs, state.top_logprobs),
    )  # fmt: skip
    first = result["first_divergence"]
    assert first["token_index"] == 1
    assert first["baseline_token_logprob_on_stateful"] == pytest.approx(math.log(0.3))
    assert first["stateful_top1_minus_top2_margin"] == pytest.approx(math.log(0.7) - math.log(0.3))


def test_reply_without_probabilities_is_rejected() -> None:
    reply = _reply([("a", [("a", 1.0)])])
    del reply["completion_probabilities"]
    with pytest.raises(ValueError, match="completion_probabilities"):
        parse_legacy(reply, Interner())


def test_count_mismatch_is_rejected() -> None:
    reply = _reply([("a", [("a", 1.0)])], tokens_predicted=2)
    with pytest.raises(ValueError, match="tokens_predicted 2"):
        parse_legacy(reply, Interner())
