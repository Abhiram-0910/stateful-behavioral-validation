"""Evidence that a turn exercised its state, from the reply and from real llama-server logs.

The fixtures are copied unchanged from CPU runs of the pinned engine: tests/fixtures/p1-chat.log
from a three-turn chat with the prompt cache on, tests/fixtures/shift.log from a turn that
generated past a 256-token context and was followed by a turn the engine refused.
"""

import dataclasses
from pathlib import Path
from typing import Any

import pytest

from sbv.config import ServerSettings
from sbv.errors import ProbeError
from sbv.evidence import context_shifts, exercised

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
SERVER = ServerSettings(
    "off", 1, "off", False, 0, True, False, True, 0, 8192,
    False, 0, 512, 0, "none", 8, 128, 32, "f16", "f16",
)  # fmt: skip


def log(name: str) -> str:
    return (FIXTURES / name).read_text()


def test_each_completion_gets_the_shifts_of_its_own_task() -> None:
    # Task 0 has 72 prompt tokens and one shift; task 201 is the refused 284-token request.
    shifts = context_shifts(log("shift.log"), [72, 284])
    assert shifts == [[{"n_keep": 1, "n_left": 254, "n_discard": 127}], []]


def test_completions_without_a_shift_get_none() -> None:
    assert context_shifts(log("p1-chat.log"), [37, 69, 157]) == [[], [], []]


def test_a_prompt_length_that_does_not_match_its_line_is_a_probe_error() -> None:
    with pytest.raises(ProbeError, match=r"completion 1 .*task\.n_tokens = 69.* 70 tokens"):
        context_shifts(log("p1-chat.log"), [37, 70, 157])


def test_more_completions_than_logged_prompts_is_a_probe_error() -> None:
    with pytest.raises(ProbeError, match=r"4 completions but 3 'new prompt' lines"):
        context_shifts(log("p1-chat.log"), [37, 69, 157, 200])


def turn(**changes: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "cache_n": 0,
        "cache_n_expected": 0,
        "prompt_n": 10,
        "truncated": False,
        "context_shifts": [],
        "expected": [],
        "replayed": True,
        "state_events": [],
    }
    return {**base, **changes}


RESTORED = {"event": "restore", "accepted": True, "n_restored": 44, "n_read": 999}
REFUSED = {"event": "restore", "accepted": False, "http_status": 400, "message": "Unable to"}
SHIFT = [{"n_keep": 1, "n_left": 254, "n_discard": 127}]


@pytest.mark.parametrize(
    ("changes", "mechanisms"),
    [
        ({}, []),
        ({"cache_n": 44, "cache_n_expected": 44}, ["prompt_cache"]),
        ({"cache_n": 43, "cache_n_expected": 44}, []),
        ({"cache_n": 45, "cache_n_expected": 44}, []),
        ({"prompt_n": 128}, []),
        ({"prompt_n": 129}, ["batch_split"]),
        ({"truncated": True, "context_shifts": SHIFT}, ["context_shift"]),
        ({"truncated": True}, []),
        ({"context_shifts": SHIFT}, []),
        (
            {"cache_n": 44, "cache_n_expected": 44, "state_events": [RESTORED]},
            ["prompt_cache", "restore"],
        ),
        ({"cache_n": 43, "cache_n_expected": 44, "state_events": [RESTORED]}, []),
        ({"state_events": [{**RESTORED, "n_restored": 0}]}, []),
        ({"state_events": [REFUSED]}, ["restore_rejected"]),
    ],
)
def test_each_mechanism_rule(changes: dict[str, Any], mechanisms: list[str]) -> None:
    assert exercised(turn(**changes), SERVER)["exercised"] == mechanisms


def test_a_shift_needs_context_shift_on() -> None:
    server = dataclasses.replace(SERVER, context_shift=False)
    assert exercised(turn(truncated=True, context_shifts=SHIFT), server)["exercised"] == []


@pytest.mark.parametrize(
    ("changes", "flag"),
    [
        ({"expected": ["prompt_cache"], "cache_n": 44, "cache_n_expected": 44}, False),
        ({"expected": ["prompt_cache"], "cache_n": 43, "cache_n_expected": 44}, True),
        ({"expected": ["prompt_cache", "batch_split"], "cache_n": 4, "cache_n_expected": 4}, True),
        ({"expected": [], "cache_n": 4, "cache_n_expected": 4}, False),
        ({"expected": []}, True),
        ({"expected": ["restore_rejected"], "state_events": [REFUSED]}, False),
        ({"expected": ["prompt_cache"], "replayed": False}, False),
        ({"expected": [], "replayed": False}, False),
    ],
)
def test_not_exercised(changes: dict[str, Any], flag: bool) -> None:
    assert exercised(turn(**changes), SERVER)["not_exercised"] is flag
