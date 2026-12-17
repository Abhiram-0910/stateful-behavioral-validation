"""Evidence that a turn exercised the state it was meant to, from its reply, its state events
and the server log. `tokens_cached` is never used: it is the slot size after generation."""

import re
from collections.abc import Mapping, Sequence
from typing import Any

from sbv.cases import MECHANISMS
from sbv.config import ServerSettings
from sbv.errors import ProbeError

# Formats copied from a pinned-engine log (server-context.cpp:3805 and the `new prompt` line).
_NEW_PROMPT = re.compile(r"\| task (\d+) \| new prompt, .*task\.n_tokens = (\d+)$", re.MULTILINE)
_SHIFT = re.compile(
    r"\| task (\d+) \| slot context shift, n_keep = (\d+), n_left = (\d+), n_discard = (\d+)$",
    re.MULTILINE,
)


def context_shifts(log: str, prompt_lengths: Sequence[int]) -> list[list[dict[str, int]]]:
    """For each completion one process served, in order, the shifts its task logged.

    `log` is that process's log, read after it stopped. The k-th `new prompt` line belongs to
    the k-th completion, which its prompt length confirms.
    """
    prompts = [(int(task), int(n)) for task, n in _NEW_PROMPT.findall(log)]
    if len(prompts) < len(prompt_lengths):
        raise ProbeError(
            f"{len(prompt_lengths)} completions but {len(prompts)} 'new prompt' lines in the log"
        )
    shifts: dict[int, list[dict[str, int]]] = {}
    for task, n_keep, n_left, n_discard in _SHIFT.findall(log):
        found = {"n_keep": int(n_keep), "n_left": int(n_left), "n_discard": int(n_discard)}
        shifts.setdefault(int(task), []).append(found)
    result = []
    for k, ((task, logged), length) in enumerate(zip(prompts, prompt_lengths, strict=False)):
        if logged != length:
            message = f"logged task.n_tokens = {logged}, but its prompt has {length} tokens"
            raise ProbeError(f"completion {k} {message}")
        result.append(shifts.get(task, []))
    return result


def exercised(turn: Mapping[str, Any], server: ServerSettings) -> dict[str, Any]:
    """The mechanisms the turn shows evidence of, and whether a replayed turn lacks any."""
    cache_hit = turn["cache_n"] > 0 and turn["cache_n"] == turn["cache_n_expected"]
    restores = [event for event in turn["state_events"] if event["event"] == "restore"]
    observed = {
        "prompt_cache": cache_hit,
        # A batch holds at most batch_size prompt tokens (server-context.cpp:4442).
        "batch_split": turn["prompt_n"] > server.batch_size,
        # With context shift on, only a shift sets truncated (server-context.cpp:3826).
        "context_shift": server.context_shift
        and turn["truncated"]
        and bool(turn["context_shifts"]),
        "restore": cache_hit
        and any(e["accepted"] is True and e["n_restored"] > 0 for e in restores),
        "restore_rejected": any(event["accepted"] is False for event in restores),
    }
    found = [mechanism for mechanism in MECHANISMS if observed[mechanism]]
    missing = not found or any(mechanism not in found for mechanism in turn["expected"])
    return {"exercised": found, "not_exercised": bool(turn["replayed"] and missing)}
