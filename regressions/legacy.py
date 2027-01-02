"""The HTTP API of the 2024 server builds (#14), which `sbv.client` and `common.greedy_params` do
not speak.

Read from `examples/server/server.cpp` at e5ca3937c685d6e012ac4db40555d6ec100ff03c:
- the slot field is `slot_id`; there is no `id_slot`, `samplers`, `return_tokens` or
  `timings.cache_n`;
- `completion_probabilities[i]` is `{"content": tok_str, "probs": [{"tok_str", "prob"}]}`, with
  probabilities and no token ids. With `temperature <= 0` and `n_probs > 0` the server applies a
  softmax over the whole vocabulary first, so `log(prob)` is a true log-probability;
- `/tokenize` takes no `add_special`, so prompts are sent as strings and the server adds BOS.

Token identity is the token string. Both sides of a comparison share one `Interner`, which
gives equal strings equal integers, so `common.compare_runs` can compare them. These integers
are not vocabulary ids.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_N_PROBS = 5
DEFAULT_SEED = 0
# Flags from docs/regressions-new/help/14-*.txt. Everything else AGENTS.md lists is absent
# from that build, so ABSENT_FLAGS is recorded with each run instead.
ABSENT_FLAGS = (
    "--flash-attn", "--fit", "--kv-unified", "--no-kv-unified", "--cache-ram",
    "--cache-prompt", "--no-cache-prompt", "--ctx-checkpoints", "--gpu-layers", "--device",
    "--ubatch-size", "--cache-type-k", "--cache-type-v", "--cache-idle-slots",
    "--no-cache-idle-slots", "--context-shift", "--no-context-shift", "--cache-reuse",
    "--checkpoint-min-step", "--swa-full", "--log-verbosity",
)  # fmt: skip
ABSENT_REQUEST_FIELDS = ("id_slot", "samplers", "return_tokens")


def legacy_argv(
    server_bin: Path, model: Path, *, ctx_size: int = 2048, threads: int = 8, batch_size: int = 512
) -> Callable[[int], list[str]]:
    """argv for sbv.server.Server, using only flags the 2024 build's --help lists."""

    def build(port: int) -> list[str]:
        return [
            str(server_bin), "--model", str(model),
            "--host", "127.0.0.1", "--port", str(port),
            "--parallel", "1", "--ctx-size", str(ctx_size),
            "--threads", str(threads), "--batch-size", str(batch_size),
        ]  # fmt: skip

    return build


# The 2024 sampler applies these penalties before the greedy pick (common/sampling.cpp), and
# its window holds the prompt only when cache_prompt is true. Defaults: 64, 1.1, 0, 0.
NEUTRAL_PENALTIES = {
    "repeat_last_n": 0,
    "repeat_penalty": 1.0,
    "frequency_penalty": 0.0,
    "presence_penalty": 0.0,
}


def legacy_params(
    prompt: str,
    *,
    cache_prompt: bool,
    n_predict: int,
    slot_id: int = 0,
    neutral_penalties: bool = False,
) -> dict[str, Any]:
    """neutral_penalties=False is #14 attempt 1 as run; attempt 2 turns the penalties off."""
    params = {
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": 0.0,
        "seed": DEFAULT_SEED,
        "n_probs": DEFAULT_N_PROBS,
        "cache_prompt": cache_prompt,
        "slot_id": slot_id,
    }
    return {**params, **NEUTRAL_PENALTIES} if neutral_penalties else params


@dataclass
class Interner:
    """Gives every distinct token string a small integer, the same one on every call."""

    ids: dict[str, int] = field(default_factory=dict)

    def __call__(self, token: str) -> int:
        return self.ids.setdefault(token, len(self.ids))


@dataclass(frozen=True)
class LegacyCompletion:
    token_strs: tuple[str, ...]
    generated_token_ids: tuple[int, ...]
    logprobs: tuple[float | None, ...]
    top_logprobs: tuple[tuple[dict[str, Any], ...], ...]
    content: str
    tokens_cached: int
    tokens_evaluated: int
    prompt_n: int
    stop_flags: dict[str, bool]


def _log(prob: object) -> float | None:
    if not isinstance(prob, int | float):
        raise ValueError(f"prob is not a number: {prob!r}")
    return math.log(prob) if prob > 0 else None


def _position(
    item: object, intern: Interner
) -> tuple[str, float | None, tuple[dict[str, Any], ...]]:
    if not isinstance(item, Mapping) or not isinstance(item.get("content"), str):
        raise ValueError(f"completion_probabilities entry has no string content: {item!r}")
    probs = item.get("probs")
    if not isinstance(probs, list) or not probs:
        raise ValueError(f"completion_probabilities entry has no probs: {item!r}")
    top = tuple(
        {"id": intern(str(p["tok_str"])), "tok_str": p["tok_str"], "logprob": _log(p["prob"])}
        for p in probs
    )
    token = item["content"]
    own = next((e["logprob"] for e in top if e["tok_str"] == token), None)
    return token, own, top


def parse_legacy(reply: Mapping[str, Any], intern: Interner) -> LegacyCompletion:
    """One non-streamed /completion reply of the 2024 server, sent with n_probs > 0."""
    items = reply.get("completion_probabilities")
    if not isinstance(items, list):
        raise ValueError(f"reply has no completion_probabilities list: {sorted(reply)}")
    predicted = reply.get("tokens_predicted")
    if predicted != len(items):
        raise ValueError(f"tokens_predicted {predicted!r} != {len(items)} probability entries")
    positions = [_position(item, intern) for item in items]
    timings = reply.get("timings")
    if not isinstance(timings, Mapping) or not isinstance(timings.get("prompt_n"), int):
        raise ValueError(f"reply has no timings.prompt_n: {timings!r}")
    return LegacyCompletion(
        token_strs=tuple(p[0] for p in positions),
        generated_token_ids=tuple(intern(p[0]) for p in positions),
        logprobs=tuple(p[1] for p in positions),
        top_logprobs=tuple(p[2] for p in positions),
        content=str(reply.get("content", "")),
        tokens_cached=int(reply["tokens_cached"]),
        tokens_evaluated=int(reply["tokens_evaluated"]),
        prompt_n=timings["prompt_n"],
        stop_flags={
            k: bool(reply.get(k)) for k in ("stopped_eos", "stopped_limit", "stopped_word")
        },
    )


def legacy_to_dict(comp: LegacyCompletion) -> dict[str, Any]:
    return {
        "token_strs": list(comp.token_strs),
        "interned_token_ids": list(comp.generated_token_ids),
        "logprobs": list(comp.logprobs),
        "top_logprobs": [list(t) for t in comp.top_logprobs],
        "content": comp.content,
        "tokens_cached": comp.tokens_cached,
        "tokens_evaluated": comp.tokens_evaluated,
        "prompt_n": comp.prompt_n,
        **comp.stop_flags,
    }
