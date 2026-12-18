"""Reproduce Candidate #17 (PR #24411): an SWA checkpoint claims a wider range than it holds.

Conversation from the script attached to PR #24411 (checkpoint-restore-repro.py, sha256
bb931f008bb8e46b14b631d74ed25f0fffd81752b6c159956ea1abf98e8be501): a first turn with ~35 log
lines and a secret word, 3 growth turns of more logs, then the first turn sent again. Every turn
is rendered with the server's /apply-template, tokenized with /tokenize, and sent to
/completion as token ids with greedy_params (max 512 tokens, as in the script).

- stateful: the final re-send of the first turn, after the growth turns, cache_prompt on.
- state-free: a fresh server given the first turn's ids once, caching off.
- healthy control: a fresh server; the first turn, then the first turn again at once (cache
  reuse with no growth). Must not diverge.
"""

from __future__ import annotations

import argparse
import json
import re
import tempfile
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from regressions.common import (
    RunArtifacts,
    compare_runs,
    completion_to_dict,
    greedy_params,
    load_provenance,
    run_fresh_trials,
    settings,
)
from sbv.client import Completion, parse_completion
from sbv.config import ServerSettings, server_argv
from sbv.server import Server

N_PREDICT = 512
N_GROW_TURNS = 3
SYSTEM = "You are a log analysis assistant. Answer concisely."
CHECKPOINT_EVENTS = {
    "created": re.compile(r"created context checkpoint \d+ of \d+"),
    "restored": re.compile(r"restored context checkpoint"),
    "erased_invalidated": re.compile(r"erased invalidated context checkpoint"),
    "erased_old": re.compile(r"erasing old context checkpoint"),
}
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def filler(n_lines: int, salt: str) -> str:
    # Copied from the PR's script: incompressible-ish log lines, ~20 tokens each.
    return "\n".join(
        f"2026-06-10T12:{i % 60:02d}:{(7 * i) % 60:02d}Z service-{salt} "
        f"request_id={salt}-{i:04d} status=200 latency_ms={3 * i + 17}"
        for i in range(n_lines)
    )


FIRST_TURN = [
    {"role": "system", "content": SYSTEM},
    {
        "role": "user",
        "content": "Here is a block of service logs:\n\n"
        + filler(35, "a")
        + '\n\nThe secret word for this incident is "pineapple".'
        " What is the secret word? Reply with just the secret word.",
    },
]


@dataclass(frozen=True)
class Spec:
    server_bin: Path
    model: Path
    cfg: ServerSettings


def _post(url: str, payload: object) -> Any:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with _OPENER.open(req, timeout=1200) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {url}: {body}") from exc


def _ids(url: str, messages: Sequence[dict[str, str]]) -> list[int]:
    text = _post(f"{url}/apply-template", {"messages": list(messages)})["prompt"]
    bos = _post(f"{url}/tokenize", {"content": "", "add_special": True})["tokens"]
    ids = [int(t) for t in _post(f"{url}/tokenize", {"content": text, "add_special": False})[
        "tokens"
    ]]  # fmt: skip
    if bos and ids[:1] != bos:
        ids = [*bos, *ids]
    if bos and ids[1:2] == bos:
        raise RuntimeError("prompt starts with two BOS tokens")
    return ids


def _complete(url: str, ids: Sequence[int], cache: bool) -> Completion:
    payload = greedy_params(cache_prompt=cache, n_predict=N_PREDICT, id_slot=0)
    payload["prompt"] = list(ids)
    return parse_completion(_post(f"{url}/completion", payload))


def _serve(spec: Spec, log: Path, body: Callable[[str], Any]) -> tuple[Any, list[str], list[str]]:
    log.unlink(missing_ok=True)
    with tempfile.TemporaryDirectory(prefix="sbv-repro17-") as tmp:
        slot_dir = Path(tmp)

        def argv(port: int) -> list[str]:
            return server_argv(
                spec.cfg, binary=spec.server_bin, model=spec.model, port=port, slot_dir=slot_dir
            )

        with Server(argv, log, startup_timeout_s=180, stop_timeout_s=10) as srv:
            result = body(f"http://127.0.0.1:{srv.port}")
            return result, list(srv.argv), sorted(srv.stripped_env)


def _events(log: Path) -> dict[str, int]:
    text = log.read_text(encoding="utf-8", errors="replace")
    return {name: len(rx.findall(text)) for name, rx in CHECKPOINT_EVENTS.items()}


def _turn(comp: Completion, ids: Sequence[int]) -> dict[str, Any]:
    return {"prompt_tokens": len(ids), "cache_n": comp.cache_n, **completion_to_dict(comp)}


def _stateful(spec: Spec, log: Path) -> dict[str, Any]:
    def body(url: str) -> dict[str, Any]:
        first_ids = _ids(url, FIRST_TURN)
        first = _complete(url, first_ids, True)
        turns = [{"label": "first_turn", **_turn(first, first_ids)}]
        messages = [*FIRST_TURN, {"role": "assistant", "content": first.generated_text}]
        for t in range(N_GROW_TURNS):
            messages.append({"role": "user", "content": "More logs:\n\n" + filler(35, f"b{t}")
                             + "\n\nSummarize these in one sentence."})  # fmt: skip
            ids = _ids(url, messages)
            comp = _complete(url, ids, True)
            turns.append({"label": f"grow_{t + 1}", **_turn(comp, ids)})
            messages.append({"role": "assistant", "content": comp.generated_text})
        again = _complete(url, first_ids, True)
        turns.append({"label": "first_turn_again", **_turn(again, first_ids)})
        return {"first_ids": first_ids, "turns": turns, "first": first, "final": again}

    res, argv, stripped = _serve(spec, log, body)
    return {**res, "argv": argv, "stripped_env_names": stripped, "checkpoints": _events(log)}


def _state_free(spec: Spec, log: Path, ids: Sequence[int]) -> Completion:
    comp: Completion
    comp, _, _ = _serve(spec, log, lambda url: _complete(url, ids, False))
    return comp


def _control(spec: Spec, log: Path, ids: Sequence[int]) -> dict[str, Any]:
    def body(url: str) -> tuple[Completion, Completion]:
        return _complete(url, ids, True), _complete(url, ids, True)

    (first, again), _, _ = _serve(spec, log, body)
    return {"first": first, "again": again, "checkpoints": _events(log)}


def _cmp(base: Completion, state: Completion) -> dict[str, Any]:
    return compare_runs(
        base.generated_token_ids, (base.logprobs, base.top_logprobs),
        state.generated_token_ids, (state.logprobs, state.top_logprobs),
    )  # fmt: skip


def _execute(spec: Spec, art: RunArtifacts, prov: dict[str, Any]) -> dict[str, Any]:
    st = _stateful(spec, art.stateful_log)
    base = _state_free(spec, art.baseline_log, st["first_ids"])
    ctrl_log = art.stateful_log.with_name(art.stateful_log.stem + "-control.log")
    ctrl = _control(spec, ctrl_log, st["first_ids"])
    final: Completion = st["final"]
    return {
        **prov, "argv": st["argv"], "stripped_env_names": st["stripped_env_names"],
        "first_turn_token_count": len(st["first_ids"]), "n_predict": N_PREDICT,
        "stateful_turns": st["turns"], "stateful_checkpoints": st["checkpoints"],
        "secret_word_in_final": "pineapple" in final.generated_text.lower(),
        "state_free": completion_to_dict(base),
        "control": {"again": _turn(ctrl["again"], st["first_ids"]),
                    "checkpoints": ctrl["checkpoints"]},
        "comparison": _cmp(base, final),
        "comparisons": {"control_again_vs_state_free": _cmp(base, ctrl["again"]),
                        "first_turn_on_stateful_server_vs_state_free": _cmp(base, st["first"])},
    }  # fmt: skip


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server-bin", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--cache-ram", type=int, required=True)
    args = parser.parse_args(argv)
    p = load_provenance(args.server_bin, args.model)
    cfg = settings(parallel=1, cache_ram=args.cache_ram, cache_prompt=True, ctx_size=8192,
                   ctx_checkpoints=32, checkpoint_min_step=256, swa_full=False)  # fmt: skip
    prov = {"candidate": 17, "pr": 24411, "engine_commit": p.engine_commit,
            "binary_sha256": p.binary_sha256, "model_sha256": p.model_sha256,
            "model": args.model.name, "cache_ram": args.cache_ram}  # fmt: skip
    spec = Spec(args.server_bin, args.model, cfg)
    run_fresh_trials(
        out_path=args.out, runs=args.runs, execute_one=lambda art: _execute(spec, art, prov)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
