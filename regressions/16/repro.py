"""Reproduce Candidate #16 (PR #12373): Gemma 3 SWA layers shifted with the wrong RoPE base.

Each run, on fresh servers with the same commit-compatible argv (ctx 512, one slot):
- stateful: turn 1 fills the context so the server shifts it once during generation. Turn 2
  sends exactly the tokens the slot kept (computed from the shift line in the server log) plus a
  suffix, with cache_prompt, so the shifted KV is reused.
- state-free: a fresh server given the turn-2 token ids in one request, caching off.
- healthy control: a fresh server; turn 1 sends the kept tokens (no shift), turn 2 the same
  turn-2 prompt with cache_prompt, so unshifted KV is reused. Must not diverge.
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
)
from sbv.client import Completion, parse_completion
from sbv.server import Server

STORY = (
    "The lighthouse keeper on Ardmore Point kept a ledger of every ship that passed the reef. "
    "In the winter of the great storm he wrote that the sea rose higher than the harbour wall, "
    "that the fishing boats were dragged up onto the shingle by the whole village, and that the "
    "lamp burned for nine nights without rest. His daughter carried oil up the spiral stair each "
    "evening, counting the one hundred and twelve steps aloud so that she would not lose her "
    "place in the dark. When the wind finally dropped, a schooner with torn sails limped into "
    "the bay, and its captain climbed the hill to thank them with a crate of oranges from Spain. "
)
N_TURN1_PROMPT = 480
N_TURN1_PREDICT = 64
N_PREDICT = 128
N_CTX = 512
SUFFIX = "\n\nQuestion: How many steps did the daughter count? Answer:"
SHIFT_RE = re.compile(r"slot context shift, n_keep = (\d+), n_left = (\d+), n_discard = (\d+)")
# Flags the pinned engine needs but this 2025-03 build does not have (from its --help).
DROPPED = {
    "--fit": "absent at this commit",
    "--kv-unified / --no-kv-unified": "absent at this commit",
    "--cache-ram": "absent; this build has no RAM prompt cache",
    "--cache-prompt / --no-cache-prompt": "absent; cache_prompt is set per request",
    "--ctx-checkpoints": "absent at this commit",
    "--checkpoint-min-step": "absent at this commit",
    "--cache-idle-slots / --no-cache-idle-slots": "absent at this commit",
    "--context-shift": "absent; context shift is on by default (--no-context-shift not passed)",
    "--swa-full": "absent at this commit",
    "--flash-attn on|off": "takes no value here (-fa enables); omitted, so flash attention is off",
}
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


@dataclass(frozen=True)
class Spec:
    server_bin: Path
    model: Path
    turn1_ids: tuple[int, ...]
    suffix_ids: tuple[int, ...]


def argv_for(spec: Spec, slot_dir: Path) -> Callable[[int], list[str]]:
    def build(port: int) -> list[str]:
        return [
            str(spec.server_bin), "--model", str(spec.model),
            "--host", "127.0.0.1", "--port", str(port),
            "--parallel", "1", "--ctx-size", str(N_CTX),
            "--gpu-layers", "0", "--device", "none", "--threads", "8",
            "--batch-size", "512", "--ubatch-size", "512",
            "--cache-type-k", "f16", "--cache-type-v", "f16", "--cache-reuse", "0",
            "--slot-save-path", str(slot_dir), "--log-verbosity", "4",
        ]  # fmt: skip

    return build


def _post(url: str, payload: object) -> Any:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with _OPENER.open(req, timeout=600) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {url}: {body}") from exc


def _complete(url: str, ids: Sequence[int], n_predict: int, cache: bool) -> Completion:
    payload = greedy_params(cache_prompt=cache, n_predict=n_predict, id_slot=0, ignore_eos=True)
    payload["prompt"] = list(ids)
    reply = _post(f"{url}/completion", payload)
    timings = reply.get("timings") if isinstance(reply, dict) else None
    if not isinstance(timings, dict) or not isinstance(timings.get("prompt_n"), int):
        raise RuntimeError(f"reply has no timings.prompt_n: {timings!r}")
    if "cache_n" not in timings:
        # This build does not report cache_n. Derive it from prompt_n so parse_completion
        # accepts the reply; the record names the value cache_n_derived_from_prompt_n.
        reply = {**reply, "timings": {**timings, "cache_n": len(ids) - timings["prompt_n"]}}
    return parse_completion(reply)


def reuse(comp: Completion) -> dict[str, Any]:
    return {"cache_n_derived_from_prompt_n": comp.cache_n, "prompt_n": comp.prompt_n}


def _shifts(log: Path) -> list[tuple[int, int, int]]:
    text = log.read_text(encoding="utf-8", errors="replace")
    return [(int(a), int(b), int(c)) for a, b, c in SHIFT_RE.findall(text)]


def _kept(full: Sequence[int], shifts: Sequence[tuple[int, int, int]]) -> list[int]:
    # Same rule as the server: drop n_discard tokens after the first n_keep, once per shift.
    kept = list(full)
    for n_keep, _, n_discard in shifts:
        kept = kept[:n_keep] + kept[n_keep + n_discard :]
    return kept


def _serve(spec: Spec, log: Path, body: Callable[[str], Any]) -> tuple[Any, list[str]]:
    log.unlink(missing_ok=True)
    with (
        tempfile.TemporaryDirectory(prefix="sbv-repro16-") as tmp,
        Server(argv_for(spec, Path(tmp)), log, startup_timeout_s=180, stop_timeout_s=10) as srv,
    ):
        result = body(f"http://127.0.0.1:{srv.port}")
        argv = list(srv.argv)
        stripped = sorted(srv.stripped_env)
    return result, [*argv, "# stripped env: " + ",".join(stripped)]


def _stateful(spec: Spec, log: Path) -> dict[str, Any]:
    def body(url: str) -> dict[str, Any]:
        t1 = _complete(url, spec.turn1_ids, N_TURN1_PREDICT, True)
        shifts = _shifts(log)
        if len(shifts) != 1:
            raise RuntimeError(f"expected 1 context shift in turn 1, log has {shifts}")
        full = [*spec.turn1_ids, *t1.generated_token_ids]
        turn2 = [*_kept(full, shifts), *spec.suffix_ids]
        t2 = _complete(url, turn2, N_PREDICT, True)
        return {"turn1": t1, "turn2_ids": turn2, "turn2": t2, "shifts": shifts}

    res: dict[str, Any]
    res, argv = _serve(spec, log, body)
    total = _shifts(log)
    if total != res["shifts"]:
        raise RuntimeError(f"turn 2 shifted the context again: {total}")
    res["argv"] = argv
    return res


def _state_free(spec: Spec, log: Path, ids: Sequence[int]) -> tuple[Completion, list[str]]:
    comp, argv = _serve(spec, log, lambda url: _complete(url, ids, N_PREDICT, False))
    if _shifts(log):
        raise RuntimeError(f"state-free run shifted context: {_shifts(log)}")
    return comp, argv


def _control(spec: Spec, log: Path, kept: Sequence[int], turn2: Sequence[int]) -> Completion:
    def body(url: str) -> Completion:
        _complete(url, kept, 1, True)
        return _complete(url, turn2, N_PREDICT, True)

    comp: Completion
    comp, _ = _serve(spec, log, body)
    if _shifts(log):
        raise RuntimeError(f"control shifted context: {_shifts(log)}")
    return comp


def _cmp(base: Completion, state: Completion) -> dict[str, Any]:
    return compare_runs(
        base.generated_token_ids, (base.logprobs, base.top_logprobs),
        state.generated_token_ids, (state.logprobs, state.top_logprobs),
    )  # fmt: skip


def _execute(spec: Spec, art: RunArtifacts, prov: dict[str, str]) -> dict[str, Any]:
    st = _stateful(spec, art.stateful_log)
    turn2: list[int] = st["turn2_ids"]
    kept = turn2[: len(turn2) - len(spec.suffix_ids)]
    base, base_argv = _state_free(spec, art.baseline_log, turn2)
    ctrl_log = art.stateful_log.with_name(art.stateful_log.stem + "-control.log")
    ctrl = _control(spec, ctrl_log, kept, turn2)
    return {
        "candidate": 16, "pr": 12373, **prov, "model": spec.model.name,
        "argv": st["argv"], "baseline_argv": base_argv, "dropped_flags": DROPPED,
        "n_ctx": N_CTX, "turn1_prompt_tokens": len(spec.turn1_ids),
        "turn1_n_predict": N_TURN1_PREDICT, "n_predict": N_PREDICT,
        "shifts_logged": st["shifts"], "turn2_prompt_ids": turn2,
        "stateful": {"turn1": completion_to_dict(st["turn1"]),
                     "turn2": {**reuse(st["turn2"]), **completion_to_dict(st["turn2"])}},
        "state_free": completion_to_dict(base),
        "control": {**reuse(ctrl), **completion_to_dict(ctrl)},
        "comparison": _cmp(base, st["turn2"]),
        "comparisons": {"control_vs_state_free": _cmp(base, ctrl)},
    }  # fmt: skip


def _tokenize(server_bin: Path, model: Path) -> tuple[tuple[int, ...], tuple[int, ...]]:
    probe = Spec(server_bin, model, (), ())

    def body(url: str) -> tuple[list[int], list[int]]:
        story = _post(f"{url}/tokenize", {"content": STORY * 6, "add_special": True})["tokens"]
        suffix = _post(f"{url}/tokenize", {"content": SUFFIX, "add_special": False})["tokens"]
        return story, suffix

    with tempfile.TemporaryDirectory(prefix="sbv-repro16-tok-") as tmp:
        (story, suffix), _ = _serve(probe, Path(tmp) / "tok.log", body)
    if len(story) < N_TURN1_PROMPT:
        raise RuntimeError(f"story has {len(story)} tokens, need {N_TURN1_PROMPT}")
    return tuple(story[:N_TURN1_PROMPT]), tuple(suffix)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server-bin", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args(argv)
    p = load_provenance(args.server_bin, args.model)
    prov = {"engine_commit": p.engine_commit, "binary_sha256": p.binary_sha256,
            "model_sha256": p.model_sha256}  # fmt: skip
    turn1, suffix = _tokenize(args.server_bin, args.model)
    spec = Spec(args.server_bin, args.model, turn1, suffix)
    run_fresh_trials(
        out_path=args.out, runs=args.runs, execute_one=lambda art: _execute(spec, art, prov)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
