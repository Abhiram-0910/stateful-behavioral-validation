"""Candidate #16 (PR #12373), attempt 2: context shift against a no-shift reference.

Declared in docs/regressions-new.md before bad and fix were run. Each run uses two fresh servers
with the same prompt token ids and n_predict:
- shifted: ctx 512, so the server shifts the context once during generation;
- reference: ctx 2048, which never shifts.
The first token where they depart, and its margins on both sides, are recorded.

`select` (pinned v1.1.1 only) tries CANDIDATES in order on the reference side and keeps the first
whose output passes the degeneracy rule. `run` executes the chosen prompt on one binary.
"""

from __future__ import annotations

import argparse
import json
import re
import tempfile
import urllib.error
import urllib.request
from collections import Counter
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
    write_record,
)
from sbv.client import Completion, parse_completion
from sbv.config import server_argv
from sbv.server import Server

# Gemma 3 chat turn, written out so every commit tokenizes the same text (BOS added by /tokenize).
TEMPLATE = "<start_of_turn>user\n{msg}<end_of_turn>\n<start_of_turn>model\n"
CANDIDATES = {
    "c1_lighthouse": (
        "Write a long story about a lighthouse keeper's daughter during a winter storm on a "
        "rocky coast. Describe the village, the sea, the ships and the people in full "
        "paragraphs. Do not use lists, headings or bold text."
    ),
    "c2_river": (
        "Tell the story of a river from its source in the mountains to the sea, through the "
        "towns, farms and forests it passes, as one long piece of continuous prose without "
        "headings or lists."
    ),
    "c3_market": (
        "Describe one day in a busy market town a hundred years ago, from dawn to midnight, "
        "following several different people. Write it as flowing prose, without lists, "
        "headings or bold text."
    ),
}
# Set after `select` on v1.1.1, and committed before any bad or fix run.
CHOSEN: str | None = "c1_lighthouse"
N_PREDICT = 640
CTX_SHIFTED = 512
CTX_REFERENCE = 2048
NGRAM = 8
MAX_NGRAM_REPEATS = 3
START_OF_TURN_ID = 105
SHIFT_RE = re.compile(r"slot context shift, n_keep = (\d+), n_left = (\d+), n_discard = (\d+)")
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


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


def old_argv(server_bin: Path, model: Path, ctx: int, slot_dir: Path) -> Callable[[int], list[str]]:
    """The 2025-03 argv of regressions/16/repro.py, with the context size as a parameter."""

    def build(port: int) -> list[str]:
        return [
            str(server_bin), "--model", str(model),
            "--host", "127.0.0.1", "--port", str(port),
            "--parallel", "1", "--ctx-size", str(ctx),
            "--gpu-layers", "0", "--device", "none", "--threads", "8",
            "--batch-size", "512", "--ubatch-size", "512",
            "--cache-type-k", "f16", "--cache-type-v", "f16", "--cache-reuse", "0",
            "--slot-save-path", str(slot_dir), "--log-verbosity", "4",
        ]  # fmt: skip

    return build


def pinned_argv(
    server_bin: Path, model: Path, ctx: int, slot_dir: Path
) -> Callable[[int], list[str]]:
    cfg = settings(parallel=1, cache_ram=0, cache_prompt=False, context_shift=True, ctx_size=ctx)

    def build(port: int) -> list[str]:
        return server_argv(cfg, binary=server_bin, model=model, port=port, slot_dir=slot_dir)

    return build


ArgvFactory = Callable[[Path, Path, int, Path], Callable[[int], list[str]]]


@dataclass(frozen=True)
class Target:
    make: ArgvFactory
    server_bin: Path
    model: Path


def _complete(url: str, ids: Sequence[int]) -> Completion:
    payload = greedy_params(cache_prompt=False, n_predict=N_PREDICT, id_slot=0, ignore_eos=True)
    payload["prompt"] = list(ids)
    reply = _post(f"{url}/completion", payload)
    timings = reply.get("timings") if isinstance(reply, dict) else None
    if not isinstance(timings, dict) or not isinstance(timings.get("prompt_n"), int):
        raise RuntimeError(f"reply has no timings.prompt_n: {timings!r}")
    if "cache_n" not in timings:
        # The 2025-03 builds report no cache_n; caching is off, so prompt_n gives it.
        reply = {**reply, "timings": {**timings, "cache_n": len(ids) - timings["prompt_n"]}}
    return parse_completion(reply)


def _shifts(log: Path) -> list[tuple[int, int, int]]:
    text = log.read_text(encoding="utf-8", errors="replace")
    return [(int(a), int(b), int(c)) for a, b, c in SHIFT_RE.findall(text)]


def _serve(
    tgt: Target, ctx: int, log: Path, body: Callable[[str], Any]
) -> tuple[Any, list[str], list[str]]:
    log.unlink(missing_ok=True)
    with (
        tempfile.TemporaryDirectory(prefix="sbv-repro16n-") as tmp,
        Server(tgt.make(tgt.server_bin, tgt.model, ctx, Path(tmp)), log, 180, 10) as srv,
    ):
        result = body(f"http://127.0.0.1:{srv.port}")
        return result, list(srv.argv), sorted(srv.stripped_env)


def tokenize(tgt: Target, msg: str, log: Path) -> list[int]:
    def body(url: str) -> list[int]:
        res = _post(f"{url}/tokenize", {"content": TEMPLATE.format(msg=msg), "add_special": True})
        return [int(t) for t in res["tokens"]]

    ids: list[int]
    ids, _, _ = _serve(tgt, CTX_REFERENCE, log, body)
    if START_OF_TURN_ID not in ids:
        raise RuntimeError(f"<start_of_turn> was not parsed as a special token: {ids[:8]}")
    return ids


def max_ngram_repeats(tokens: Sequence[int], n: int = NGRAM) -> int:
    grams = Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))
    return max(grams.values(), default=0)


def _side(tgt: Target, ctx: int, ids: Sequence[int], log: Path) -> dict[str, Any]:
    comp, argv, stripped = _serve(tgt, ctx, log, lambda url: _complete(url, ids))
    return {"completion": comp, "argv": argv, "stripped_env": stripped, "shifts": _shifts(log)}


def _cmp(base: Completion, state: Completion) -> dict[str, Any]:
    return compare_runs(
        base.generated_token_ids, (base.logprobs, base.top_logprobs),
        state.generated_token_ids, (state.logprobs, state.top_logprobs),
    )  # fmt: skip


def _execute(
    bin_: Path, model: Path, ids: Sequence[int], art: RunArtifacts, prov: dict[str, str]
) -> dict[str, Any]:
    tgt = Target(old_argv, bin_, model)
    shifted = _side(tgt, CTX_SHIFTED, ids, art.stateful_log)
    ref = _side(tgt, CTX_REFERENCE, ids, art.baseline_log)
    if len(shifted["shifts"]) != 1 or ref["shifts"]:
        raise RuntimeError(f"expected 1 shift and 0: {shifted['shifts']} / {ref['shifts']}")
    n_keep, n_left, _ = shifted["shifts"][0]
    s_comp: Completion = shifted["completion"]
    r_comp: Completion = ref["completion"]
    return {
        "candidate": 16, "pr": 12373, "attempt": 2, **prov, "model": model.name,
        "prompt_key": CHOSEN, "prompt_ids": list(ids), "n_predict": N_PREDICT,
        "ctx_shifted": CTX_SHIFTED, "ctx_reference": CTX_REFERENCE,
        "argv_shifted": shifted["argv"], "argv_reference": ref["argv"],
        "stripped_env_names": sorted(set(shifted["stripped_env"]) | set(ref["stripped_env"])),
        "shifts_logged": shifted["shifts"],
        "generated_tokens_in_kv_at_shift": n_keep + n_left - len(ids),
        "shifted": completion_to_dict(s_comp), "reference": completion_to_dict(r_comp),
        "reference_max_8gram_repeats": max_ngram_repeats(r_comp.generated_token_ids),
        "shifted_max_8gram_repeats": max_ngram_repeats(s_comp.generated_token_ids),
        "comparison": _cmp(r_comp, s_comp),
    }  # fmt: skip


def select(bin_: Path, model: Path, out: Path) -> None:
    attempts: list[dict[str, Any]] = []
    for key, msg in CANDIDATES.items():
        log = out.with_name(f"{out.stem}-{key}.log")
        tgt = Target(pinned_argv, bin_, model)
        ids = tokenize(tgt, msg, log.with_suffix(".tok.log"))
        ref = _side(tgt, CTX_REFERENCE, ids, log)
        comp: Completion = ref["completion"]
        repeats = max_ngram_repeats(comp.generated_token_ids)
        attempts.append({
            "key": key, "prompt_tokens": len(ids), "argv": ref["argv"],
            "max_8gram_repeats": repeats, "passes": repeats <= MAX_NGRAM_REPEATS,
            "generated_text": comp.generated_text,
            "generated_count": len(comp.generated_token_ids),
        })  # fmt: skip
        print(json.dumps({k: v for k, v in attempts[-1].items() if k != "generated_text"}))
        if repeats <= MAX_NGRAM_REPEATS:
            break
    prov = load_provenance(bin_, model)
    write_record(out, {"engine_commit": prov.engine_commit, "binary_sha256": prov.binary_sha256,
                       "model_sha256": prov.model_sha256, "attempts": attempts})  # fmt: skip


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("select", "run"))
    parser.add_argument("--server-bin", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args(argv)
    if args.mode == "select":
        select(args.server_bin, args.model, args.out)
        return 0
    if CHOSEN is None:
        raise SystemExit("CHOSEN is not set: run `select` on v1.1.1 and commit the choice first")
    p = load_provenance(args.server_bin, args.model)
    prov = {"engine_commit": p.engine_commit, "binary_sha256": p.binary_sha256,
            "model_sha256": p.model_sha256}  # fmt: skip
    tok_log = args.out.with_name(args.out.stem + "-tok.log")
    ids = tokenize(Target(old_argv, args.server_bin, args.model), CANDIDATES[CHOSEN], tok_log)
    run_fresh_trials(
        out_path=args.out,
        runs=args.runs,
        execute_one=lambda art: _execute(args.server_bin, args.model, ids, art, prov),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
