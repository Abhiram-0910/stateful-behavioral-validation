"""Reproduce Candidate #10 (PR #30295): pinning a busy id_slot overwrites live KV."""

from __future__ import annotations

import argparse
import json
import tempfile
import threading
import time
import urllib.request
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from sbv.client import Client, Completion
from sbv.config import ServerSettings, server_argv
from sbv.server import Server

STORY = "Once upon a time a dragon named Ember guarded a golden key in a deep cave. " * 8
BREAD_PROMPT = "To bake bread, mix flour, water and salt, then"
FOLLOWUP_PROMPT = STORY + "The dragon"
N_PREDICT = 128
N_PROBS = 5
SEED = 0

_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _settings(*, parallel: int, cache_ram: int, cache_prompt: bool) -> ServerSettings:
    return ServerSettings(
        flash_attn="off",
        parallel=parallel,
        fit="off",
        kv_unified=False,
        cache_ram=cache_ram,
        cache_prompt=cache_prompt,
        cache_idle_slots=False,
        context_shift=False,
        cache_reuse=0,
        checkpoint_min_step=8192,
        swa_full=False,
        ctx_checkpoints=0,
        ctx_size=4096,
        gpu_layers=0,
        device="none",
        threads=8,
        batch_size=512,
        ubatch_size=512,
        cache_type_k="f16",
        cache_type_v="f16",
    )


def _greedy_params(*, cache_prompt: bool, n_predict: int, stream: bool = False) -> dict[str, Any]:
    params: dict[str, Any] = {
        "n_predict": n_predict,
        "temperature": 0.0,
        "samplers": ["temperature"],
        "seed": SEED,
        "n_probs": N_PROBS,
        "cache_prompt": cache_prompt,
        "id_slot": 0,
        "return_tokens": True,
    }
    if stream:
        params["stream"] = True
        params["ignore_eos"] = True
    else:
        params["ignore_eos"] = True
    return params


def _completion_to_dict(reply: Completion) -> dict[str, Any]:
    return {
        "generated_token_ids": list(reply.generated_token_ids),
        "generated_text": reply.generated_text,
        "logprobs": list(reply.logprobs),
        "top_logprobs": [
            list(entry) if entry is not None else None for entry in reply.top_logprobs
        ],
        "alignment": reply.alignment,
        "stop_type": reply.stop_type,
        "truncated": reply.truncated,
        "tokens_evaluated": reply.tokens_evaluated,
        "tokens_cached": reply.tokens_cached,
    }


def _extract_chunk_logprobs(chunk: Mapping[str, Any]) -> list[float | None]:
    probs = chunk.get("completion_probabilities")
    if not isinstance(probs, list):
        return []
    out: list[float | None] = []
    for item in probs:
        if isinstance(item, dict):
            val = item.get("logprob")
            out.append(None if val is None else float(val))
    return out


def _stream_with_busy_pin(
    base_url: str,
    bread_tokens: Sequence[int],
    followup_tokens: Sequence[int],
    client: Client,
) -> tuple[list[dict[str, Any]], dict[str, Any], float]:
    req_body = {
        "prompt": list(bread_tokens),
        **_greedy_params(cache_prompt=True, n_predict=N_PREDICT, stream=True),
    }
    request = urllib.request.Request(
        f"{base_url}/completion",
        json.dumps(req_body).encode(),
        {"Content-Type": "application/json"},
    )
    chunks: list[dict[str, Any]] = []
    pin_result: dict[str, Any] = {}
    pin_error: list[BaseException] = []
    pin_thread: threading.Thread | None = None
    pin_sent_at = 0.0

    def send_pin() -> None:
        try:
            reply = client.completion(
                followup_tokens,
                _greedy_params(cache_prompt=True, n_predict=4, stream=False),
            )
            pin_result["reply"] = _completion_to_dict(reply)
        except BaseException as exc:
            pin_error.append(exc)

    with _OPENER.open(request, timeout=300.0) as response:
        for raw_line in response:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if not payload or payload == "[DONE]":
                continue
            chunk: dict[str, Any] = json.loads(payload)
            chunks.append(chunk)
            if pin_thread is None and chunk.get("tokens"):
                pin_sent_at = time.monotonic()
                pin_thread = threading.Thread(target=send_pin, daemon=True)
                pin_thread.start()

    if pin_thread is not None:
        pin_thread.join(timeout=300.0)
        if pin_thread.is_alive():
            raise TimeoutError("pinned request thread did not finish within 300s")
    if pin_error:
        raise pin_error[0]
    return chunks, pin_result, pin_sent_at


def _collect_stream_tokens(
    chunks: Sequence[Mapping[str, Any]],
) -> tuple[list[int], list[float | None], str]:
    tokens: list[int] = []
    logprobs: list[float | None] = []
    text_parts: list[str] = []
    for chunk in chunks:
        chunk_tokens = chunk.get("tokens")
        if isinstance(chunk_tokens, list):
            tokens.extend(int(t) for t in chunk_tokens)
        logprobs.extend(_extract_chunk_logprobs(chunk))
        content = chunk.get("content")
        if isinstance(content, str):
            text_parts.append(content)
    return tokens, logprobs, "".join(text_parts)


def _compare_runs(
    baseline_tokens: Sequence[int],
    baseline_logprobs: Sequence[float | None],
    stateful_tokens: Sequence[int],
    stateful_logprobs: Sequence[float | None],
) -> dict[str, Any]:
    n_cmp = min(len(baseline_tokens), len(stateful_tokens))
    first_div: dict[str, Any] | None = None
    for i in range(n_cmp):
        if baseline_tokens[i] != stateful_tokens[i]:
            b_lp = baseline_logprobs[i] if i < len(baseline_logprobs) else None
            s_lp = stateful_logprobs[i] if i < len(stateful_logprobs) else None
            lp_diff = abs(s_lp - b_lp) if (b_lp is not None and s_lp is not None) else None
            first_div = {
                "token_index": i,
                "baseline_token_id": baseline_tokens[i],
                "stateful_token_id": stateful_tokens[i],
                "baseline_logprob": b_lp,
                "stateful_logprob": s_lp,
                "logprob_diff": lp_diff,
            }
            break

    max_lp_diff: float | None = None
    n_lp = min(len(baseline_logprobs), len(stateful_logprobs))
    for i in range(n_lp):
        b_lp = baseline_logprobs[i]
        s_lp = stateful_logprobs[i]
        if b_lp is not None and s_lp is not None:
            diff = abs(s_lp - b_lp)
            if max_lp_diff is None or diff > max_lp_diff:
                max_lp_diff = diff

    return {
        "tokens_match": first_div is None and len(baseline_tokens) == len(stateful_tokens),
        "compared_tokens": n_cmp,
        "baseline_count": len(baseline_tokens),
        "stateful_count": len(stateful_tokens),
        "first_divergence": first_div,
        "max_logprob_diff": max_lp_diff,
    }


def run_repro(server_bin: Path, model_path: Path, out_path: Path) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="sbv_repro10_") as tmp:
        tmp_dir = Path(tmp)
        base_cfg = _settings(parallel=1, cache_ram=0, cache_prompt=False)
        base_slots = tmp_dir / "base_slots"
        base_slots.mkdir()
        base_log = tmp_dir / "base.log"

        with Server(
            lambda port: server_argv(
                base_cfg, binary=server_bin, model=model_path, port=port, slot_dir=base_slots
            ),
            log_path=base_log,
            startup_timeout_s=180.0,
            stop_timeout_s=10.0,
        ) as base_srv:
            base_client = Client(base_srv.port, 300.0, base_srv.exit_code)
            story_tokens = base_client.tokenize(STORY, add_special=False, parse_special=False)
            bread_tokens = base_client.tokenize(BREAD_PROMPT, add_special=True, parse_special=False)
            followup_tokens = base_client.tokenize(
                FOLLOWUP_PROMPT, add_special=False, parse_special=False
            )
            base_req = _greedy_params(cache_prompt=False, n_predict=N_PREDICT, stream=False)
            base_reply = base_client.completion(bread_tokens, base_req)
            base_argv = list(base_srv.argv)

        state_cfg = _settings(parallel=2, cache_ram=1024, cache_prompt=True)
        state_slots = tmp_dir / "state_slots"
        state_slots.mkdir()
        state_log = tmp_dir / "state.log"

        with Server(
            lambda port: server_argv(
                state_cfg, binary=server_bin, model=model_path, port=port, slot_dir=state_slots
            ),
            log_path=state_log,
            startup_timeout_s=180.0,
            stop_timeout_s=10.0,
        ) as state_srv:
            state_client = Client(state_srv.port, 300.0, state_srv.exit_code)
            prime_req = _greedy_params(cache_prompt=True, n_predict=4, stream=False)
            prime_reply = state_client.completion(story_tokens, prime_req)
            chunks, pin_result, _ = _stream_with_busy_pin(
                f"http://127.0.0.1:{state_srv.port}",
                bread_tokens,
                followup_tokens,
                state_client,
            )
            state_argv = list(state_srv.argv)
            state_log_tail = state_srv.log_tail()

    stateful_tokens, stateful_logprobs, stateful_text = _collect_stream_tokens(chunks)
    comparison = _compare_runs(
        base_reply.generated_token_ids,
        base_reply.logprobs,
        stateful_tokens,
        stateful_logprobs,
    )

    record = {
        "candidate": 10,
        "server_bin": str(server_bin),
        "model": str(model_path),
        "prompts": {
            "story_tokens": story_tokens,
            "bread_tokens": bread_tokens,
            "followup_tokens": followup_tokens,
        },
        "state_free": {
            "argv": base_argv,
            "request": base_req,
            "reply": _completion_to_dict(base_reply),
        },
        "stateful": {
            "argv": state_argv,
            "prime_request": prime_req,
            "prime_reply": _completion_to_dict(prime_reply),
            "stream_request": _greedy_params(cache_prompt=True, n_predict=N_PREDICT, stream=True),
            "stream_chunks": chunks,
            "stream_tokens": stateful_tokens,
            "stream_logprobs": stateful_logprobs,
            "stream_text": stateful_text,
            "pin_request": _greedy_params(cache_prompt=True, n_predict=4, stream=False),
            "pin_reply": pin_result.get("reply"),
            "log_tail": state_log_tail,
        },
        "comparison": comparison,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server-bin", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    record = run_repro(args.server_bin, args.model, args.out)
    cmp = record["comparison"]
    print(json.dumps(cmp))


if __name__ == "__main__":
    main()
