"""Reproduce Candidate #6 (PR #14742): multi-stream KV K-shift overwrites stream 0."""

from __future__ import annotations

import argparse
import json
import tempfile
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from regressions.common import (
    Provenance,
    compare_runs,
    completion_to_dict,
    greedy_params,
    load_provenance,
    write_record,
)
from sbv.client import Completion, parse_completion
from sbv.server import Server

PROMPT_SHIFT = (
    "Chapter One: The Lantern Keeper of Cape Marrow.\n"
    "Every November when the Atlantic fog rolled past the granite breakwater, "
    "Old Bramwell climbed the seventy-four iron steps of the lighthouse tower "
    "with a copper oil can in one hand and a brass ledger in the other. "
    "Inside the lens room, three polished mirrors caught the pale moonrise "
    "over the salt marshes while distant fishing trawlers sounded their low "
    "bronze horns through the drizzle. Down in the stone kitchen, his niece "
    "Clara tended a pot of spiced barley soup over birch embers and copied "
    "barometer figures onto slate tablets for the morning mail boat. Whenever "
    "a storm blew from the northeast, gulls sheltered along the leeward wall "
    "and tapped against the thick green glass until dawn.\n"
    "That evening Bramwell opened the cedar chest beside his desk and told "
    "Clara why the third mirror had been cracked since the winter of 1894, "
    "asking her to write every detail into the ledger before midnight arrived. "
) * 2
PROMPT_SUFFIX = " She dipped the brass pen and wrote:\n1."
N_PROMPT_PREFILL = 253
N_TURN1_PREDICT = 4
N_PREDICT = 128
N_CTX_PER_SEQ = 256
N_CTX_NO_SHIFT_PER_SEQ = 512
SET_ROWS_ENV = {"LLAMA_SET_ROWS": "1"}

_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


@dataclass(frozen=True)
class TrialSpec:
    server_bin: Path
    model_path: Path
    provenance: Provenance
    prompt_tokens: tuple[int, ...]
    suffix_tokens: tuple[int, ...]


@dataclass(frozen=True)
class SlotTarget:
    parallel: int
    ctx_size: int
    id_slot: int


@dataclass(frozen=True)
class ShiftOutcome:
    turn1_tokens: tuple[int, ...]
    kept_tokens: tuple[int, ...]
    completion: Completion
    cache_n: int | None
    argv: list[str]
    kv_unified_logged: str | None
    ctx_shift_count_in_log: int


def _commit_compatible_argv(
    server_bin: Path,
    model_path: Path,
    port: int,
    slot_dir: Path,
    target: SlotTarget,
) -> list[str]:
    # Buggy commit 01612b74090d lacks --no-kv-unified, --fit, --cache-ram, --ctx-checkpoints,
    # --cache-idle-slots, and --flash-attn <on|off>; context shift is enabled by default unless
    # --no-context-shift is passed, and LLAMA_SET_ROWS=1 disables forced kv_unified.
    return [
        str(server_bin),
        "--model",
        str(model_path),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--parallel",
        str(target.parallel),
        "--ctx-size",
        str(target.ctx_size),
        "--gpu-layers",
        "0",
        "--device",
        "none",
        "--threads",
        "8",
        "--batch-size",
        "512",
        "--ubatch-size",
        "512",
        "--cache-type-k",
        "f16",
        "--cache-type-v",
        "f16",
        "--cache-reuse",
        "0",
        "--slot-save-path",
        str(slot_dir),
        "--log-verbosity",
        "4",
    ]


def _post_json(url: str, payload: Mapping[str, Any], timeout_s: float = 180.0) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with _OPENER.open(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {url}: {err_body}") from exc
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise RuntimeError(f"unexpected JSON reply from {url}: {parsed!r}")
    if "error" in parsed:
        raise RuntimeError(f"server error payload from {url}: {parsed['error']}")
    return parsed


def _tokenize_once(server_bin: Path, model_path: Path) -> tuple[tuple[int, ...], tuple[int, ...]]:
    target = SlotTarget(parallel=1, ctx_size=N_CTX_PER_SEQ, id_slot=0)
    with tempfile.TemporaryDirectory(prefix="sbv-repro6-tok-") as tmp_dir:
        tmp = Path(tmp_dir)

        def argv(port: int) -> list[str]:
            return _commit_compatible_argv(server_bin, model_path, port, tmp, target)

        with Server(
            argv,
            tmp / "tokenize.log",
            startup_timeout_s=120,
            stop_timeout_s=10,
            extra_env=SET_ROWS_ENV,
        ) as srv:
            base_url = f"http://127.0.0.1:{srv.port}"
            p_res = _post_json(
                f"{base_url}/tokenize", {"content": PROMPT_SHIFT, "add_special": True}
            )
            s_res = _post_json(
                f"{base_url}/tokenize", {"content": PROMPT_SUFFIX, "add_special": False}
            )
            raw_p = [int(t) for t in p_res["tokens"]]
            if len(raw_p) < N_PROMPT_PREFILL:
                raise RuntimeError(
                    f"prompt has {len(raw_p)} tokens (< {N_PROMPT_PREFILL}); cannot slice"
                )
            p_tokens = tuple(raw_p[:N_PROMPT_PREFILL])
            s_tokens = tuple(int(t) for t in s_res["tokens"])
            return p_tokens, s_tokens


def _extract_completion(reply: Mapping[str, Any]) -> tuple[Completion, int | None]:
    timings = reply.get("timings")
    raw_cache_n = timings.get("cache_n") if isinstance(timings, dict) else None
    cache_n = int(raw_cache_n) if raw_cache_n is not None else None
    # Historical 2025 llama-server builds omit timings.cache_n; supply a dummy 0 only for
    # sbv.client.parse_completion while keeping the recorded cache_n as None.
    normalized: Mapping[str, Any] = reply
    if isinstance(timings, dict) and "cache_n" not in timings:
        normalized = {**reply, "timings": {**timings, "cache_n": 0}}
    completion = parse_completion(normalized)
    if len(completion.generated_token_ids) < N_PREDICT:
        raise RuntimeError(
            f"expected >= {N_PREDICT} generated tokens, got {len(completion.generated_token_ids)}"
        )
    return completion, cache_n


def _inspect_log(log_path: Path) -> tuple[str | None, int]:
    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    kv_line = next((line.strip() for line in log_text.splitlines() if "kv_unified" in line), None)
    shift_hits = sum(1 for line in log_text.splitlines() if "slot context shift" in line.lower())
    return kv_line, shift_hits


def _run_shift_case(spec: TrialSpec, log_path: Path, target: SlotTarget) -> ShiftOutcome:
    log_path.unlink(missing_ok=True)
    with tempfile.TemporaryDirectory(prefix="sbv-repro6-run-") as tmp_dir:
        slot_dir = Path(tmp_dir)

        def argv(port: int) -> list[str]:
            return _commit_compatible_argv(spec.server_bin, spec.model_path, port, slot_dir, target)

        with Server(
            argv,
            log_path,
            startup_timeout_s=120,
            stop_timeout_s=10,
            extra_env=SET_ROWS_ENV,
        ) as srv:
            base_url = f"http://127.0.0.1:{srv.port}"
            t1_payload = greedy_params(
                cache_prompt=True,
                n_predict=N_TURN1_PREDICT,
                id_slot=target.id_slot,
                ignore_eos=True,
            )
            t1_payload["prompt"] = list(spec.prompt_tokens)
            t1_reply = _post_json(f"{base_url}/completion", t1_payload, timeout_s=180.0)
            t1_tokens = tuple(int(t) for t in t1_reply["tokens"])
            if len(t1_tokens) < N_TURN1_PREDICT:
                raise RuntimeError(f"turn1 produced {len(t1_tokens)} tokens (< {N_TURN1_PREDICT})")

            kept_tokens = (
                spec.prompt_tokens[0],
                *spec.prompt_tokens[128:],
                *t1_tokens[:2],
            )
            t2_payload = greedy_params(
                cache_prompt=True,
                n_predict=N_PREDICT,
                id_slot=target.id_slot,
                ignore_eos=True,
            )
            t2_payload["prompt"] = [*kept_tokens, *spec.suffix_tokens]
            t2_reply = _post_json(f"{base_url}/completion", t2_payload, timeout_s=300.0)
            completion, cache_n = _extract_completion(t2_reply)
            used_argv = list(srv.argv)

    kv_line, shift_hits = _inspect_log(log_path)
    if shift_hits < 1:
        raise RuntimeError(f"expected >= 1 context shift in {log_path}, found {shift_hits}")
    return ShiftOutcome(
        turn1_tokens=t1_tokens,
        kept_tokens=kept_tokens,
        completion=completion,
        cache_n=cache_n,
        argv=used_argv,
        kv_unified_logged=kv_line,
        ctx_shift_count_in_log=shift_hits,
    )


def _run_no_shift_case(
    spec: TrialSpec,
    log_path: Path,
    target: SlotTarget,
    prompt_tokens: Sequence[int],
) -> ShiftOutcome:
    log_path.unlink(missing_ok=True)
    with tempfile.TemporaryDirectory(prefix="sbv-repro6-ctrl-") as tmp_dir:
        slot_dir = Path(tmp_dir)

        def argv(port: int) -> list[str]:
            return _commit_compatible_argv(spec.server_bin, spec.model_path, port, slot_dir, target)

        with Server(
            argv,
            log_path,
            startup_timeout_s=120,
            stop_timeout_s=10,
            extra_env=SET_ROWS_ENV,
        ) as srv:
            payload = greedy_params(
                cache_prompt=False,
                n_predict=N_PREDICT,
                id_slot=target.id_slot,
                ignore_eos=True,
            )
            payload["prompt"] = list(prompt_tokens)
            reply = _post_json(f"http://127.0.0.1:{srv.port}/completion", payload, timeout_s=300.0)
            completion, cache_n = _extract_completion(reply)
            used_argv = list(srv.argv)

    kv_line, shift_hits = _inspect_log(log_path)
    if shift_hits != 0:
        raise RuntimeError(f"expected 0 context shifts in control {log_path}, found {shift_hits}")
    return ShiftOutcome(
        turn1_tokens=(),
        kept_tokens=tuple(prompt_tokens),
        completion=completion,
        cache_n=cache_n,
        argv=used_argv,
        kv_unified_logged=kv_line,
        ctx_shift_count_in_log=shift_hits,
    )


def _side(
    comp: Completion,
) -> tuple[Sequence[float | None], Sequence[Sequence[Mapping[str, Any]] | None]]:
    return comp.logprobs, comp.top_logprobs


def _case_dict(outcome: ShiftOutcome, target: SlotTarget) -> dict[str, Any]:
    return {
        "parallel": target.parallel,
        "ctx_size": target.ctx_size,
        "id_slot": target.id_slot,
        "env": dict(SET_ROWS_ENV),
        "argv": outcome.argv,
        "kv_unified_logged": outcome.kv_unified_logged,
        "ctx_shift_count_in_log": outcome.ctx_shift_count_in_log,
        "turn1_tokens": list(outcome.turn1_tokens),
        "kept_tokens": list(outcome.kept_tokens),
        "cache_n": outcome.cache_n,
        "completion": completion_to_dict(outcome.completion),
    }


def _execute_one(spec: TrialSpec, out_json: Path, prefix: Path) -> dict[str, Any]:
    a_log = prefix.parent / f"{prefix.name}-a-stream1.log"
    b_log = prefix.parent / f"{prefix.name}-b-stream0.log"
    c_log = prefix.parent / f"{prefix.name}-c-single-stream.log"
    ctrl2_log = prefix.parent / f"{prefix.name}-ctrl-2stream-noshift.log"
    ctrl1_log = prefix.parent / f"{prefix.name}-ctrl-1stream-noshift.log"

    a_target = SlotTarget(parallel=2, ctx_size=N_CTX_PER_SEQ * 2, id_slot=1)
    b_target = SlotTarget(parallel=2, ctx_size=N_CTX_PER_SEQ * 2, id_slot=0)
    c_target = SlotTarget(parallel=1, ctx_size=N_CTX_PER_SEQ, id_slot=0)
    ctrl2_target = SlotTarget(parallel=2, ctx_size=N_CTX_NO_SHIFT_PER_SEQ * 2, id_slot=1)
    ctrl1_target = SlotTarget(parallel=1, ctx_size=N_CTX_NO_SHIFT_PER_SEQ, id_slot=0)

    a_out = _run_shift_case(spec, a_log, a_target)
    b_out = _run_shift_case(spec, b_log, b_target)
    c_out = _run_shift_case(spec, c_log, c_target)

    if a_out.kept_tokens != c_out.kept_tokens or b_out.kept_tokens != c_out.kept_tokens:
        raise RuntimeError("pre-shift kept_tokens diverged across cases before K-shift occurred")

    ctrl_prompt = [*c_out.kept_tokens, *spec.suffix_tokens]
    ctrl2_out = _run_no_shift_case(spec, ctrl2_log, ctrl2_target, ctrl_prompt)
    ctrl1_out = _run_no_shift_case(spec, ctrl1_log, ctrl1_target, ctrl_prompt)

    a_vs_c = compare_runs(
        c_out.completion.generated_token_ids,
        _side(c_out.completion),
        a_out.completion.generated_token_ids,
        _side(a_out.completion),
    )
    b_vs_c = compare_runs(
        c_out.completion.generated_token_ids,
        _side(c_out.completion),
        b_out.completion.generated_token_ids,
        _side(b_out.completion),
    )
    ctrl_2_vs_1 = compare_runs(
        ctrl1_out.completion.generated_token_ids,
        _side(ctrl1_out.completion),
        ctrl2_out.completion.generated_token_ids,
        _side(ctrl2_out.completion),
    )
    return {
        "candidate": 6,
        "pr": 14742,
        "engine_commit": spec.provenance.engine_commit,
        "binary_sha256": spec.provenance.binary_sha256,
        "model_sha256": spec.provenance.model_sha256,
        "model": spec.model_path.name,
        "out": out_json.name,
        "logs": {
            "a_stream1": a_log.name,
            "b_stream0": b_log.name,
            "c_single_stream": c_log.name,
            "ctrl_2stream_noshift": ctrl2_log.name,
            "ctrl_1stream_noshift": ctrl1_log.name,
        },
        "tokenization": {
            "prefill_token_count": len(spec.prompt_tokens),
            "suffix_token_count": len(spec.suffix_tokens),
            "n_ctx_per_seq": N_CTX_PER_SEQ,
            "n_ctx_no_shift_per_seq": N_CTX_NO_SHIFT_PER_SEQ,
            "n_predict": N_PREDICT,
        },
        "cases": {
            "a_multistream_slot1": _case_dict(a_out, a_target),
            "b_multistream_slot0": _case_dict(b_out, b_target),
            "c_single_stream": _case_dict(c_out, c_target),
            "control_2stream_no_shift": _case_dict(ctrl2_out, ctrl2_target),
            "control_1stream_no_shift": _case_dict(ctrl1_out, ctrl1_target),
        },
        "comparisons": {
            "a_vs_c": a_vs_c,
            "b_vs_c": b_vs_c,
            "control_no_shift_2stream_vs_1stream": ctrl_2_vs_1,
        },
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server-bin", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--runs", type=int, default=1)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    if args.runs < 1:
        raise ValueError(f"--runs must be >= 1, got {args.runs}")
    provenance = load_provenance(args.server_bin, args.model)
    p_tokens, s_tokens = _tokenize_once(args.server_bin, args.model)
    spec = TrialSpec(
        server_bin=args.server_bin,
        model_path=args.model,
        provenance=provenance,
        prompt_tokens=p_tokens,
        suffix_tokens=s_tokens,
    )
    out_dir = args.out.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.out.stem
    suffix = args.out.suffix or ".json"
    for run_index in range(1, args.runs + 1):
        out_json = args.out if args.runs == 1 else out_dir / f"{stem}-run{run_index}{suffix}"
        record = _execute_one(spec, out_json, out_dir / f"{stem}-run{run_index}")
        write_record(out_json, record)
        summary = {
            "run": run_index,
            "out": out_json.name,
            "engine_commit": provenance.engine_commit,
            "binary_sha256": provenance.binary_sha256,
            "model_sha256": provenance.model_sha256,
            "a_shifts": record["cases"]["a_multistream_slot1"]["ctx_shift_count_in_log"],
            "b_shifts": record["cases"]["b_multistream_slot0"]["ctx_shift_count_in_log"],
            "c_shifts": record["cases"]["c_single_stream"]["ctx_shift_count_in_log"],
            "ctrl2_shifts": record["cases"]["control_2stream_no_shift"]["ctx_shift_count_in_log"],
            "ctrl1_shifts": record["cases"]["control_1stream_no_shift"]["ctx_shift_count_in_log"],
            "a_vs_c": record["comparisons"]["a_vs_c"],
            "b_vs_c": record["comparisons"]["b_vs_c"],
            "control_no_shift_2stream_vs_1stream": record["comparisons"][
                "control_no_shift_2stream_vs_1stream"
            ],
        }
        print(json.dumps(summary), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
