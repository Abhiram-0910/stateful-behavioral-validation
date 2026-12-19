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
    PROMPT_GROUP_CHOICES,
    PromptCase,
    PromptDataset,
    Provenance,
    check_early_eos,
    check_short_generation,
    compare_runs,
    completion_to_dict,
    greedy_params,
    load_prompt_dataset,
    load_provenance,
    log_early_eos,
    prompt_metadata,
    resolve_prompt_out_paths,
    summarize_eligibility,
    write_prompts_index,
    write_record,
)
from sbv.client import Completion, parse_completion
from sbv.server import Server

REQUIRED_PROMPT_FIELDS = ("prompt_shift", "prompt_suffix")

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
    prompt_texts: Mapping[str, str] | None = None
    prompt_meta: Mapping[str, str] | None = None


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
    early_eos: tuple[dict[str, Any], ...] = ()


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


def _tokenize_pairs(
    server_bin: Path,
    model_path: Path,
    pairs: Sequence[tuple[str | None, str, str]],
) -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
    target = SlotTarget(parallel=1, ctx_size=N_CTX_PER_SEQ, id_slot=0)
    results: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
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
            for pid, shift_text, suffix_text in pairs:
                p_res = _post_json(
                    f"{base_url}/tokenize", {"content": shift_text, "add_special": True}
                )
                s_res = _post_json(
                    f"{base_url}/tokenize", {"content": suffix_text, "add_special": False}
                )
                raw_p = [int(t) for t in p_res["tokens"]]
                if len(raw_p) < N_PROMPT_PREFILL:
                    label = f" ({pid})" if pid else ""
                    raise RuntimeError(
                        f"prompt{label} has {len(raw_p)} tokens "
                        f"(< {N_PROMPT_PREFILL}); cannot slice"
                    )
                results.append(
                    (tuple(raw_p[:N_PROMPT_PREFILL]), tuple(int(t) for t in s_res["tokens"]))
                )
    return results


def _extract_completion(
    reply: Mapping[str, Any], *, label: str
) -> tuple[Completion, int | None, dict[str, Any] | None]:
    timings = reply.get("timings")
    raw_cache_n = timings.get("cache_n") if isinstance(timings, dict) else None
    cache_n = int(raw_cache_n) if raw_cache_n is not None else None
    # Historical 2025 llama-server builds omit timings.cache_n; supply a dummy 0 only for
    # sbv.client.parse_completion while keeping the recorded cache_n as None.
    normalized: Mapping[str, Any] = reply
    if isinstance(timings, dict) and "cache_n" not in timings:
        normalized = {**reply, "timings": {**timings, "cache_n": 0}}
    completion = parse_completion(normalized)
    early_eos = check_early_eos(completion, N_PREDICT, label)
    return completion, cache_n, early_eos


def _inspect_log(log_path: Path) -> tuple[str | None, int]:
    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    kv_line = next((line.strip() for line in log_text.splitlines() if "kv_unified" in line), None)
    shift_hits = sum(1 for line in log_text.splitlines() if "slot context shift" in line.lower())
    return kv_line, shift_hits


def _run_shift_case(
    spec: TrialSpec, log_path: Path, target: SlotTarget, *, label: str
) -> ShiftOutcome:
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
            t1_early = check_short_generation(
                len(t1_tokens),
                str(t1_reply.get("stop_type", "none")),
                N_TURN1_PREDICT,
                f"{label}:turn1",
            )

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
            completion, cache_n, t2_early = _extract_completion(t2_reply, label=label)
            used_argv = list(srv.argv)

    kv_line, shift_hits = _inspect_log(log_path)
    if t1_early is None and t2_early is None and shift_hits < 1:
        raise RuntimeError(f"expected >= 1 context shift in {log_path}, found {shift_hits}")
    early_items = tuple(item for item in (t1_early, t2_early) if item is not None)
    return ShiftOutcome(
        turn1_tokens=t1_tokens,
        kept_tokens=kept_tokens,
        completion=completion,
        cache_n=cache_n,
        argv=used_argv,
        kv_unified_logged=kv_line,
        ctx_shift_count_in_log=shift_hits,
        early_eos=early_items,
    )


def _run_no_shift_case(
    spec: TrialSpec,
    log_path: Path,
    target: SlotTarget,
    prompt_tokens: Sequence[int],
    *,
    label: str,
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
            completion, cache_n, early = _extract_completion(reply, label=label)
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
        early_eos=(early,) if early is not None else (),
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


def _execute_one(
    spec: TrialSpec, out_json: Path, prefix: Path, *, context_label: str
) -> dict[str, Any]:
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

    a_out = _run_shift_case(spec, a_log, a_target, label="a_multistream_slot1")
    b_out = _run_shift_case(spec, b_log, b_target, label="b_multistream_slot0")
    c_out = _run_shift_case(spec, c_log, c_target, label="c_single_stream")

    if a_out.kept_tokens != c_out.kept_tokens or b_out.kept_tokens != c_out.kept_tokens:
        raise RuntimeError("pre-shift kept_tokens diverged across cases before K-shift occurred")

    ctrl_prompt = [*c_out.kept_tokens, *spec.suffix_tokens]
    ctrl2_out = _run_no_shift_case(
        spec, ctrl2_log, ctrl2_target, ctrl_prompt, label="control_2stream_no_shift"
    )
    ctrl1_out = _run_no_shift_case(
        spec, ctrl1_log, ctrl1_target, ctrl_prompt, label="control_1stream_no_shift"
    )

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
    ineligible_sides = [
        item
        for outcome in (a_out, b_out, c_out, ctrl2_out, ctrl1_out)
        for item in outcome.early_eos
    ]
    for side in ineligible_sides:
        log_early_eos(context_label, side)
    eligibility = summarize_eligibility(ineligible_sides)
    record: dict[str, Any] = {
        "candidate": 6,
        "pr": 14742,
        "engine_commit": spec.provenance.engine_commit,
        "binary_sha256": spec.provenance.binary_sha256,
        "model_sha256": spec.provenance.model_sha256,
        "model": spec.model_path.name,
        "out": out_json.name,
        **eligibility,
        "comparison_eligibility": {
            "a_vs_c": not (a_out.early_eos or c_out.early_eos),
            "b_vs_c": not (b_out.early_eos or c_out.early_eos),
            "control_no_shift_2stream_vs_1stream": not (ctrl2_out.early_eos or ctrl1_out.early_eos),
        },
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
        "prompts": {
            "prefill_tokens": list(spec.prompt_tokens),
            "suffix_tokens": list(spec.suffix_tokens),
            "ctrl_tokens": list(ctrl_prompt),
        },
        "requests": {
            "turn2_slot1": {
                **greedy_params(cache_prompt=True, n_predict=N_PREDICT, id_slot=1, ignore_eos=True),
                "prompt": [*c_out.kept_tokens, *spec.suffix_tokens],
            },
            "turn2_slot0": {
                **greedy_params(cache_prompt=True, n_predict=N_PREDICT, id_slot=0, ignore_eos=True),
                "prompt": [*c_out.kept_tokens, *spec.suffix_tokens],
            },
            "ctrl_state_free": {
                **greedy_params(
                    cache_prompt=False, n_predict=N_PREDICT, id_slot=0, ignore_eos=True
                ),
                "prompt": list(ctrl_prompt),
            },
        },
    }
    if spec.prompt_meta is not None:
        record.update(spec.prompt_meta)
        record["prompt_texts"] = dict(spec.prompt_texts or {})
    return record


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server-bin", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--prompts", type=Path, default=None)
    parser.add_argument(
        "--prompt-group",
        choices=PROMPT_GROUP_CHOICES,
        default="all",
        help="Subset of prompts to run when --prompts is set (default: all).",
    )
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def _run_spec_trials(
    spec: TrialSpec,
    *,
    out_path: Path,
    runs: int,
    prompt_case: PromptCase | None = None,
) -> list[dict[str, Any]]:
    index_entries: list[dict[str, Any]] = []
    out_dir = out_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_path.stem
    suffix = out_path.suffix or ".json"
    for run_index in range(1, runs + 1):
        if prompt_case is not None:
            out_json, log_prefix = resolve_prompt_out_paths(
                out_path, prompt_case.prompt_id, run_index, runs
            )
            context_label = f"{prompt_case.prompt_id} (run {run_index})"
        else:
            out_json = out_path if runs == 1 else out_dir / f"{stem}-run{run_index}{suffix}"
            log_prefix = out_dir / f"{stem}-run{run_index}"
            context_label = f"run {run_index}"
        record = _execute_one(spec, out_json, log_prefix, context_label=context_label)
        write_record(out_json, record)
        summary: dict[str, Any] = {
            "run": run_index,
            "out": out_json.name,
            "engine_commit": spec.provenance.engine_commit,
            "binary_sha256": spec.provenance.binary_sha256,
            "model_sha256": spec.provenance.model_sha256,
            "eligible": record["eligible"],
            "ineligible_reason": record["ineligible_reason"],
            "ineligible_sides": record["ineligible_sides"],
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
        if spec.prompt_meta is not None:
            summary.update(spec.prompt_meta)
        print(json.dumps(summary), flush=True)
        if prompt_case is not None:
            index_entries.append(
                {
                    "prompt_id": prompt_case.prompt_id,
                    "prompt_group": prompt_case.prompt_group,
                    "run": run_index,
                    "out": out_json.name,
                    "eligible": record["eligible"],
                    "ineligible_reason": record["ineligible_reason"],
                    "ineligible_sides": record["ineligible_sides"],
                }
            )
    return index_entries


def main() -> int:
    args = _parse_args()
    if args.runs < 1:
        raise ValueError(f"--runs must be >= 1, got {args.runs}")
    if args.limit is not None and args.prompts is None:
        raise ValueError("--limit requires --prompts")
    if args.prompt_group != "all" and args.prompts is None:
        raise ValueError("--prompt-group requires --prompts")
    dataset: PromptDataset | None = (
        load_prompt_dataset(
            args.prompts,
            required_fields=REQUIRED_PROMPT_FIELDS,
            group=args.prompt_group,
            limit=args.limit,
        )
        if args.prompts is not None
        else None
    )
    provenance = load_provenance(args.server_bin, args.model)
    pairs: Sequence[tuple[str | None, str, str]] = (
        [(c.prompt_id, c.fields["prompt_shift"], c.fields["prompt_suffix"]) for c in dataset.cases]
        if dataset is not None
        else [(None, PROMPT_SHIFT, PROMPT_SUFFIX)]
    )
    tokenized = _tokenize_pairs(args.server_bin, args.model, pairs)
    if dataset is None:
        p_tokens, s_tokens = tokenized[0]
        _run_spec_trials(
            TrialSpec(
                server_bin=args.server_bin,
                model_path=args.model,
                provenance=provenance,
                prompt_tokens=p_tokens,
                suffix_tokens=s_tokens,
            ),
            out_path=args.out,
            runs=args.runs,
        )
        return 0

    index_entries: list[dict[str, Any]] = []
    for case, (p_tokens, s_tokens) in zip(dataset.cases, tokenized, strict=True):
        spec = TrialSpec(
            server_bin=args.server_bin,
            model_path=args.model,
            provenance=provenance,
            prompt_tokens=p_tokens,
            suffix_tokens=s_tokens,
            prompt_texts=case.fields,
            prompt_meta=prompt_metadata(dataset, case),
        )
        index_entries.extend(
            _run_spec_trials(spec, out_path=args.out, runs=args.runs, prompt_case=case)
        )
    write_prompts_index(
        args.out,
        candidate=6,
        dataset=dataset,
        runs_per_prompt=args.runs,
        entries=index_entries,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
