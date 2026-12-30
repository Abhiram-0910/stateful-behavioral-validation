"""Reproduce Candidate #10 (PR #30295): pinning a busy id_slot overwrites live KV."""

from __future__ import annotations

import argparse
import json
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from regressions.common import (
    PROMPT_GROUP_CHOICES,
    PromptDataset,
    Provenance,
    RunArtifacts,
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
    run_fresh_trials,
    settings,
    summarize_eligibility,
    write_prompts_index,
    write_record,
)
from sbv.client import Client, Completion, parse_completion
from sbv.config import server_argv
from sbv.server import Server

REQUIRED_PROMPT_FIELDS = ("prime_prompt", "stream_prompt", "followup_prompt")

STORY = "Once upon a time a dragon named Ember guarded a golden key in a deep cave. " * 8
BREAD_PROMPT = "To bake bread, mix flour, water and salt, then"
FOLLOWUP_PROMPT = STORY + "The dragon"
N_PREDICT = 128

_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


@dataclass(frozen=True)
class TrialPrompts:
    bos_prompts: bool
    prime_prompt: str = STORY
    stream_prompt: str = BREAD_PROMPT
    followup_prompt: str = FOLLOWUP_PROMPT
    prompt_meta: Mapping[str, str] | None = None


@dataclass(frozen=True)
class StreamContext:
    base_url: str
    bread_tokens: Sequence[int]
    followup_tokens: Sequence[int]
    client: Client


class _TimingTracker:
    def __init__(self, stream_started_at: float) -> None:
        self._lock = threading.Lock()
        self.stream_started_at = stream_started_at
        self.first_stream_token_at: float | None = None
        self.last_stream_token_at: float | None = None
        self.stream_finished_at: float | None = None
        self.stream_finished = False
        self.stream_token_count = 0
        self.stream_tokens_when_pin_sent = 0
        self.pin_sent_at: float | None = None
        self.pin_reply_at: float | None = None
        self.stream_finished_when_pin_sent = False
        self.stream_total_tokens_at_finish = 0

    def record_tokens(self, count: int, now: float) -> int:
        with self._lock:
            if self.first_stream_token_at is None:
                self.first_stream_token_at = now
            self.last_stream_token_at = now
            self.stream_token_count += count
            return self.stream_token_count

    def record_pin_sent(self) -> None:
        with self._lock:
            self.pin_sent_at = time.monotonic()
            self.stream_tokens_when_pin_sent = self.stream_token_count
            self.stream_finished_when_pin_sent = self.stream_finished

    def record_pin_reply(self) -> None:
        with self._lock:
            self.pin_reply_at = time.monotonic()

    def record_stream_finished(self) -> None:
        with self._lock:
            self.stream_finished_at = time.monotonic()
            self.stream_finished = True
            self.stream_total_tokens_at_finish = self.stream_token_count

    def validate_and_export(self) -> dict[str, Any]:
        with self._lock:
            if self.first_stream_token_at is None or self.last_stream_token_at is None:
                raise RuntimeError("stream closed with empty output")
            if self.stream_finished_at is None:
                raise RuntimeError("stream_finished_at was not recorded")
            if self.pin_sent_at is None or self.pin_reply_at is None:
                raise RuntimeError("pinned request did not complete")
            if self.stream_tokens_when_pin_sent == 0:
                raise RuntimeError("pin request sent before any stream token arrived")
            if self.stream_finished_when_pin_sent:
                raise RuntimeError("stream had already finished when pin request was sent")
            if self.pin_sent_at >= self.last_stream_token_at:
                raise RuntimeError(
                    f"pin arrived too late: pin_sent_at={self.pin_sent_at:.6f} >= "
                    f"last_stream_token_at={self.last_stream_token_at:.6f}"
                )
            t0 = self.stream_started_at
            return {
                "monotonic": {
                    "stream_started_at": self.stream_started_at,
                    "first_stream_token_at": self.first_stream_token_at,
                    "pin_sent_at": self.pin_sent_at,
                    "last_stream_token_at": self.last_stream_token_at,
                    "stream_finished_at": self.stream_finished_at,
                    "pin_reply_at": self.pin_reply_at,
                },
                "relative_s": {
                    "first_stream_token": self.first_stream_token_at - t0,
                    "pin_sent": self.pin_sent_at - t0,
                    "last_stream_token": self.last_stream_token_at - t0,
                    "stream_finished": self.stream_finished_at - t0,
                    "pin_reply": self.pin_reply_at - t0,
                },
                "stream_tokens_when_pin_sent": self.stream_tokens_when_pin_sent,
                "stream_finished_when_pin_sent": self.stream_finished_when_pin_sent,
                "stream_total_tokens_at_finish": self.stream_total_tokens_at_finish,
            }


def _read_sse_chunks(
    response: Any,
    tracker: _TimingTracker,
    on_first_token: threading.Event,
    start_pin: Any,
) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    pin_started = False
    for raw_line in response:
        line = raw_line.decode("utf-8", errors="replace").strip()
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if not payload or payload == "[DONE]":
            continue
        chunk: dict[str, Any] = json.loads(payload)
        if "error" in chunk:
            raise RuntimeError(f"SSE stream returned error chunk: {chunk['error']!r}")
        chunks.append(chunk)
        chunk_tokens = chunk.get("tokens")
        if isinstance(chunk_tokens, list) and chunk_tokens:
            total = tracker.record_tokens(len(chunk_tokens), time.monotonic())
            if not pin_started and total > 0:
                pin_started = True
                start_pin()
                on_first_token.wait(timeout=5.0)
    return chunks


def _stream_with_busy_pin(
    ctx: StreamContext,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    req_body = {
        "prompt": list(ctx.bread_tokens),
        **greedy_params(cache_prompt=True, n_predict=N_PREDICT, stream=True, ignore_eos=True),
    }
    request = urllib.request.Request(
        f"{ctx.base_url}/completion",
        json.dumps(req_body).encode(),
        {"Content-Type": "application/json"},
    )
    pin_result: dict[str, Any] = {}
    pin_error: list[BaseException] = []
    pin_dispatched = threading.Event()
    pin_thread: threading.Thread | None = None
    tracker = _TimingTracker(time.monotonic())

    def send_pin() -> None:
        try:
            tracker.record_pin_sent()
            pin_dispatched.set()
            reply = ctx.client.completion(
                ctx.followup_tokens,
                greedy_params(cache_prompt=True, n_predict=4, stream=False, ignore_eos=True),
            )
            tracker.record_pin_reply()
            pin_result["reply"] = completion_to_dict(reply)
        except BaseException as exc:
            pin_dispatched.set()
            pin_error.append(exc)

    def start_pin() -> None:
        nonlocal pin_thread
        pin_thread = threading.Thread(target=send_pin, daemon=True)
        pin_thread.start()

    try:
        with _OPENER.open(request, timeout=300.0) as response:
            if getattr(response, "status", 200) != 200:
                raise RuntimeError(f"SSE stream HTTP status {response.status}")
            chunks = _read_sse_chunks(response, tracker, pin_dispatched, start_pin)
    except urllib.error.URLError as exc:
        raise RuntimeError(f"SSE stream failed: {exc}") from exc
    finally:
        tracker.record_stream_finished()

    if pin_thread is not None:
        pin_thread.join(timeout=300.0)
        if pin_thread.is_alive():
            raise RuntimeError("pinned request thread did not finish within 300s")
    if pin_error:
        raise RuntimeError(f"pinned request failed: {pin_error[0]}") from pin_error[0]

    timing = tracker.validate_and_export()
    return chunks, pin_result, timing


def _parse_stream_completion(chunks: Sequence[Mapping[str, Any]]) -> Completion:
    """Assemble SSE chunks into a completion dict and parse with sbv.client.parse_completion."""
    if not chunks:
        raise RuntimeError("SSE stream returned no chunks")
    tokens: list[int] = []
    text_parts: list[str] = []
    probs: list[Any] = []
    for chunk in chunks:
        chunk_tokens = chunk.get("tokens")
        if isinstance(chunk_tokens, list):
            tokens.extend(int(t) for t in chunk_tokens)
        content = chunk.get("content")
        if isinstance(content, str):
            text_parts.append(content)
        chunk_probs = chunk.get("completion_probabilities")
        if isinstance(chunk_probs, list):
            probs.extend(chunk_probs)
    last = chunks[-1]
    assembled: dict[str, Any] = {
        "tokens": tokens,
        "content": "".join(text_parts),
        "completion_probabilities": probs,
        "stop_type": last.get("stop_type"),
        "truncated": last.get("truncated"),
        "tokens_evaluated": last.get("tokens_evaluated"),
        "tokens_cached": last.get("tokens_cached"),
        "timings": last.get("timings"),
    }
    parsed = parse_completion(assembled)
    if not parsed.generated_token_ids and parsed.stop_type != "eos":
        raise RuntimeError("SSE stream closed with zero tokens")
    return parsed


def _collect_stream_outputs(
    chunks: Sequence[Mapping[str, Any]],
) -> tuple[Completion, list[int], list[float | None], list[list[dict[str, Any]] | None], str, str]:
    parsed = _parse_stream_completion(chunks)
    tokens = list(parsed.generated_token_ids)
    logprobs = list(parsed.logprobs)
    top_logprobs: list[list[dict[str, Any]] | None] = [
        list(entry) if entry is not None else None for entry in parsed.top_logprobs
    ]
    return parsed, tokens, logprobs, top_logprobs, parsed.generated_text, parsed.stop_type


def _run_one_trial(
    server_bin: Path,
    model_path: Path,
    provenance: Provenance,
    artifacts: RunArtifacts,
    prompts: TrialPrompts,
) -> dict[str, Any]:
    artifacts.baseline_log.unlink(missing_ok=True)
    artifacts.stateful_log.unlink(missing_ok=True)

    with tempfile.TemporaryDirectory(prefix="sbv_repro10_slots_") as tmp:
        tmp_dir = Path(tmp)
        base_cfg = settings(parallel=1, cache_ram=0, cache_prompt=False)
        base_slots = tmp_dir / "base_slots"
        base_slots.mkdir()

        with Server(
            lambda port: server_argv(
                base_cfg, binary=server_bin, model=model_path, port=port, slot_dir=base_slots
            ),
            log_path=artifacts.baseline_log,
            startup_timeout_s=180.0,
            stop_timeout_s=10.0,
        ) as base_srv:
            base_client = Client(base_srv.port, 300.0, base_srv.exit_code)
            story_tokens = base_client.tokenize(
                prompts.prime_prompt, add_special=prompts.bos_prompts, parse_special=False
            )
            bread_tokens = base_client.tokenize(
                prompts.stream_prompt, add_special=True, parse_special=False
            )
            followup_tokens = base_client.tokenize(
                prompts.followup_prompt, add_special=prompts.bos_prompts, parse_special=False
            )
            base_req = greedy_params(cache_prompt=False, n_predict=N_PREDICT, ignore_eos=True)
            base_reply = base_client.completion(bread_tokens, base_req)
            base_argv = list(base_srv.argv)

        base_early = check_early_eos(base_reply, N_PREDICT, "baseline")

        state_cfg = settings(parallel=2, cache_ram=1024, cache_prompt=True)
        state_slots = tmp_dir / "state_slots"
        state_slots.mkdir()

        with Server(
            lambda port: server_argv(
                state_cfg, binary=server_bin, model=model_path, port=port, slot_dir=state_slots
            ),
            log_path=artifacts.stateful_log,
            startup_timeout_s=180.0,
            stop_timeout_s=10.0,
        ) as state_srv:
            state_client = Client(state_srv.port, 300.0, state_srv.exit_code)
            prime_req = greedy_params(cache_prompt=True, n_predict=4, ignore_eos=True)
            prime_reply = state_client.completion(story_tokens, prime_req)
            chunks, pin_result, timing = _stream_with_busy_pin(
                StreamContext(
                    base_url=f"http://127.0.0.1:{state_srv.port}",
                    bread_tokens=bread_tokens,
                    followup_tokens=followup_tokens,
                    client=state_client,
                )
            )
            state_argv = list(state_srv.argv)

    (
        state_parsed,
        state_tokens,
        state_lps,
        state_tops,
        state_text,
        state_stop_type,
    ) = _collect_stream_outputs(chunks)
    state_early = check_short_generation(len(state_tokens), state_stop_type, N_PREDICT, "stateful")

    comparison = compare_runs(
        base_reply.generated_token_ids,
        (base_reply.logprobs, base_reply.top_logprobs),
        state_tokens,
        (state_lps, state_tops),
    )
    ineligible_sides = [s for s in (base_early, state_early) if s is not None]
    context_label = (
        f"{prompts.prompt_meta['prompt_id']} ({artifacts.out_json.stem})"
        if prompts.prompt_meta is not None
        else artifacts.out_json.stem
    )
    for side in ineligible_sides:
        log_early_eos(context_label, side)
    eligibility = summarize_eligibility(ineligible_sides)

    record: dict[str, Any] = {
        "candidate": 10,
        "bos_prompts": prompts.bos_prompts,
        **eligibility,
        "engine_commit": provenance.engine_commit,
        "binary_sha256": provenance.binary_sha256,
        "model_sha256": provenance.model_sha256,
        "server_bin": str(server_bin),
        "model": str(model_path),
        "baseline_log": artifacts.baseline_log.name,
        "stateful_log": artifacts.stateful_log.name,
        "prompts": {
            "story_tokens": list(story_tokens),
            "bread_tokens": list(bread_tokens),
            "followup_tokens": list(followup_tokens),
        },
        "state_free": {
            "argv": base_argv,
            "request": base_req,
            "reply": completion_to_dict(base_reply),
        },
        "stateful": {
            "argv": state_argv,
            "prime_request": prime_req,
            "prime_reply": completion_to_dict(prime_reply),
            "stream_request": greedy_params(
                cache_prompt=True, n_predict=N_PREDICT, stream=True, ignore_eos=True
            ),
            "stream_chunks": chunks,
            "stream_tokens": state_tokens,
            "stream_logprobs": state_lps,
            "stream_top_logprobs": state_tops,
            "stream_text": state_text,
            "stream_alignment": state_parsed.alignment,
            "stream_null_indexes": list(state_parsed.null_indexes),
            "stream_ambiguous_indexes": list(state_parsed.ambiguous_indexes),
            "stream_non_finite_indexes": list(state_parsed.non_finite_indexes),
            "pin_request": greedy_params(cache_prompt=True, n_predict=4, ignore_eos=True),
            "pin_reply": pin_result.get("reply"),
            "timing": timing,
        },
        "comparison": comparison,
    }
    if prompts.prompt_meta is not None:
        record.update(prompts.prompt_meta)
        record["prompt_texts"] = {
            "prime_prompt": prompts.prime_prompt,
            "stream_prompt": prompts.stream_prompt,
            "followup_prompt": prompts.followup_prompt,
        }
    return record


def _run_prompt_dataset(
    args: argparse.Namespace,
    dataset: PromptDataset,
    provenance: Provenance,
) -> None:
    if args.runs < 1:
        raise ValueError(f"--runs must be >= 1, got {args.runs}")
    index_entries: list[dict[str, Any]] = []
    for case in dataset.cases:
        meta = prompt_metadata(dataset, case)
        trial_prompts = TrialPrompts(
            bos_prompts=args.bos_prompts,
            prime_prompt=case.fields["prime_prompt"],
            stream_prompt=case.fields["stream_prompt"],
            followup_prompt=case.fields["followup_prompt"],
            prompt_meta=meta,
        )
        for run_index in range(1, args.runs + 1):
            out_json, log_prefix = resolve_prompt_out_paths(
                args.out, case.prompt_id, run_index, args.runs
            )
            artifacts = RunArtifacts(
                out_json=out_json,
                baseline_log=Path(f"{log_prefix}-baseline.log"),
                stateful_log=Path(f"{log_prefix}-stateful.log"),
            )
            record = _run_one_trial(
                args.server_bin,
                args.model,
                provenance,
                artifacts,
                trial_prompts,
            )
            write_record(artifacts.out_json, record)
            index_entries.append(
                {
                    "prompt_id": case.prompt_id,
                    "prompt_group": case.prompt_group,
                    "run": run_index,
                    "out": artifacts.out_json.name,
                    "eligible": record["eligible"],
                    "ineligible_reason": record["ineligible_reason"],
                    "ineligible_sides": record["ineligible_sides"],
                }
            )
            print(
                json.dumps(
                    {
                        **meta,
                        "run": run_index,
                        "out": artifacts.out_json.name,
                        "eligible": record["eligible"],
                        "ineligible_reason": record["ineligible_reason"],
                        "ineligible_sides": record["ineligible_sides"],
                        "comparison": record["comparison"],
                    }
                ),
                flush=True,
            )
    write_prompts_index(
        args.out,
        candidate=10,
        dataset=dataset,
        runs_per_prompt=args.runs,
        entries=index_entries,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server-bin", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--bos-prompts", action="store_true")
    parser.add_argument("--prompts", type=Path, default=None)
    parser.add_argument(
        "--prompt-group",
        choices=PROMPT_GROUP_CHOICES,
        default="all",
        help="Subset of prompts to run when --prompts is set (default: all).",
    )
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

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
    if dataset is not None:
        _run_prompt_dataset(args, dataset, provenance)
        return
    default_prompts = TrialPrompts(bos_prompts=args.bos_prompts)
    run_fresh_trials(
        out_path=args.out,
        runs=args.runs,
        execute_one=lambda artifacts: _run_one_trial(
            args.server_bin,
            args.model,
            provenance,
            artifacts,
            default_prompts,
        ),
    )


if __name__ == "__main__":
    main()
