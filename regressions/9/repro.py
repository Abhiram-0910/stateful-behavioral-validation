"""Reproduce Candidate #9 (PR #32434): RAM prompt cache restores mismatched LoRA KV."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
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
    compare_runs,
    completion_to_dict,
    greedy_params,
    load_prompt_dataset,
    load_provenance,
    log_early_eos,
    prompt_metadata,
    resolve_prompt_out_paths,
    settings,
    summarize_eligibility,
    write_prompts_index,
    write_record,
)
from sbv.client import Completion, parse_completion
from sbv.config import ServerSettings, server_argv
from sbv.server import Server

REQUIRED_PROMPT_FIELDS = ("prompt_p", "prompt_q")

PROMPT_P = (
    "In a quiet botanical conservatory overlooking the harbor, "
    "curators cataloged rare fern specimens from coastal valleys, "
    "recording frond symmetry, soil moisture, and winter spore cycles. "
) * 3
PROMPT_Q = (
    "Meanwhile in the astronomical observatory on the northern ridge, "
    "engineers calibrated brass meridian instruments before midnight. "
) * 2
N_PREDICT = 128
LORA_DIM = 2048
LORA_RANK = 4
LORA_ALPHA = 16.0
LORA_TENSOR_BASES = (
    "blk.0.attn_q.weight",
    "blk.4.attn_q.weight",
    "blk.10.attn_q.weight",
    "blk.16.attn_q.weight",
)

_GGUF_MAGIC = b"GGUF"
_GGUF_VERSION = 3
_GGUF_DEFAULT_ALIGNMENT = 32
_GGUF_TYPE_F32 = 6
_GGUF_TYPE_STR = 8
_GGML_TYPE_F32 = 0

_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


@dataclass(frozen=True)
class TrialSpec:
    server_bin: Path
    model_path: Path
    provenance: Provenance
    server_cfg: ServerSettings
    prompt_p_tokens: tuple[int, ...]
    prompt_q_tokens: tuple[int, ...]
    lora_scale: float = 1.0
    ignore_eos: bool = False
    prompt_texts: Mapping[str, str] | None = None
    prompt_meta: Mapping[str, str] | None = None


@dataclass(frozen=True)
class LoraStep:
    label: str
    tokens: Sequence[int]
    scale: float
    cache_prompt: bool
    n_predict: int
    ignore_eos: bool = False


@dataclass(frozen=True)
class CompletionResult:
    completion: Completion
    cache_n: int | None
    early_eos: dict[str, Any] | None = None


@dataclass(frozen=True)
class LoraCaseOutcome:
    prompts: tuple[dict[str, Any], ...]
    final_completion: Completion
    final_cache_n: int | None
    lora_sha256: str
    early_eos: tuple[dict[str, Any], ...] = ()


def _pack_gguf_str(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _pad_to_align(buf: bytearray, align: int = _GGUF_DEFAULT_ALIGNMENT) -> None:
    rem = len(buf) % align
    if rem:
        buf.extend(b"\x00" * (align - rem))


def _lora_weights(seed_offset: int, rows: int, cols: int) -> bytes:
    # Deterministic, well-conditioned non-zero F32 weights that visibly perturb logits at scale=1.
    vals = [0.025 * math.sin(0.37 * (seed_offset + idx) + 0.13) for idx in range(rows * cols)]
    return struct.pack(f"<{rows * cols}f", *vals)


def write_minimal_tinyllama_lora(path: Path) -> str:
    """Write a valid GGUF v3 LoRA adapter matching TinyLlama-1.1B attention projections."""
    kv_entries: list[tuple[str, int, bytes]] = [
        ("general.type", _GGUF_TYPE_STR, _pack_gguf_str("adapter")),
        ("general.architecture", _GGUF_TYPE_STR, _pack_gguf_str("llama")),
        ("adapter.type", _GGUF_TYPE_STR, _pack_gguf_str("lora")),
        ("adapter.lora.alpha", _GGUF_TYPE_F32, struct.pack("<f", LORA_ALPHA)),
    ]
    tensors: list[tuple[str, tuple[int, int], bytes]] = []
    for idx, base in enumerate(LORA_TENSOR_BASES):
        a_bytes = _lora_weights(idx * 1000 + 1, LORA_DIM, LORA_RANK)
        b_bytes = _lora_weights(idx * 1000 + 500, LORA_RANK, LORA_DIM)
        tensors.append((f"{base}.lora_a", (LORA_DIM, LORA_RANK), a_bytes))
        tensors.append((f"{base}.lora_b", (LORA_RANK, LORA_DIM), b_bytes))

    header = bytearray()
    header.extend(_GGUF_MAGIC)
    header.extend(struct.pack("<IQQ", _GGUF_VERSION, len(tensors), len(kv_entries)))
    for key, val_type, val_bytes in kv_entries:
        header.extend(_pack_gguf_str(key))
        header.extend(struct.pack("<I", val_type))
        header.extend(val_bytes)

    data_offset = 0
    for name, dims, raw_bytes in tensors:
        header.extend(_pack_gguf_str(name))
        header.extend(struct.pack("<IQQIQ", 2, dims[0], dims[1], _GGML_TYPE_F32, data_offset))
        step = len(raw_bytes)
        rem = step % _GGUF_DEFAULT_ALIGNMENT
        data_offset += step + (_GGUF_DEFAULT_ALIGNMENT - rem if rem else 0)

    _pad_to_align(header)
    for _, _, raw_bytes in tensors:
        header.extend(raw_bytes)
        _pad_to_align(header)

    payload = bytes(header)
    path.write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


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


def _argv_builder(
    cfg: ServerSettings,
    server_bin: Path,
    model_path: Path,
    slot_dir: Path,
    lora_path: Path,
) -> Any:
    def _build(port: int) -> list[str]:
        return [
            *server_argv(cfg, binary=server_bin, model=model_path, port=port, slot_dir=slot_dir),
            "--lora",
            str(lora_path),
            "--lora-init-without-apply",
        ]

    return _build


def _tokenize_pairs(
    server_bin: Path,
    model_path: Path,
    cfg: ServerSettings,
    pairs: Sequence[tuple[str, str]],
) -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
    results: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    with tempfile.TemporaryDirectory(prefix="sbv-repro9-tok-") as tmp_dir:
        tmp = Path(tmp_dir)

        def argv(port: int) -> list[str]:
            return server_argv(cfg, binary=server_bin, model=model_path, port=port, slot_dir=tmp)

        with Server(argv, tmp / "tokenize.log", startup_timeout_s=120, stop_timeout_s=10) as srv:
            base_url = f"http://127.0.0.1:{srv.port}"
            for p_text, q_text in pairs:
                p_res = _post_json(f"{base_url}/tokenize", {"content": p_text, "add_special": True})
                q_res = _post_json(f"{base_url}/tokenize", {"content": q_text, "add_special": True})
                p_ids = tuple(int(t) for t in p_res["tokens"])
                q_ids = tuple(int(t) for t in q_res["tokens"])
                results.append((p_ids, q_ids))
    return results


def _complete_with_lora(base_url: str, step: LoraStep, *, label_prefix: str) -> CompletionResult:
    payload = greedy_params(
        cache_prompt=step.cache_prompt,
        n_predict=step.n_predict,
        id_slot=0,
        ignore_eos=step.ignore_eos,
    )
    payload["prompt"] = list(step.tokens)
    payload["lora"] = [{"id": 0, "scale": step.scale}]
    reply = _post_json(f"{base_url}/completion", payload, timeout_s=300.0)
    completion = parse_completion(reply)
    early_eos = check_early_eos(completion, step.n_predict, f"{label_prefix}:{step.label}")
    timings = reply.get("timings")
    raw_cache_n = timings.get("cache_n") if isinstance(timings, dict) else None
    cache_n = int(raw_cache_n) if raw_cache_n is not None else None
    return CompletionResult(completion=completion, cache_n=cache_n, early_eos=early_eos)


def _run_sequence(
    spec: TrialSpec,
    log_path: Path,
    steps: Sequence[LoraStep],
    *,
    label_prefix: str,
) -> LoraCaseOutcome:
    log_path.unlink(missing_ok=True)
    with tempfile.TemporaryDirectory(prefix="sbv-repro9-run-") as tmp_dir:
        tmp = Path(tmp_dir)
        lora_path = tmp / "tinyllama-lora.gguf"
        lora_sha = write_minimal_tinyllama_lora(lora_path)
        argv = _argv_builder(spec.server_cfg, spec.server_bin, spec.model_path, tmp, lora_path)
        records: list[dict[str, Any]] = []
        early_items: list[dict[str, Any]] = []
        last_result: CompletionResult | None = None
        with Server(argv, log_path, startup_timeout_s=120, stop_timeout_s=10) as srv:
            base_url = f"http://127.0.0.1:{srv.port}"
            for step in steps:
                res = _complete_with_lora(base_url, step, label_prefix=label_prefix)
                last_result = res
                if res.early_eos is not None:
                    early_items.append(res.early_eos)
                records.append(
                    {
                        "label": step.label,
                        "lora_scale": step.scale,
                        "cache_prompt": step.cache_prompt,
                        "n_predict": step.n_predict,
                        "cache_n": res.cache_n,
                        "completion": completion_to_dict(res.completion),
                    }
                )
        assert last_result is not None
        return LoraCaseOutcome(
            prompts=tuple(records),
            final_completion=last_result.completion,
            final_cache_n=last_result.cache_n,
            lora_sha256=lora_sha,
            early_eos=tuple(early_items),
        )


def _side(
    comp: Completion,
) -> tuple[Sequence[float | None], Sequence[Sequence[Mapping[str, Any]] | None]]:
    return comp.logprobs, comp.top_logprobs


def _execute_one(
    spec: TrialSpec, out_json: Path, prefix_logs: Path, *, context_label: str
) -> dict[str, Any]:
    a_log = prefix_logs.parent / f"{prefix_logs.name}-a-mismatch.log"
    b_log = prefix_logs.parent / f"{prefix_logs.name}-b-control.log"
    c_log = prefix_logs.parent / f"{prefix_logs.name}-c-baseline.log"
    d_log = prefix_logs.parent / f"{prefix_logs.name}-d-scale0.log"
    scale = spec.lora_scale
    eos = spec.ignore_eos

    a_out = _run_sequence(
        spec,
        a_log,
        (
            LoraStep("prime_p_scale0", spec.prompt_p_tokens, 0.0, True, 8, eos),
            LoraStep("evict_q_active", spec.prompt_q_tokens, scale, True, 8, eos),
            LoraStep("target_p_active", spec.prompt_p_tokens, scale, True, N_PREDICT, eos),
        ),
        label_prefix="a_mismatch",
    )
    b_out = _run_sequence(
        spec,
        b_log,
        (
            LoraStep("prime_p_active", spec.prompt_p_tokens, scale, True, 8, eos),
            LoraStep("evict_q_scale0", spec.prompt_q_tokens, 0.0, True, 8, eos),
            LoraStep("target_p_active", spec.prompt_p_tokens, scale, True, N_PREDICT, eos),
        ),
        label_prefix="b_control",
    )
    c_out = _run_sequence(
        spec,
        c_log,
        (LoraStep("state_free_p_active", spec.prompt_p_tokens, scale, False, N_PREDICT, eos),),
        label_prefix="c_state_free",
    )
    # State-free scale=0 reference proves the LoRA adapter actively changes logits vs active scale.
    d_out = _run_sequence(
        spec,
        d_log,
        (LoraStep("state_free_p_scale0", spec.prompt_p_tokens, 0.0, False, N_PREDICT, eos),),
        label_prefix="d_state_free_scale0",
    )

    a_vs_c = compare_runs(
        c_out.final_completion.generated_token_ids,
        _side(c_out.final_completion),
        a_out.final_completion.generated_token_ids,
        _side(a_out.final_completion),
    )
    b_vs_c = compare_runs(
        c_out.final_completion.generated_token_ids,
        _side(c_out.final_completion),
        b_out.final_completion.generated_token_ids,
        _side(b_out.final_completion),
    )
    scale0_vs_active = compare_runs(
        c_out.final_completion.generated_token_ids,
        _side(c_out.final_completion),
        d_out.final_completion.generated_token_ids,
        _side(d_out.final_completion),
    )
    ineligible_sides = [
        item for outcome in (a_out, b_out, c_out, d_out) for item in outcome.early_eos
    ]
    for side in ineligible_sides:
        log_early_eos(context_label, side)
    eligibility = summarize_eligibility(ineligible_sides)
    record: dict[str, Any] = {
        "candidate": 9,
        "pr": 32434,
        "engine_commit": spec.provenance.engine_commit,
        "binary_sha256": spec.provenance.binary_sha256,
        "model_sha256": spec.provenance.model_sha256,
        "lora_scale": scale,
        "ignore_eos": eos,
        "lora_sha256": a_out.lora_sha256,
        "model": spec.model_path.name,
        "out": out_json.name,
        **eligibility,
        "comparison_eligibility": {
            "a_vs_c": not (a_out.early_eos or c_out.early_eos),
            "b_vs_c": not (b_out.early_eos or c_out.early_eos),
            "lora_effect_scale0_vs_active": not (c_out.early_eos or d_out.early_eos),
        },
        "logs": {
            "a_mismatch": a_log.name,
            "b_control": b_log.name,
            "c_baseline": c_log.name,
            "d_scale0": d_log.name,
        },
        "tokenization": {
            "prompt_p_token_count": len(spec.prompt_p_tokens),
            "prompt_q_token_count": len(spec.prompt_q_tokens),
        },
        "cases": {
            "a_mismatch": {"steps": list(a_out.prompts), "final_cache_n": a_out.final_cache_n},
            "b_control": {"steps": list(b_out.prompts), "final_cache_n": b_out.final_cache_n},
            "c_state_free": {"steps": list(c_out.prompts), "final_cache_n": c_out.final_cache_n},
            "d_state_free_scale0": {
                "steps": list(d_out.prompts),
                "final_cache_n": d_out.final_cache_n,
            },
        },
        "comparisons": {
            "a_vs_c": a_vs_c,
            "b_vs_c": b_vs_c,
            "lora_effect_scale0_vs_active": scale0_vs_active,
        },
        "prompts": {
            "prompt_p_tokens": list(spec.prompt_p_tokens),
            "prompt_q_tokens": list(spec.prompt_q_tokens),
        },
        "requests": {
            "target_cached": {
                **greedy_params(cache_prompt=True, n_predict=N_PREDICT, id_slot=0, ignore_eos=eos),
                "lora": [{"id": 0, "scale": scale}],
                "prompt": list(spec.prompt_p_tokens),
            },
            "state_free": {
                **greedy_params(cache_prompt=False, n_predict=N_PREDICT, id_slot=0, ignore_eos=eos),
                "lora": [{"id": 0, "scale": scale}],
                "prompt": list(spec.prompt_p_tokens),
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
    parser.add_argument("--lora-scale", type=float, default=1.0)
    parser.add_argument("--ignore-eos", action="store_true")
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
            "lora_scale": record["lora_scale"],
            "ignore_eos": record["ignore_eos"],
            "lora_sha256": record["lora_sha256"],
            "a_cache_n": record["cases"]["a_mismatch"]["final_cache_n"],
            "b_cache_n": record["cases"]["b_control"]["final_cache_n"],
            "c_cache_n": record["cases"]["c_state_free"]["final_cache_n"],
            "a_vs_c": record["comparisons"]["a_vs_c"],
            "b_vs_c": record["comparisons"]["b_vs_c"],
            "lora_effect_scale0_vs_active": record["comparisons"]["lora_effect_scale0_vs_active"],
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
    cfg = settings(parallel=1, cache_ram=1024, cache_prompt=True)
    pairs: Sequence[tuple[str, str]] = (
        [(c.fields["prompt_p"], c.fields["prompt_q"]) for c in dataset.cases]
        if dataset is not None
        else [(PROMPT_P, PROMPT_Q)]
    )
    tokenized = _tokenize_pairs(args.server_bin, args.model, cfg, pairs)
    if dataset is None:
        p_tokens, q_tokens = tokenized[0]
        _run_spec_trials(
            TrialSpec(
                server_bin=args.server_bin,
                model_path=args.model,
                provenance=provenance,
                server_cfg=cfg,
                prompt_p_tokens=p_tokens,
                prompt_q_tokens=q_tokens,
                lora_scale=args.lora_scale,
                ignore_eos=args.ignore_eos,
            ),
            out_path=args.out,
            runs=args.runs,
        )
        return 0

    index_entries: list[dict[str, Any]] = []
    for case, (p_tokens, q_tokens) in zip(dataset.cases, tokenized, strict=True):
        spec = TrialSpec(
            server_bin=args.server_bin,
            model_path=args.model,
            provenance=provenance,
            server_cfg=cfg,
            prompt_p_tokens=p_tokens,
            prompt_q_tokens=q_tokens,
            lora_scale=args.lora_scale,
            ignore_eos=args.ignore_eos,
            prompt_texts=case.fields,
            prompt_meta=prompt_metadata(dataset, case),
        )
        index_entries.extend(
            _run_spec_trials(spec, out_path=args.out, runs=args.runs, prompt_case=case)
        )
    write_prompts_index(
        args.out,
        candidate=9,
        dataset=dataset,
        runs_per_prompt=args.runs,
        entries=index_entries,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
