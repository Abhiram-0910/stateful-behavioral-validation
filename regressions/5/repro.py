"""Reproduce Candidate #5 (PR #28498): KV cache rotation metadata missing on slot save/restore."""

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

REQUIRED_PROMPT_FIELDS = ("prefix_prompt", "suffix_prompt")

PREFIX_TEXT = (
    "In an archival astronomy ledger from the observatory on Mount Orion, "
    "the chief cartographer documented twelve consecutive evenings of orbital "
    "measurements for three faint outer satellites. Every entry listed the "
    "azimuthal offset, the barometric reading at dusk, the mirror temperature, "
    "and the exact clock drift recorded against the subterranean pendulum. "
) * 3
SUFFIX_TEXT = (
    "Continuing the ledger summary for the thirteenth evening, the chief "
    "cartographer noted the following numbered observations:\n1."
)
N_PREDICT = 128
SLOT_FILENAME = "slot0.bin"
ROTATION_DISABLE_ENV = {"LLAMA_ATTN_ROT_DISABLE": "1"}

_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


@dataclass(frozen=True)
class TrialSpec:
    server_bin: Path
    model_path: Path
    provenance: Provenance
    server_cfg: ServerSettings
    prefix_tokens: tuple[int, ...]
    full_tokens: tuple[int, ...]
    prompt_texts: Mapping[str, str] | None = None
    prompt_meta: Mapping[str, str] | None = None


@dataclass(frozen=True)
class CaseLogs:
    save_log: Path | None
    run_log: Path


@dataclass(frozen=True)
class HttpOutcome:
    status: int
    ok: bool
    body_text: str
    body_json: Any


@dataclass(frozen=True)
class ContinuationOutcome:
    completion: Completion
    cache_n: int | None
    early_eos: dict[str, Any] | None = None


def _post_json(url: str, payload: Mapping[str, Any], timeout_s: float = 120.0) -> HttpOutcome:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with _OPENER.open(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return HttpOutcome(
                status=int(resp.status),
                ok=200 <= int(resp.status) < 300,
                body_text=raw,
                body_json=_try_json(raw),
            )
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        return HttpOutcome(
            status=int(exc.code),
            ok=False,
            body_text=raw,
            body_json=_try_json(raw),
        )


def _try_json(text: str) -> Any:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def _argv_builder(spec: TrialSpec, slot_dir: Path) -> Any:
    def _build(port: int) -> list[str]:
        return server_argv(
            spec.server_cfg,
            binary=spec.server_bin,
            model=spec.model_path,
            port=port,
            slot_dir=slot_dir,
        )

    return _build


def _tokenize_pairs(
    server_bin: Path,
    model_path: Path,
    cfg: ServerSettings,
    pairs: Sequence[tuple[str, str]],
) -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
    results: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    with tempfile.TemporaryDirectory(prefix="sbv-repro5-tok-") as tmp_dir:
        tmp = Path(tmp_dir)

        def argv(port: int) -> list[str]:
            return server_argv(cfg, binary=server_bin, model=model_path, port=port, slot_dir=tmp)

        with Server(argv, tmp / "tokenize.log", startup_timeout_s=120, stop_timeout_s=10) as srv:
            base_url = f"http://127.0.0.1:{srv.port}"
            for prefix_text, suffix_text in pairs:
                p_res = _post_json(
                    f"{base_url}/tokenize", {"content": prefix_text, "add_special": True}
                )
                s_res = _post_json(
                    f"{base_url}/tokenize", {"content": suffix_text, "add_special": False}
                )
                if not p_res.ok or not isinstance(p_res.body_json, dict):
                    raise RuntimeError(f"prefix tokenize failed: {p_res.status} {p_res.body_text}")
                if not s_res.ok or not isinstance(s_res.body_json, dict):
                    raise RuntimeError(f"suffix tokenize failed: {s_res.status} {s_res.body_text}")
                prefix_ids = tuple(int(t) for t in p_res.body_json["tokens"])
                suffix_ids = tuple(int(t) for t in s_res.body_json["tokens"])
                results.append((prefix_ids, prefix_ids + suffix_ids))
    return results


def _run_continuation(
    base_url: str,
    prompt_tokens: Sequence[int],
    *,
    cache_prompt: bool,
    label: str,
) -> ContinuationOutcome:
    payload = greedy_params(cache_prompt=cache_prompt, n_predict=N_PREDICT, id_slot=0)
    payload["prompt"] = list(prompt_tokens)
    outcome = _post_json(f"{base_url}/completion", payload, timeout_s=300.0)
    if not outcome.ok or not isinstance(outcome.body_json, dict):
        raise RuntimeError(f"continuation failed: HTTP {outcome.status}: {outcome.body_text}")
    if "error" in outcome.body_json:
        raise RuntimeError(f"continuation returned error payload: {outcome.body_json['error']}")
    completion = parse_completion(outcome.body_json)
    early_eos = check_early_eos(completion, N_PREDICT, label)
    timings = outcome.body_json.get("timings")
    raw_cache_n = timings.get("cache_n") if isinstance(timings, dict) else None
    cache_n = int(raw_cache_n) if raw_cache_n is not None else None
    return ContinuationOutcome(completion=completion, cache_n=cache_n, early_eos=early_eos)


def _run_save_restore_case(
    spec: TrialSpec,
    logs: CaseLogs,
    *,
    save_env: Mapping[str, str] | None,
    label: str,
) -> tuple[dict[str, Any], Completion, dict[str, Any] | None]:
    assert logs.save_log is not None
    with tempfile.TemporaryDirectory(prefix="sbv-repro5-slot-") as tmp_dir:
        slot_dir = Path(tmp_dir)
        argv = _argv_builder(spec, slot_dir)
        with Server(
            argv, logs.save_log, startup_timeout_s=120, stop_timeout_s=10, extra_env=save_env
        ) as srv:
            base_url = f"http://127.0.0.1:{srv.port}"
            prefill_payload = greedy_params(cache_prompt=True, n_predict=0, id_slot=0)
            prefill_payload["prompt"] = list(spec.prefix_tokens)
            prefill = _post_json(f"{base_url}/completion", prefill_payload, timeout_s=180.0)
            if not prefill.ok:
                raise RuntimeError(f"prefill failed: HTTP {prefill.status}: {prefill.body_text}")
            save_res = _post_json(f"{base_url}/slots/0?action=save", {"filename": SLOT_FILENAME})
            if not save_res.ok:
                raise RuntimeError(
                    f"slot save failed: HTTP {save_res.status}: {save_res.body_text}"
                )

        with Server(
            argv,
            logs.run_log,
            startup_timeout_s=120,
            stop_timeout_s=10,
            extra_env=ROTATION_DISABLE_ENV,
        ) as srv:
            base_url = f"http://127.0.0.1:{srv.port}"
            restore_res = _post_json(
                f"{base_url}/slots/0?action=restore",
                {"filename": SLOT_FILENAME},
            )
            cont = _run_continuation(base_url, spec.full_tokens, cache_prompt=True, label=label)

    case_record = {
        "save_env": dict(save_env) if save_env is not None else {},
        "restore_env": dict(ROTATION_DISABLE_ENV),
        "save_response": {
            "status": save_res.status,
            "ok": save_res.ok,
            "body_text": save_res.body_text,
            "body_json": save_res.body_json,
        },
        "restore_response": {
            "status": restore_res.status,
            "ok": restore_res.ok,
            "body_text": restore_res.body_text,
            "body_json": restore_res.body_json,
        },
        "cache_n": cont.cache_n,
        "completion": completion_to_dict(cont.completion),
    }
    return case_record, cont.completion, cont.early_eos


def _run_state_free_case(
    spec: TrialSpec, run_log: Path
) -> tuple[dict[str, Any], Completion, dict[str, Any] | None]:
    with tempfile.TemporaryDirectory(prefix="sbv-repro5-base-") as tmp_dir:
        argv = _argv_builder(spec, Path(tmp_dir))
        with Server(
            argv,
            run_log,
            startup_timeout_s=120,
            stop_timeout_s=10,
            extra_env=ROTATION_DISABLE_ENV,
        ) as srv:
            cont = _run_continuation(
                f"http://127.0.0.1:{srv.port}",
                spec.full_tokens,
                cache_prompt=False,
                label="c_state_free",
            )
    case_record = {
        "env": dict(ROTATION_DISABLE_ENV),
        "cache_n": cont.cache_n,
        "completion": completion_to_dict(cont.completion),
    }
    return case_record, cont.completion, cont.early_eos


def _side(
    completion: Completion,
) -> tuple[Sequence[float | None], Sequence[Sequence[Mapping[str, Any]] | None]]:
    return completion.logprobs, completion.top_logprobs


def _execute_one(
    spec: TrialSpec,
    out_json: Path,
    logs_by_case: Mapping[str, CaseLogs],
    *,
    context_label: str,
) -> dict[str, Any]:
    a_record, a_comp, a_early = _run_save_restore_case(
        spec, logs_by_case["a"], save_env=None, label="a_mismatch"
    )
    b_record, b_comp, b_early = _run_save_restore_case(
        spec,
        logs_by_case["b"],
        save_env=ROTATION_DISABLE_ENV,
        label="b_control",
    )
    c_record, c_comp, c_early = _run_state_free_case(spec, logs_by_case["c"].run_log)

    a_vs_c = compare_runs(
        c_comp.generated_token_ids,
        _side(c_comp),
        a_comp.generated_token_ids,
        _side(a_comp),
    )
    b_vs_c = compare_runs(
        c_comp.generated_token_ids,
        _side(c_comp),
        b_comp.generated_token_ids,
        _side(b_comp),
    )
    ineligible_sides = [s for s in (a_early, b_early, c_early) if s is not None]
    for side in ineligible_sides:
        log_early_eos(context_label, side)
    eligibility = summarize_eligibility(ineligible_sides)
    record: dict[str, Any] = {
        "candidate": 5,
        "pr": 28498,
        "engine_commit": spec.provenance.engine_commit,
        "binary_sha256": spec.provenance.binary_sha256,
        "model_sha256": spec.provenance.model_sha256,
        "model": spec.model_path.name,
        "out": out_json.name,
        **eligibility,
        "comparison_eligibility": {
            "a_vs_c": a_early is None and c_early is None,
            "b_vs_c": b_early is None and c_early is None,
        },
        "logs": {
            "a_save": logs_by_case["a"].save_log.name if logs_by_case["a"].save_log else None,
            "a_restore": logs_by_case["a"].run_log.name,
            "b_save": logs_by_case["b"].save_log.name if logs_by_case["b"].save_log else None,
            "b_restore": logs_by_case["b"].run_log.name,
            "c_baseline": logs_by_case["c"].run_log.name,
        },
        "tokenization": {
            "prefix_token_count": len(spec.prefix_tokens),
            "continuation_token_count": len(spec.full_tokens) - len(spec.prefix_tokens),
            "full_token_count": len(spec.full_tokens),
        },
        "cases": {
            "a_mismatch": a_record,
            "b_control": b_record,
            "c_state_free": c_record,
        },
        "comparisons": {
            "a_vs_c": a_vs_c,
            "b_vs_c": b_vs_c,
        },
        "prompts": {
            "prefix_tokens": list(spec.prefix_tokens),
            "full_tokens": list(spec.full_tokens),
        },
        "requests": {
            "cached": {
                **greedy_params(cache_prompt=True, n_predict=N_PREDICT, id_slot=0),
                "prompt": list(spec.full_tokens),
            },
            "state_free": {
                **greedy_params(cache_prompt=False, n_predict=N_PREDICT, id_slot=0),
                "prompt": list(spec.full_tokens),
            },
        },
    }
    if spec.prompt_meta is not None:
        record.update(spec.prompt_meta)
        record["prompt_texts"] = dict(spec.prompt_texts or {})
    return record


def _build_logs(
    out_path: Path, run_index: int, total_runs: int, *, prompt_id: str | None = None
) -> tuple[Path, dict[str, CaseLogs]]:
    if prompt_id is not None:
        out_json, prefix_path = resolve_prompt_out_paths(out_path, prompt_id, run_index, total_runs)
        out_dir = out_json.parent
        prefix = prefix_path.name
    else:
        out_dir = out_path.parent
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = out_path.stem
        suffix = out_path.suffix or ".json"
        out_json = out_path if total_runs == 1 else out_dir / f"{stem}-run{run_index}{suffix}"
        prefix = f"{stem}-run{run_index}"
    logs = {
        "a": CaseLogs(
            save_log=out_dir / f"{prefix}-a-save.log",
            run_log=out_dir / f"{prefix}-a-restore.log",
        ),
        "b": CaseLogs(
            save_log=out_dir / f"{prefix}-b-save.log",
            run_log=out_dir / f"{prefix}-b-restore.log",
        ),
        "c": CaseLogs(save_log=None, run_log=out_dir / f"{prefix}-c-baseline.log"),
    }
    return out_json, logs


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
    prompt_id = prompt_case.prompt_id if prompt_case is not None else None
    for run_index in range(1, runs + 1):
        out_json, logs_by_case = _build_logs(out_path, run_index, runs, prompt_id=prompt_id)
        context_label = (
            f"{prompt_case.prompt_id} (run {run_index})"
            if prompt_case is not None
            else f"run {run_index}"
        )
        record = _execute_one(spec, out_json, logs_by_case, context_label=context_label)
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
            "a_restore_status": record["cases"]["a_mismatch"]["restore_response"]["status"],
            "a_cache_n": record["cases"]["a_mismatch"]["cache_n"],
            "b_restore_status": record["cases"]["b_control"]["restore_response"]["status"],
            "b_cache_n": record["cases"]["b_control"]["cache_n"],
            "c_cache_n": record["cases"]["c_state_free"]["cache_n"],
            "a_vs_c": record["comparisons"]["a_vs_c"],
            "b_vs_c": record["comparisons"]["b_vs_c"],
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
    cfg = settings(
        parallel=1,
        cache_ram=0,
        cache_prompt=True,
        flash_attn="on",
        cache_type_k="q8_0",
        cache_type_v="q8_0",
    )
    pairs: Sequence[tuple[str, str]] = (
        [(c.fields["prefix_prompt"], c.fields["suffix_prompt"]) for c in dataset.cases]
        if dataset is not None
        else [(PREFIX_TEXT, SUFFIX_TEXT)]
    )
    tokenized = _tokenize_pairs(args.server_bin, args.model, cfg, pairs)
    if dataset is None:
        prefix_tokens, full_tokens = tokenized[0]
        _run_spec_trials(
            TrialSpec(
                server_bin=args.server_bin,
                model_path=args.model,
                provenance=provenance,
                server_cfg=cfg,
                prefix_tokens=prefix_tokens,
                full_tokens=full_tokens,
            ),
            out_path=args.out,
            runs=args.runs,
        )
        return 0

    index_entries: list[dict[str, Any]] = []
    for case, (prefix_tokens, full_tokens) in zip(dataset.cases, tokenized, strict=True):
        spec = TrialSpec(
            server_bin=args.server_bin,
            model_path=args.model,
            provenance=provenance,
            server_cfg=cfg,
            prefix_tokens=prefix_tokens,
            full_tokens=full_tokens,
            prompt_texts=case.fields,
            prompt_meta=prompt_metadata(dataset, case),
        )
        index_entries.extend(
            _run_spec_trials(spec, out_path=args.out, runs=args.runs, prompt_case=case)
        )
    write_prompts_index(
        args.out,
        candidate=5,
        dataset=dataset,
        runs_per_prompt=args.runs,
        entries=index_entries,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
