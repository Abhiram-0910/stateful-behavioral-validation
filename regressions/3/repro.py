"""Reproduce Candidate #3 (PR #27530): failed slot restore leaves corrupted K/V data."""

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

REQUIRED_PROMPT_FIELDS = ("save_prompt", "verify_prompt")

PROMPT_SAVE = (
    "During the autumn survey of the northern archipelago, "
    "cartographers charted every tidal channel, measured harbor depths, "
    "and cataloged the granite lighthouses along the outer reef. "
)
PROMPT_VERIFY = "To prepare a simple vegetable soup, chop carrots, onions, and celery, then"
N_PREDICT = 128
SLOT_FILENAME = "slot0.bin"
CORRUPT_HEADER_KEEP = 4096

_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


@dataclass(frozen=True)
class TrialSpec:
    server_bin: Path
    model_path: Path
    provenance: Provenance
    server_cfg: ServerSettings
    save_tokens: tuple[int, ...]
    verify_tokens: tuple[int, ...]
    prompt_texts: Mapping[str, str] | None = None
    prompt_meta: Mapping[str, str] | None = None


@dataclass(frozen=True)
class HttpOutcome:
    status: int
    ok: bool
    body_text: str
    body_json: Any


@dataclass(frozen=True)
class CompletionOutcome:
    completion: Completion
    cache_n: int | None
    early_eos: dict[str, Any] | None = None


def _try_json(text: str) -> Any:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def _post_json(url: str, payload: Mapping[str, Any], timeout_s: float = 180.0) -> HttpOutcome:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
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
    with tempfile.TemporaryDirectory(prefix="sbv-repro3-tok-") as tmp_dir:
        tmp = Path(tmp_dir)

        def argv(port: int) -> list[str]:
            return server_argv(cfg, binary=server_bin, model=model_path, port=port, slot_dir=tmp)

        with Server(argv, tmp / "tokenize.log", startup_timeout_s=120, stop_timeout_s=10) as srv:
            base_url = f"http://127.0.0.1:{srv.port}"
            for save_text, verify_text in pairs:
                s_res = _post_json(
                    f"{base_url}/tokenize", {"content": save_text, "add_special": True}
                )
                v_res = _post_json(
                    f"{base_url}/tokenize", {"content": verify_text, "add_special": True}
                )
                if not s_res.ok or not isinstance(s_res.body_json, dict):
                    raise RuntimeError(f"save tokenize failed: {s_res.status} {s_res.body_text}")
                if not v_res.ok or not isinstance(v_res.body_json, dict):
                    raise RuntimeError(f"verify tokenize failed: {v_res.status} {v_res.body_text}")
                results.append(
                    (
                        tuple(int(t) for t in s_res.body_json["tokens"]),
                        tuple(int(t) for t in v_res.body_json["tokens"]),
                    )
                )
    return results


def _corrupt_slot_file(path: Path) -> dict[str, int]:
    data = bytearray(path.read_bytes())
    total = len(data)
    end = total - (total // 4)
    if total < 3 * CORRUPT_HEADER_KEEP or end <= CORRUPT_HEADER_KEEP:
        raise RuntimeError(f"slot file {path} too small to corrupt cleanly: {total} bytes")
    data[CORRUPT_HEADER_KEEP:end] = b"\xff" * (end - CORRUPT_HEADER_KEEP)
    path.write_bytes(bytes(data))
    return {"total_bytes": total, "corrupt_start": CORRUPT_HEADER_KEEP, "corrupt_end": end}


def _run_verify(base_url: str, tokens: Sequence[int], *, label: str) -> CompletionOutcome:
    payload = greedy_params(cache_prompt=False, n_predict=N_PREDICT, id_slot=1)
    payload["prompt"] = list(tokens)
    outcome = _post_json(f"{base_url}/completion", payload, timeout_s=300.0)
    if not outcome.ok or not isinstance(outcome.body_json, dict):
        raise RuntimeError(f"verify completion failed: HTTP {outcome.status}: {outcome.body_text}")
    if "error" in outcome.body_json:
        raise RuntimeError(f"verify returned error payload: {outcome.body_json['error']}")
    completion = parse_completion(outcome.body_json)
    early_eos = check_early_eos(completion, N_PREDICT, label)
    timings = outcome.body_json.get("timings")
    raw_cache_n = timings.get("cache_n") if isinstance(timings, dict) else None
    cache_n = int(raw_cache_n) if raw_cache_n is not None else None
    return CompletionOutcome(completion=completion, cache_n=cache_n, early_eos=early_eos)


def _run_save_then_restore(
    spec: TrialSpec,
    save_log: Path,
    restore_log: Path,
    *,
    corrupt_snapshot: bool,
    label: str,
) -> tuple[dict[str, Any], Completion, dict[str, Any] | None]:
    with tempfile.TemporaryDirectory(prefix="sbv-repro3-slot-") as tmp_dir:
        slot_dir = Path(tmp_dir)
        argv = _argv_builder(spec, slot_dir)
        with Server(argv, save_log, startup_timeout_s=120, stop_timeout_s=10) as srv:
            base_url = f"http://127.0.0.1:{srv.port}"
            prefill = greedy_params(cache_prompt=True, n_predict=0, id_slot=0)
            prefill["prompt"] = list(spec.save_tokens)
            pre_res = _post_json(f"{base_url}/completion", prefill)
            if not pre_res.ok:
                raise RuntimeError(f"prefill failed: {pre_res.status} {pre_res.body_text}")
            save_res = _post_json(f"{base_url}/slots/0?action=save", {"filename": SLOT_FILENAME})
            if not save_res.ok:
                raise RuntimeError(f"slot save failed: {save_res.status} {save_res.body_text}")

        corruption_meta = _corrupt_slot_file(slot_dir / SLOT_FILENAME) if corrupt_snapshot else None

        with Server(argv, restore_log, startup_timeout_s=120, stop_timeout_s=10) as srv:
            base_url = f"http://127.0.0.1:{srv.port}"
            restore_res = _post_json(
                f"{base_url}/slots/0?action=restore",
                {"filename": SLOT_FILENAME},
            )
            verify = _run_verify(base_url, spec.verify_tokens, label=label)

    record = {
        "corrupt_snapshot": corruption_meta,
        "save_response": {
            "status": save_res.status,
            "ok": save_res.ok,
            "body_json": save_res.body_json,
        },
        "restore_response": {
            "status": restore_res.status,
            "ok": restore_res.ok,
            "body_text": restore_res.body_text,
            "body_json": restore_res.body_json,
        },
        "verify_cache_n": verify.cache_n,
        "completion": completion_to_dict(verify.completion),
    }
    return record, verify.completion, verify.early_eos


def _run_state_free(
    spec: TrialSpec, log_path: Path, *, label: str
) -> tuple[dict[str, Any], Completion, dict[str, Any] | None]:
    with tempfile.TemporaryDirectory(prefix="sbv-repro3-base-") as tmp_dir:
        argv = _argv_builder(spec, Path(tmp_dir))
        with Server(argv, log_path, startup_timeout_s=120, stop_timeout_s=10) as srv:
            verify = _run_verify(f"http://127.0.0.1:{srv.port}", spec.verify_tokens, label=label)
    return (
        {
            "verify_cache_n": verify.cache_n,
            "completion": completion_to_dict(verify.completion),
        },
        verify.completion,
        verify.early_eos,
    )


def _side(
    comp: Completion,
) -> tuple[Sequence[float | None], Sequence[Sequence[Mapping[str, Any]] | None]]:
    return comp.logprobs, comp.top_logprobs


def _execute_one(
    spec: TrialSpec, out_json: Path, prefix: Path, *, context_label: str
) -> dict[str, Any]:
    a_save_log = prefix.parent / f"{prefix.name}-a-save.log"
    a_rest_log = prefix.parent / f"{prefix.name}-a-restore.log"
    b_save_log = prefix.parent / f"{prefix.name}-b-save.log"
    b_rest_log = prefix.parent / f"{prefix.name}-b-restore.log"
    c_log = prefix.parent / f"{prefix.name}-c-baseline.log"

    a_rec, a_comp, a_early = _run_save_then_restore(
        spec,
        a_save_log,
        a_rest_log,
        corrupt_snapshot=True,
        label="a_corrupted_restore",
    )
    b_rec, b_comp, b_early = _run_save_then_restore(
        spec,
        b_save_log,
        b_rest_log,
        corrupt_snapshot=False,
        label="b_control_clean_restore",
    )
    c_rec, c_comp, c_early = _run_state_free(spec, c_log, label="c_state_free")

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
        "candidate": 3,
        "pr": 27530,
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
            "a_save": a_save_log.name,
            "a_restore": a_rest_log.name,
            "b_save": b_save_log.name,
            "b_restore": b_rest_log.name,
            "c_baseline": c_log.name,
        },
        "tokenization": {
            "save_token_count": len(spec.save_tokens),
            "verify_token_count": len(spec.verify_tokens),
        },
        "cases": {
            "a_corrupted_restore": a_rec,
            "b_control_clean_restore": b_rec,
            "c_state_free": c_rec,
        },
        "comparisons": {
            "a_vs_c": a_vs_c,
            "b_vs_c": b_vs_c,
        },
        "prompts": {
            "save_tokens": list(spec.save_tokens),
            "verify_tokens": list(spec.verify_tokens),
        },
        "requests": {
            "verify": {
                **greedy_params(cache_prompt=False, n_predict=N_PREDICT, id_slot=1),
                "prompt": list(spec.verify_tokens),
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
            "a_restore_status": record["cases"]["a_corrupted_restore"]["restore_response"][
                "status"
            ],
            "b_restore_status": record["cases"]["b_control_clean_restore"]["restore_response"][
                "status"
            ],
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
        parallel=2,
        cache_ram=0,
        cache_prompt=True,
        kv_unified=True,
        flash_attn="off",
        ctx_size=1024,
    )
    pairs: Sequence[tuple[str, str]] = (
        [(c.fields["save_prompt"], c.fields["verify_prompt"]) for c in dataset.cases]
        if dataset is not None
        else [(PROMPT_SAVE, PROMPT_VERIFY)]
    )
    tokenized = _tokenize_pairs(args.server_bin, args.model, cfg, pairs)
    if dataset is None:
        save_tokens, verify_tokens = tokenized[0]
        _run_spec_trials(
            TrialSpec(
                server_bin=args.server_bin,
                model_path=args.model,
                provenance=provenance,
                server_cfg=cfg,
                save_tokens=save_tokens,
                verify_tokens=verify_tokens,
            ),
            out_path=args.out,
            runs=args.runs,
        )
        return 0

    index_entries: list[dict[str, Any]] = []
    for case, (save_tokens, verify_tokens) in zip(dataset.cases, tokenized, strict=True):
        spec = TrialSpec(
            server_bin=args.server_bin,
            model_path=args.model,
            provenance=provenance,
            server_cfg=cfg,
            save_tokens=save_tokens,
            verify_tokens=verify_tokens,
            prompt_texts=case.fields,
            prompt_meta=prompt_metadata(dataset, case),
        )
        index_entries.extend(
            _run_spec_trials(spec, out_path=args.out, runs=args.runs, prompt_case=case)
        )
    write_prompts_index(
        args.out,
        candidate=3,
        dataset=dataset,
        runs_per_prompt=args.runs,
        entries=index_entries,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
