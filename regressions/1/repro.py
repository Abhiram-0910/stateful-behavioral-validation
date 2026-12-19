"""Reproduce Candidate #1 (PR #30666): SWA checkpoint restored from unrelated prompt."""

from __future__ import annotations

import argparse
import json
import re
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

REQUIRED_PROMPT_FIELDS = ("prompt_p", "prompt_u")

PROMPT_P = "Purple elephants quietly compose sonnets about tax law while baking bread. " * 2
PROMPT_U = "The quick brown fox jumps over the lazy dog before midnight. "
N_PREDICT = 128

_N_SWA_RE = re.compile(r"n_swa\s*=\s*(\d+)")
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


@dataclass(frozen=True)
class TrialSpec:
    server_bin: Path
    model_path: Path
    provenance: Provenance
    server_cfg: ServerSettings
    p_tokens: tuple[int, ...]
    u_tokens: tuple[int, ...]
    add_special: bool
    prompt_texts: Mapping[str, str] | None = None
    prompt_meta: Mapping[str, str] | None = None


@dataclass(frozen=True)
class StepOutcome:
    completion: Completion
    cache_n: int | None
    early_eos: dict[str, Any] | None = None


@dataclass(frozen=True)
class LogSummary:
    n_swa: int | None
    checkpoints_created: int
    checkpoints_restored: int
    checkpoints_erased: int


@dataclass(frozen=True)
class ServerStep:
    label: str
    tokens: Sequence[int]
    cache_prompt: bool
    n_predict: int
    ignore_eos: bool = True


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
    cfg: ServerSettings,
    pairs: Sequence[tuple[str | None, str, str]],
    *,
    add_special: bool,
) -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
    results: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    with tempfile.TemporaryDirectory(prefix="sbv-repro1-tok-") as tmp_dir:
        tmp = Path(tmp_dir)

        def argv(port: int) -> list[str]:
            return server_argv(cfg, binary=server_bin, model=model_path, port=port, slot_dir=tmp)

        with Server(argv, tmp / "tokenize.log", startup_timeout_s=120, stop_timeout_s=10) as srv:
            base_url = f"http://127.0.0.1:{srv.port}"
            for pid, p_text, u_text in pairs:
                p_res = _post_json(
                    f"{base_url}/tokenize", {"content": p_text, "add_special": add_special}
                )
                u_res = _post_json(
                    f"{base_url}/tokenize", {"content": u_text, "add_special": add_special}
                )
                p_ids = tuple(int(t) for t in p_res["tokens"])
                u_ids = tuple(int(t) for t in u_res["tokens"])
                if len(p_ids) < 5 or len(u_ids) < 5:
                    label = f" ({pid})" if pid else ""
                    raise RuntimeError(
                        f"prompt{label} must tokenize to >= 5 tokens "
                        f"(got P={len(p_ids)}, U={len(u_ids)})"
                    )
                results.append((p_ids, u_ids))
    return results


def _complete(base_url: str, step: ServerStep) -> StepOutcome:
    payload = greedy_params(
        cache_prompt=step.cache_prompt,
        n_predict=step.n_predict,
        id_slot=0,
        ignore_eos=step.ignore_eos,
    )
    payload["prompt"] = list(step.tokens)
    reply = _post_json(f"{base_url}/completion", payload, timeout_s=300.0)
    completion = parse_completion(reply)
    early_eos = check_early_eos(completion, step.n_predict, step.label)
    timings = reply.get("timings")
    raw_cache_n = timings.get("cache_n") if isinstance(timings, dict) else None
    cache_n = int(raw_cache_n) if raw_cache_n is not None else None
    return StepOutcome(completion=completion, cache_n=cache_n, early_eos=early_eos)


def _summarize_log(log_path: Path) -> LogSummary:
    text = log_path.read_text(encoding="utf-8", errors="replace")
    match = _N_SWA_RE.search(text)
    n_swa = int(match.group(1)) if match else None
    return LogSummary(
        n_swa=n_swa,
        checkpoints_created=text.count("created context checkpoint"),
        checkpoints_restored=text.count("restored context checkpoint"),
        checkpoints_erased=text.count("erased invalidated context checkpoint"),
    )


def _side(
    comp: Completion,
) -> tuple[Sequence[float | None], Sequence[Sequence[Mapping[str, Any]] | None]]:
    return comp.logprobs, comp.top_logprobs


def _run_server_steps(
    spec: TrialSpec,
    log_path: Path,
    steps: Sequence[ServerStep],
) -> tuple[tuple[StepOutcome, ...], LogSummary]:
    log_path.unlink(missing_ok=True)
    outcomes: list[StepOutcome] = []
    with tempfile.TemporaryDirectory(prefix="sbv-repro1-run-") as tmp_dir:
        tmp = Path(tmp_dir)

        def argv(port: int) -> list[str]:
            return server_argv(
                spec.server_cfg,
                binary=spec.server_bin,
                model=spec.model_path,
                port=port,
                slot_dir=tmp,
            )

        with Server(argv, log_path, startup_timeout_s=120, stop_timeout_s=10) as srv:
            base_url = f"http://127.0.0.1:{srv.port}"
            for step in steps:
                outcomes.append(_complete(base_url, step))
    return tuple(outcomes), _summarize_log(log_path)


def _execute_one(
    spec: TrialSpec, out_json: Path, prefix: Path, *, context_label: str
) -> dict[str, Any]:
    p2 = spec.p_tokens[:2]
    p1 = spec.p_tokens[:1]
    p5 = spec.p_tokens[:5]
    u5 = spec.u_tokens[:5]

    a_log = prefix.parent / f"{prefix.name}-a-mismatch.log"
    b_log = prefix.parent / f"{prefix.name}-b-control.log"
    c_log = prefix.parent / f"{prefix.name}-c-baseline.log"

    # (a) Unrelated prompt U[:5] creates checkpoint at n_tokens=1, P[:1] shares pos=0, then P[:2].
    a_steps, a_summary = _run_server_steps(
        spec,
        a_log,
        (
            ServerStep("a_mismatch:u_prefix5", u5, True, 1),
            ServerStep("a_mismatch:p_prefix1", p1, True, 1),
            ServerStep("a_mismatch", p2, True, N_PREDICT),
        ),
    )
    # (b) Healthy control: valid same-prefix P[:5] creates checkpoint at n_tokens=1, then P[:2].
    b_steps, b_summary = _run_server_steps(
        spec,
        b_log,
        (
            ServerStep("b_control:p_prefix5", p5, True, 1),
            ServerStep("b_control", p2, True, N_PREDICT),
        ),
    )
    # (c) State-free baseline: fresh server evaluates P[:2] with cache_prompt=False.
    c_steps, c_summary = _run_server_steps(
        spec, c_log, (ServerStep("c_state_free", p2, False, N_PREDICT),)
    )

    a_final = a_steps[-1]
    b_final = b_steps[-1]
    c_final = c_steps[-1]

    a_vs_c = compare_runs(
        c_final.completion.generated_token_ids,
        _side(c_final.completion),
        a_final.completion.generated_token_ids,
        _side(a_final.completion),
    )
    b_vs_c = compare_runs(
        c_final.completion.generated_token_ids,
        _side(c_final.completion),
        b_final.completion.generated_token_ids,
        _side(b_final.completion),
    )
    ineligible_sides = [
        step.early_eos for step in (*a_steps, *b_steps, *c_steps) if step.early_eos is not None
    ]
    for side in ineligible_sides:
        log_early_eos(context_label, side)
    eligibility = summarize_eligibility(ineligible_sides)
    a_has_eos = any(step.early_eos is not None for step in a_steps)
    b_has_eos = any(step.early_eos is not None for step in b_steps)
    c_has_eos = any(step.early_eos is not None for step in c_steps)
    reproduced = (not a_vs_c["tokens_match"]) and a_summary.checkpoints_created > 0
    record: dict[str, Any] = {
        "candidate": 1,
        "pr": 30666,
        "reproduced": reproduced,
        "add_special": spec.add_special,
        **eligibility,
        "comparison_eligibility": {
            "a_vs_c": not (a_has_eos or c_has_eos),
            "b_vs_c": not (b_has_eos or c_has_eos),
        },
        "n_swa": a_summary.n_swa,
        "checkpoints_created_in_log": a_summary.checkpoints_created,
        "checkpoints_restored_in_log": a_summary.checkpoints_restored,
        "checkpoints_erased_in_log": a_summary.checkpoints_erased,
        "engine_commit": spec.provenance.engine_commit,
        "binary_sha256": spec.provenance.binary_sha256,
        "model_sha256": spec.provenance.model_sha256,
        "model": spec.model_path.name,
        "out": out_json.name,
        "logs": {
            "a_mismatch": a_log.name,
            "b_control": b_log.name,
            "c_baseline": c_log.name,
        },
        "cases": {
            "a_mismatch": {
                "u_prefix5_cache_n": a_steps[0].cache_n,
                "p_prefix1_cache_n": a_steps[1].cache_n,
                "final_cache_n": a_final.cache_n,
                "log_summary": a_summary.__dict__,
                "reply": completion_to_dict(a_final.completion),
            },
            "b_control": {
                "p_prefix5_cache_n": b_steps[0].cache_n,
                "final_cache_n": b_final.cache_n,
                "log_summary": b_summary.__dict__,
                "reply": completion_to_dict(b_final.completion),
            },
            "c_state_free": {
                "cache_n": c_final.cache_n,
                "log_summary": c_summary.__dict__,
                "reply": completion_to_dict(c_final.completion),
            },
        },
        "comparisons": {
            "a_vs_c": a_vs_c,
            "b_vs_c": b_vs_c,
        },
        "prompts": {
            "p_tokens": list(spec.p_tokens),
            "u_tokens": list(spec.u_tokens),
            "p2_tokens": list(p2),
            "p1_tokens": list(p1),
            "p5_tokens": list(p5),
            "u5_tokens": list(u5),
        },
        "requests": {
            "cached_p2": {
                **greedy_params(cache_prompt=True, n_predict=N_PREDICT, id_slot=0, ignore_eos=True),
                "prompt": list(p2),
            },
            "state_free_p2": {
                **greedy_params(
                    cache_prompt=False, n_predict=N_PREDICT, id_slot=0, ignore_eos=True
                ),
                "prompt": list(p2),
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
    parser.add_argument(
        "--add-special",
        action="store_true",
        help="Include BOS when tokenizing P and U (default False avoids shared BOS at index 0).",
    )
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
            "n_swa": record["n_swa"],
            "a_ckpts_created": record["checkpoints_created_in_log"],
            "a_ckpts_restored": record["checkpoints_restored_in_log"],
            "a_ckpts_erased": record["checkpoints_erased_in_log"],
            "b_ckpts_restored": record["cases"]["b_control"]["log_summary"]["checkpoints_restored"],
            "a_cache_n": record["cases"]["a_mismatch"]["final_cache_n"],
            "b_cache_n": record["cases"]["b_control"]["final_cache_n"],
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
        ctx_checkpoints=8,
        checkpoint_min_step=1,
        swa_full=False,
        ctx_size=2048,
    )
    pairs: Sequence[tuple[str | None, str, str]] = (
        [(c.prompt_id, c.fields["prompt_p"], c.fields["prompt_u"]) for c in dataset.cases]
        if dataset is not None
        else [(None, PROMPT_P, PROMPT_U)]
    )
    tokenized = _tokenize_pairs(
        args.server_bin, args.model, cfg, pairs, add_special=args.add_special
    )
    if dataset is None:
        p_tokens, u_tokens = tokenized[0]
        _run_spec_trials(
            TrialSpec(
                server_bin=args.server_bin,
                model_path=args.model,
                provenance=provenance,
                server_cfg=cfg,
                p_tokens=p_tokens,
                u_tokens=u_tokens,
                add_special=args.add_special,
            ),
            out_path=args.out,
            runs=args.runs,
        )
        return 0

    index_entries: list[dict[str, Any]] = []
    for case, (p_tokens, u_tokens) in zip(dataset.cases, tokenized, strict=True):
        spec = TrialSpec(
            server_bin=args.server_bin,
            model_path=args.model,
            provenance=provenance,
            server_cfg=cfg,
            p_tokens=p_tokens,
            u_tokens=u_tokens,
            add_special=args.add_special,
            prompt_texts=case.fields,
            prompt_meta=prompt_metadata(dataset, case),
        )
        index_entries.extend(
            _run_spec_trials(spec, out_path=args.out, runs=args.runs, prompt_case=case)
        )
    write_prompts_index(
        args.out,
        candidate=1,
        dataset=dataset,
        runs_per_prompt=args.runs,
        entries=index_entries,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
