"""Shared utilities for T6 regression reproduction scripts."""

from __future__ import annotations

import hashlib
import json
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sbv.client import Completion
from sbv.config import ServerSettings

DEFAULT_N_PROBS = 5
DEFAULT_SEED = 0
_CHUNK_BYTES = 1024 * 1024
VALID_PROMPT_GROUPS = frozenset({"fitting", "held_out"})
PROMPT_GROUP_CHOICES = ("all", "fitting", "held_out")
NATURAL_EOS_STOP_TYPES = frozenset({"eos"})
_PROMPT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


@dataclass(frozen=True)
class Provenance:
    engine_commit: str
    binary_sha256: str
    model_sha256: str


@dataclass(frozen=True)
class RunArtifacts:
    out_json: Path
    baseline_log: Path
    stateful_log: Path


@dataclass(frozen=True)
class PromptCase:
    prompt_id: str
    prompt_group: str
    fields: Mapping[str, str]


@dataclass(frozen=True)
class PromptDataset:
    prompts_file: str
    prompts_sha256: str
    cases: tuple[PromptCase, ...]


def prompt_half_for_id(prompt_id: str) -> str:
    """Classify prompt ID into T4 'fitting' (even) or 'held_out' (odd) SHA-256 half."""
    first_nibble = int(hashlib.sha256(prompt_id.encode("utf-8")).hexdigest()[0], 16)
    return "fitting" if first_nibble % 2 == 0 else "held_out"


def _repo_relative_path(path: Path) -> str:
    repo_root = Path(__file__).resolve().parent.parent
    try:
        return path.resolve().relative_to(repo_root).as_posix()
    except ValueError:
        return path.name


def _parse_prompt_line(
    raw_line: str,
    *,
    path: Path,
    line_no: int,
    required_fields: Sequence[str],
    seen_ids: set[str],
) -> PromptCase:
    try:
        obj = json.loads(raw_line)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
    if not isinstance(obj, dict):
        raise ValueError(f"{path}:{line_no}: expected JSON object")

    raw_id = obj.get("id")
    if not isinstance(raw_id, str) or not raw_id or raw_id != raw_id.strip():
        raise ValueError(f"{path}:{line_no}: 'id' must be a non-empty trimmed string")
    if not _PROMPT_ID_RE.fullmatch(raw_id):
        raise ValueError(f"{path}:{line_no}: unsafe prompt id {raw_id!r}")
    if raw_id in seen_ids:
        raise ValueError(f"{path}:{line_no}: duplicate prompt id {raw_id!r}")
    seen_ids.add(raw_id)

    raw_group = obj.get("group")
    if not isinstance(raw_group, str) or raw_group not in VALID_PROMPT_GROUPS:
        raise ValueError(f"{path}:{line_no}: 'group' must be 'fitting' or 'held_out'")
    expected_group = prompt_half_for_id(raw_id)
    if raw_group != expected_group:
        raise ValueError(
            f"{path}:{line_no}: group {raw_group!r} mismatches T4 SHA-256 half "
            f"{expected_group!r} for id {raw_id!r}"
        )

    fields: dict[str, str] = {}
    for key in required_fields:
        val = obj.get(key)
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"{path}:{line_no}: missing or empty field {key!r}")
        fields[key] = val
    return PromptCase(prompt_id=raw_id, prompt_group=raw_group, fields=fields)


def filter_prompt_dataset(dataset: PromptDataset, group: str) -> PromptDataset:
    """Filter a validated PromptDataset to 'all', 'fitting', or 'held_out'."""
    if group not in PROMPT_GROUP_CHOICES:
        raise ValueError(f"invalid prompt group {group!r}; expected one of {PROMPT_GROUP_CHOICES}")
    if group == "all":
        return dataset
    filtered = tuple(case for case in dataset.cases if case.prompt_group == group)
    if not filtered:
        raise ValueError(
            f"prompts file {dataset.prompts_file!r} contains no entries for group {group!r}"
        )
    return PromptDataset(
        prompts_file=dataset.prompts_file,
        prompts_sha256=dataset.prompts_sha256,
        cases=filtered,
    )


def load_prompt_dataset(
    path: Path,
    *,
    required_fields: Sequence[str],
    group: str = "all",
    limit: int | None = None,
) -> PromptDataset:
    """Load and validate a full JSONL prompt file, then optionally filter by group and limit."""
    if not path.is_file():
        raise FileNotFoundError(f"prompts file not found: {path}")
    if group not in PROMPT_GROUP_CHOICES:
        raise ValueError(f"invalid prompt group {group!r}; expected one of {PROMPT_GROUP_CHOICES}")
    if limit is not None and limit < 1:
        raise ValueError(f"--limit must be >= 1, got {limit}")
    cases: list[PromptCase] = []
    seen_ids: set[str] = set()
    for line_no, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        cases.append(
            _parse_prompt_line(
                stripped,
                path=path,
                line_no=line_no,
                required_fields=required_fields,
                seen_ids=seen_ids,
            )
        )
    if not cases:
        raise ValueError(f"prompts file contains no entries: {path}")
    dataset = PromptDataset(
        prompts_file=_repo_relative_path(path),
        prompts_sha256=sha256_file(path),
        cases=tuple(cases),
    )
    dataset = filter_prompt_dataset(dataset, group)
    selected = dataset.cases[:limit] if limit is not None else dataset.cases
    return PromptDataset(
        prompts_file=dataset.prompts_file,
        prompts_sha256=dataset.prompts_sha256,
        cases=selected,
    )


def prompt_metadata(dataset: PromptDataset, case: PromptCase) -> dict[str, str]:
    return {
        "prompts_file": dataset.prompts_file,
        "prompts_sha256": dataset.prompts_sha256,
        "prompt_id": case.prompt_id,
        "prompt_group": case.prompt_group,
    }


def resolve_prompt_out_paths(
    out_path: Path, prompt_id: str, run_index: int, total_runs: int
) -> tuple[Path, Path]:
    out_dir = out_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_path.stem
    suffix = out_path.suffix or ".json"
    out_json = (
        out_dir / f"{stem}-{prompt_id}{suffix}"
        if total_runs == 1
        else out_dir / f"{stem}-{prompt_id}-run{run_index}{suffix}"
    )
    log_prefix = out_dir / f"{stem}-{prompt_id}-run{run_index}"
    return out_json, log_prefix


def check_short_generation(
    generated_count: int,
    stop_type: str,
    expected_n_predict: int,
    label: str,
) -> dict[str, Any] | None:
    """Return structured early_eos metadata on natural EOS short stop, else raise."""
    if generated_count >= expected_n_predict:
        return None
    if stop_type in NATURAL_EOS_STOP_TYPES:
        return {
            "label": label,
            "stop_type": stop_type,
            "generated_count": generated_count,
            "expected_n_predict": expected_n_predict,
            "reason": "early_eos",
        }
    raise RuntimeError(
        f"{label}: expected >= {expected_n_predict} generated tokens, "
        f"got {generated_count} (stop_type={stop_type!r})"
    )


def check_early_eos(
    completion: Completion,
    expected_n_predict: int,
    label: str,
) -> dict[str, Any] | None:
    """Return early_eos dict if generation stopped naturally before expected_n_predict."""
    return check_short_generation(
        len(completion.generated_token_ids),
        completion.stop_type,
        expected_n_predict,
        label,
    )


def log_early_eos(context_label: str, side_info: Mapping[str, Any]) -> None:
    """Emit a concise stderr diagnostic when a side stops early on natural EOS."""
    print(
        f"early_eos: {context_label} side={side_info['label']} "
        f"got={side_info['generated_count']}/{side_info['expected_n_predict']} "
        f"stop_type={side_info['stop_type']!r}",
        file=sys.stderr,
        flush=True,
    )


def summarize_eligibility(ineligible_sides: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Build per-record eligibility metadata from collected short-EOS side reports."""
    sides = [dict(side) for side in ineligible_sides]
    eligible = len(sides) == 0
    return {
        "eligible": eligible,
        "ineligible_reason": None if eligible else "early_eos",
        "ineligible_sides": sides,
    }


def summarize_index_eligibility(entries: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Summarize eligible/ineligible prompt counts across a --prompts index."""
    eligible_count = 0
    ineligible_count = 0
    by_group = {"fitting": 0, "held_out": 0}
    seen_ineligible_ids: set[str] = set()
    ineligible_prompt_ids: list[str] = []
    for entry in entries:
        if entry.get("eligible", True):
            eligible_count += 1
            continue
        ineligible_count += 1
        group = str(entry.get("prompt_group", ""))
        if group in by_group:
            by_group[group] += 1
        pid = str(entry.get("prompt_id", ""))
        if pid and pid not in seen_ineligible_ids:
            seen_ineligible_ids.add(pid)
            ineligible_prompt_ids.append(pid)
    return {
        "eligible_count": eligible_count,
        "ineligible_count": ineligible_count,
        "ineligible_by_group": by_group,
        "ineligible_prompt_ids": ineligible_prompt_ids,
    }


def write_prompts_index(
    out_path: Path,
    *,
    candidate: int,
    dataset: PromptDataset,
    runs_per_prompt: int,
    entries: Sequence[Mapping[str, Any]],
) -> None:
    elig = summarize_index_eligibility(entries)
    write_record(
        out_path,
        {
            "candidate": candidate,
            "prompts_file": dataset.prompts_file,
            "prompts_sha256": dataset.prompts_sha256,
            "prompt_count": len(dataset.cases),
            "runs_per_prompt": runs_per_prompt,
            **elig,
            "entries": list(entries),
        },
    )
    by_group = elig["ineligible_by_group"]
    print(
        f"eligible={elig['eligible_count']} ineligible={elig['ineligible_count']} "
        f"(fitting={by_group['fitting']}, held_out={by_group['held_out']})",
        file=sys.stderr,
        flush=True,
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def load_provenance(server_bin: Path, model_path: Path) -> Provenance:
    binary_sha = sha256_file(server_bin)
    model_sha = sha256_file(model_path)
    build_info_path = server_bin.parent.parent / "build-info.json"
    engine_commit = "unknown"
    if build_info_path.is_file():
        info = json.loads(build_info_path.read_text(encoding="utf-8"))
        recorded_sha = info.get("binary_sha256")
        if recorded_sha is not None and recorded_sha != binary_sha:
            raise RuntimeError(
                f"binary_sha256 mismatch for {server_bin}: "
                f"computed {binary_sha}, build-info.json has {recorded_sha}"
            )
        commit_val = info.get("commit")
        if isinstance(commit_val, str) and commit_val:
            engine_commit = commit_val
    return Provenance(
        engine_commit=engine_commit,
        binary_sha256=binary_sha,
        model_sha256=model_sha,
    )


def settings(
    *,
    parallel: int = 1,
    cache_ram: int = 0,
    cache_prompt: bool = False,
    **overrides: Any,
) -> ServerSettings:
    params: dict[str, Any] = {
        "flash_attn": "off",
        "parallel": parallel,
        "fit": "off",
        "kv_unified": False,
        "cache_ram": cache_ram,
        "cache_prompt": cache_prompt,
        "cache_idle_slots": False,
        "context_shift": False,
        "cache_reuse": 0,
        "checkpoint_min_step": 8192,
        "swa_full": False,
        "ctx_checkpoints": 0,
        "ctx_size": 4096,
        "gpu_layers": 0,
        "device": "none",
        "threads": 8,
        "batch_size": 512,
        "ubatch_size": 512,
        "cache_type_k": "f16",
        "cache_type_v": "f16",
    }
    params.update(overrides)
    return ServerSettings(**params)


def greedy_params(
    *,
    cache_prompt: bool,
    n_predict: int,
    id_slot: int = 0,
    stream: bool = False,
    ignore_eos: bool = False,
) -> dict[str, Any]:
    params: dict[str, Any] = {
        "n_predict": n_predict,
        "temperature": 0.0,
        "samplers": ["temperature"],
        "seed": DEFAULT_SEED,
        "n_probs": DEFAULT_N_PROBS,
        "cache_prompt": cache_prompt,
        "id_slot": id_slot,
        "return_tokens": True,
    }
    if stream:
        params["stream"] = True
    if ignore_eos:
        params["ignore_eos"] = True
    return params


def completion_to_dict(reply: Completion) -> dict[str, Any]:
    return {
        "generated_token_ids": list(reply.generated_token_ids),
        "generated_text": reply.generated_text,
        "logprobs": list(reply.logprobs),
        "top_logprobs": [
            list(entry) if entry is not None else None for entry in reply.top_logprobs
        ],
        "alignment": reply.alignment,
        "null_indexes": list(reply.null_indexes),
        "ambiguous_indexes": list(reply.ambiguous_indexes),
        "non_finite_indexes": list(reply.non_finite_indexes),
        "stop_type": reply.stop_type,
        "truncated": reply.truncated,
        "tokens_evaluated": reply.tokens_evaluated,
        "tokens_cached": reply.tokens_cached,
    }


def _parse_top_list(raw_top: object) -> list[dict[str, Any]] | None:
    if not isinstance(raw_top, list):
        return None
    parsed: list[dict[str, Any]] = []
    for item in raw_top:
        if isinstance(item, dict) and "id" in item:
            lp = item.get("logprob")
            parsed.append(
                {
                    "id": int(item["id"]),
                    "logprob": None if lp is None else float(lp),
                }
            )
    return parsed


def extract_chunk_top_logprobs(
    chunk: Mapping[str, Any],
) -> tuple[list[float | None], list[list[dict[str, Any]] | None]]:
    probs = chunk.get("completion_probabilities")
    if not isinstance(probs, list):
        return [], []
    logprobs: list[float | None] = []
    top_lists: list[list[dict[str, Any]] | None] = []
    for item in probs:
        if not isinstance(item, dict):
            continue
        lp = item.get("logprob")
        logprobs.append(None if lp is None else float(lp))
        top_lists.append(_parse_top_list(item.get("top_logprobs")))
    return logprobs, top_lists


def _lookup_token_logprob(
    top_entries: Sequence[Mapping[str, Any]] | None, token_id: int
) -> float | None:
    if not top_entries:
        return None
    for entry in top_entries:
        if entry.get("id") == token_id:
            lp = entry.get("logprob")
            return None if lp is None else float(lp)
    return None


def _top1_minus_top2_margin(top_entries: Sequence[Mapping[str, Any]] | None) -> float | None:
    if not top_entries:
        return None
    lps = sorted(
        (float(e["logprob"]) for e in top_entries if e.get("logprob") is not None),
        reverse=True,
    )
    if len(lps) < 2:
        return None
    return lps[0] - lps[1]


def _max_same_token_diff(
    baseline_logprobs: Sequence[float | None],
    stateful_logprobs: Sequence[float | None],
    limit: int,
) -> float | None:
    max_diff: float | None = None
    count = min(limit, len(baseline_logprobs), len(stateful_logprobs))
    for i in range(count):
        b_lp = baseline_logprobs[i]
        s_lp = stateful_logprobs[i]
        if b_lp is None or s_lp is None:
            continue
        diff = abs(s_lp - b_lp)
        if max_diff is None or diff > max_diff:
            max_diff = diff
    return max_diff


def _first_divergence_details(
    index: int,
    base_tokens: Sequence[int],
    state_tokens: Sequence[int],
    base_side: tuple[Sequence[float | None], Sequence[Sequence[Mapping[str, Any]] | None]],
    state_side: tuple[Sequence[float | None], Sequence[Sequence[Mapping[str, Any]] | None]],
) -> dict[str, Any]:
    b_lps, b_tops = base_side
    s_lps, s_tops = state_side
    b_tok = base_tokens[index]
    s_tok = state_tokens[index]
    b_top = b_tops[index] if index < len(b_tops) else None
    s_top = s_tops[index] if index < len(s_tops) else None
    return {
        "token_index": index,
        "baseline_token_id": b_tok,
        "stateful_token_id": s_tok,
        "baseline_token_logprob_on_baseline": b_lps[index] if index < len(b_lps) else None,
        "baseline_token_logprob_on_stateful": _lookup_token_logprob(s_top, b_tok),
        "stateful_token_logprob_on_baseline": _lookup_token_logprob(b_top, s_tok),
        "stateful_token_logprob_on_stateful": s_lps[index] if index < len(s_lps) else None,
        "baseline_top1_minus_top2_margin": _top1_minus_top2_margin(b_top),
        "stateful_top1_minus_top2_margin": _top1_minus_top2_margin(s_top),
    }


def compare_runs(
    base_tokens: Sequence[int],
    base_side: tuple[Sequence[float | None], Sequence[Sequence[Mapping[str, Any]] | None]],
    state_tokens: Sequence[int],
    state_side: tuple[Sequence[float | None], Sequence[Sequence[Mapping[str, Any]] | None]],
) -> dict[str, Any]:
    n_cmp = min(len(base_tokens), len(state_tokens))
    first_div_idx: int | None = None
    for i in range(n_cmp):
        if base_tokens[i] != state_tokens[i]:
            first_div_idx = i
            break

    first_div = (
        _first_divergence_details(first_div_idx, base_tokens, state_tokens, base_side, state_side)
        if first_div_idx is not None
        else None
    )
    prefix_limit = first_div_idx if first_div_idx is not None else n_cmp
    max_same_diff = _max_same_token_diff(base_side[0], state_side[0], prefix_limit)
    return {
        "tokens_match": first_div is None and len(base_tokens) == len(state_tokens),
        "compared_tokens": n_cmp,
        "baseline_count": len(base_tokens),
        "stateful_count": len(state_tokens),
        "max_same_token_logprob_diff_before_divergence": max_same_diff,
        "first_divergence": first_div,
    }


def build_run_artifacts(out_path: Path, run_index: int, total_runs: int) -> RunArtifacts:
    out_dir = out_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_path.stem
    suffix = out_path.suffix or ".json"
    out_json = out_path if total_runs == 1 else out_dir / f"{stem}-run{run_index}{suffix}"
    base_log = out_dir / f"{stem}-run{run_index}-baseline.log"
    state_log = out_dir / f"{stem}-run{run_index}-stateful.log"
    return RunArtifacts(out_json=out_json, baseline_log=base_log, stateful_log=state_log)


def write_record(out_path: Path, record: Mapping[str, Any]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


def run_fresh_trials(
    *,
    out_path: Path,
    runs: int,
    execute_one: Callable[[RunArtifacts], dict[str, Any]],
) -> list[dict[str, Any]]:
    if runs < 1:
        raise ValueError(f"--runs must be >= 1, got {runs}")
    records: list[dict[str, Any]] = []
    for run_index in range(1, runs + 1):
        artifacts = build_run_artifacts(out_path, run_index, runs)
        record = execute_one(artifacts)
        write_record(artifacts.out_json, record)
        records.append(record)
        summary = {
            "run": run_index,
            "out": artifacts.out_json.name,
            "baseline_log": artifacts.baseline_log.name,
            "stateful_log": artifacts.stateful_log.name,
            "engine_commit": record["engine_commit"],
            "binary_sha256": record["binary_sha256"],
            "model_sha256": record["model_sha256"],
            "comparison": record["comparison"],
        }
        for key in (
            "bos_prompts",
            "eligible",
            "ineligible_reason",
            "ineligible_sides",
        ):
            if key in record:
                summary[key] = record[key]
        if isinstance(record.get("stateful"), dict) and "timing" in record["stateful"]:
            summary["timing"] = record["stateful"]["timing"]
        print(json.dumps(summary), flush=True)
    return records
