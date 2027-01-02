"""`--prompts` mode for the T7 repros (#13, #14), shaped like PR #17's `regressions/10/repro.py`.

Same options and validation errors as #10 (`--prompts`, `--prompt-group`, `--limit`), the same
per-prompt output names and index file (`resolve_prompt_out_paths`, `write_prompts_index`),
and one record per prompt per run. The T8 round-2 declaration in `docs/regressions-new.md`
fixes these repros to their attempt-2 settings, so `--prompts` also requires `--attempt 2`.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from regressions.common import (
    PROMPT_GROUP_CHOICES,
    PromptCase,
    PromptDataset,
    RunArtifacts,
    check_short_generation,
    load_prompt_dataset,
    log_early_eos,
    prompt_metadata,
    resolve_prompt_out_paths,
    summarize_eligibility,
    write_prompts_index,
    write_record,
)

ELIGIBILITY_KEYS = ("eligible", "ineligible_reason", "ineligible_sides")
# What execute_case gets for one prompt and run: the case, its prompt metadata, and the paths.
ExecuteCase = Callable[[PromptCase, Mapping[str, str], RunArtifacts], dict[str, Any]]


def add_prompt_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--prompts", type=Path, default=None)
    parser.add_argument(
        "--prompt-group",
        choices=PROMPT_GROUP_CHOICES,
        default="all",
        help="Subset of prompts to run when --prompts is set (default: all).",
    )
    parser.add_argument("--limit", type=int, default=None)


def load_prompt_args(
    args: argparse.Namespace, *, required_fields: Sequence[str]
) -> PromptDataset | None:
    """The validated dataset for --prompts, or None when it is not given."""
    if args.limit is not None and args.prompts is None:
        raise ValueError("--limit requires --prompts")
    if args.prompt_group != "all" and args.prompts is None:
        raise ValueError("--prompt-group requires --prompts")
    if args.prompts is None:
        return None
    if args.attempt != 2:
        raise ValueError(f"--prompts requires --attempt 2, got --attempt {args.attempt}")
    return load_prompt_dataset(
        args.prompts, required_fields=required_fields, group=args.prompt_group, limit=args.limit
    )


def eligibility(
    context_label: str, sides: Sequence[tuple[str, int, str]], expected_n_predict: int
) -> dict[str, Any]:
    """Eligibility fields for one record from (label, generated count, stop type) per side."""
    short = [check_short_generation(n, stop, expected_n_predict, label) for label, n, stop in sides]
    ineligible = [s for s in short if s is not None]
    for side in ineligible:
        log_early_eos(context_label, side)
    return summarize_eligibility(ineligible)


def run_prompt_dataset(
    *,
    out: Path,
    runs: int,
    candidate: int,
    dataset: PromptDataset,
    execute_case: ExecuteCase,
) -> None:
    if runs < 1:
        raise ValueError(f"--runs must be >= 1, got {runs}")
    entries: list[dict[str, Any]] = []
    for case in dataset.cases:
        meta = prompt_metadata(dataset, case)
        for run_index in range(1, runs + 1):
            out_json, log_prefix = resolve_prompt_out_paths(out, case.prompt_id, run_index, runs)
            artifacts = RunArtifacts(
                out_json=out_json,
                baseline_log=Path(f"{log_prefix}-baseline.log"),
                stateful_log=Path(f"{log_prefix}-stateful.log"),
            )
            record = execute_case(case, meta, artifacts)
            write_record(out_json, record)
            elig = {key: record[key] for key in ELIGIBILITY_KEYS}
            run_info = {"run": run_index, "out": out_json.name, **elig}
            entries.append(
                {"prompt_id": case.prompt_id, "prompt_group": case.prompt_group, **run_info}
            )
            print(json.dumps({**meta, **run_info, "comparison": record["comparison"]}), flush=True)
    write_prompts_index(
        out, candidate=candidate, dataset=dataset, runs_per_prompt=runs, entries=entries
    )
