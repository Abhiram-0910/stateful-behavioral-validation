"""Reproduce Candidate #1 (PR #30666): SWA checkpoint restored from unrelated prompt."""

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
    RunArtifacts,
    compare_runs,
    completion_to_dict,
    greedy_params,
    load_provenance,
    run_fresh_trials,
    settings,
)
from sbv.client import Completion, parse_completion
from sbv.config import ServerSettings, server_argv
from sbv.server import Server

PROMPT_P = "Purple elephants quietly compose sonnets about tax law while baking bread. " * 2
PROMPT_U = "The quick brown fox jumps over the lazy dog before midnight. "
N_PREDICT = 128

_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


@dataclass(frozen=True)
class TrialSpec:
    server_bin: Path
    model_path: Path
    provenance: Provenance
    server_cfg: ServerSettings
    p_tokens: tuple[int, ...]
    u_tokens: tuple[int, ...]


@dataclass(frozen=True)
class StepOutcome:
    completion: Completion
    cache_n: int | None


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


def _tokenize_once(
    server_bin: Path, model_path: Path, cfg: ServerSettings
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    with tempfile.TemporaryDirectory(prefix="sbv-repro1-tok-") as tmp_dir:
        tmp = Path(tmp_dir)

        def argv(port: int) -> list[str]:
            return server_argv(cfg, binary=server_bin, model=model_path, port=port, slot_dir=tmp)

        with Server(argv, tmp / "tokenize.log", startup_timeout_s=120, stop_timeout_s=10) as srv:
            base_url = f"http://127.0.0.1:{srv.port}"
            p_res = _post_json(f"{base_url}/tokenize", {"content": PROMPT_P, "add_special": True})
            u_res = _post_json(f"{base_url}/tokenize", {"content": PROMPT_U, "add_special": True})
            return (
                tuple(int(t) for t in p_res["tokens"]),
                tuple(int(t) for t in u_res["tokens"]),
            )


def _complete(
    base_url: str,
    tokens: Sequence[int],
    *,
    cache_prompt: bool,
    n_predict: int,
) -> StepOutcome:
    payload = greedy_params(cache_prompt=cache_prompt, n_predict=n_predict, id_slot=0)
    payload["prompt"] = list(tokens)
    reply = _post_json(f"{base_url}/completion", payload, timeout_s=300.0)
    completion = parse_completion(reply)
    if len(completion.generated_token_ids) < n_predict:
        raise RuntimeError(
            f"expected >= {n_predict} generated tokens, got {len(completion.generated_token_ids)}"
        )
    timings = reply.get("timings")
    raw_cache_n = timings.get("cache_n") if isinstance(timings, dict) else None
    cache_n = int(raw_cache_n) if raw_cache_n is not None else None
    return StepOutcome(completion=completion, cache_n=cache_n)


def _side(
    comp: Completion,
) -> tuple[Sequence[float | None], Sequence[Sequence[Mapping[str, Any]] | None]]:
    return comp.logprobs, comp.top_logprobs


def _execute_one(spec: TrialSpec, artifacts: RunArtifacts) -> dict[str, Any]:
    p_prefix2 = spec.p_tokens[:2]
    p_prefix1 = spec.p_tokens[:1]
    u_prefix5 = spec.u_tokens[:5]

    with tempfile.TemporaryDirectory(prefix="sbv-repro1-run-") as tmp_dir:
        tmp = Path(tmp_dir)
        base_slots = tmp / "base"
        state_slots = tmp / "state"
        base_slots.mkdir()
        state_slots.mkdir()

        def base_argv(port: int) -> list[str]:
            return server_argv(
                spec.server_cfg,
                binary=spec.server_bin,
                model=spec.model_path,
                port=port,
                slot_dir=base_slots,
            )

        def state_argv(port: int) -> list[str]:
            return server_argv(
                spec.server_cfg,
                binary=spec.server_bin,
                model=spec.model_path,
                port=port,
                slot_dir=state_slots,
            )

        with Server(
            base_argv, artifacts.baseline_log, startup_timeout_s=120, stop_timeout_s=10
        ) as srv:
            base_url = f"http://127.0.0.1:{srv.port}"
            baseline = _complete(base_url, p_prefix2, cache_prompt=False, n_predict=N_PREDICT)

        with Server(
            state_argv, artifacts.stateful_log, startup_timeout_s=120, stop_timeout_s=10
        ) as srv:
            base_url = f"http://127.0.0.1:{srv.port}"
            step_u = _complete(base_url, u_prefix5, cache_prompt=True, n_predict=1)
            step_p1 = _complete(base_url, p_prefix1, cache_prompt=True, n_predict=1)
            stateful = _complete(base_url, p_prefix2, cache_prompt=True, n_predict=N_PREDICT)

    stateful_log_text = artifacts.stateful_log.read_text(encoding="utf-8", errors="replace")
    checkpoints_created = stateful_log_text.count("created context checkpoint")
    comparison = compare_runs(
        baseline.completion.generated_token_ids,
        _side(baseline.completion),
        stateful.completion.generated_token_ids,
        _side(stateful.completion),
    )
    return {
        "candidate": 1,
        "pr": 30666,
        "reproduced": False,
        "non_repro_reason": (
            "TinyLlama-1.1B has n_swa=0 and partial seq_rm support, so do_checkpoint "
            "evaluates to false in server-context.cpp (no context checkpoints created); "
            "scripts/models.tsv provides no SWA/hybrid model."
        ),
        "checkpoints_created_in_log": checkpoints_created,
        "engine_commit": spec.provenance.engine_commit,
        "binary_sha256": spec.provenance.binary_sha256,
        "model_sha256": spec.provenance.model_sha256,
        "model": spec.model_path.name,
        "baseline_log": artifacts.baseline_log.name,
        "stateful_log": artifacts.stateful_log.name,
        "state_free": {
            "cache_n": baseline.cache_n,
            "reply": completion_to_dict(baseline.completion),
        },
        "stateful": {
            "u_prefix5_cache_n": step_u.cache_n,
            "p_prefix1_cache_n": step_p1.cache_n,
            "final_cache_n": stateful.cache_n,
            "reply": completion_to_dict(stateful.completion),
        },
        "comparison": comparison,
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
    p_tokens, u_tokens = _tokenize_once(args.server_bin, args.model, cfg)
    spec = TrialSpec(
        server_bin=args.server_bin,
        model_path=args.model,
        provenance=provenance,
        server_cfg=cfg,
        p_tokens=p_tokens,
        u_tokens=u_tokens,
    )
    run_fresh_trials(
        out_path=args.out,
        runs=args.runs,
        execute_one=lambda artifacts: _execute_one(spec, artifacts),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
