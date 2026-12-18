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
    Provenance,
    compare_runs,
    completion_to_dict,
    greedy_params,
    load_provenance,
    settings,
    write_record,
)
from sbv.client import Completion, parse_completion
from sbv.config import ServerSettings, server_argv
from sbv.server import Server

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


@dataclass(frozen=True)
class StepOutcome:
    completion: Completion
    cache_n: int | None


@dataclass(frozen=True)
class LogSummary:
    n_swa: int | None
    checkpoints_created: int
    checkpoints_restored: int
    checkpoints_erased: int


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
    server_bin: Path, model_path: Path, cfg: ServerSettings, *, add_special: bool
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    with tempfile.TemporaryDirectory(prefix="sbv-repro1-tok-") as tmp_dir:
        tmp = Path(tmp_dir)

        def argv(port: int) -> list[str]:
            return server_argv(cfg, binary=server_bin, model=model_path, port=port, slot_dir=tmp)

        with Server(argv, tmp / "tokenize.log", startup_timeout_s=120, stop_timeout_s=10) as srv:
            base_url = f"http://127.0.0.1:{srv.port}"
            p_res = _post_json(
                f"{base_url}/tokenize", {"content": PROMPT_P, "add_special": add_special}
            )
            u_res = _post_json(
                f"{base_url}/tokenize", {"content": PROMPT_U, "add_special": add_special}
            )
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
    ignore_eos: bool = True,
) -> StepOutcome:
    payload = greedy_params(
        cache_prompt=cache_prompt,
        n_predict=n_predict,
        id_slot=0,
        ignore_eos=ignore_eos,
    )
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
    steps: Sequence[tuple[Sequence[int], bool, int]],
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
            for tokens, cache_prompt, n_predict in steps:
                outcomes.append(
                    _complete(base_url, tokens, cache_prompt=cache_prompt, n_predict=n_predict)
                )
    return tuple(outcomes), _summarize_log(log_path)


def _execute_one(spec: TrialSpec, out_json: Path, prefix: Path) -> dict[str, Any]:
    p2 = spec.p_tokens[:2]
    p1 = spec.p_tokens[:1]
    p5 = spec.p_tokens[:5]
    u5 = spec.u_tokens[:5]

    a_log = prefix.parent / f"{prefix.name}-a-mismatch.log"
    b_log = prefix.parent / f"{prefix.name}-b-control.log"
    c_log = prefix.parent / f"{prefix.name}-c-baseline.log"

    # (a) Unrelated prompt U[:5] creates checkpoint at n_tokens=1, P[:1] shares pos=0, then P[:2].
    a_steps, a_summary = _run_server_steps(
        spec, a_log, ((u5, True, 1), (p1, True, 1), (p2, True, N_PREDICT))
    )
    # (b) Healthy control: valid same-prefix P[:5] creates checkpoint at n_tokens=1, then P[:2].
    b_steps, b_summary = _run_server_steps(spec, b_log, ((p5, True, 1), (p2, True, N_PREDICT)))
    # (c) State-free baseline: fresh server evaluates P[:2] with cache_prompt=False.
    c_steps, c_summary = _run_server_steps(spec, c_log, ((p2, False, N_PREDICT),))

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
    reproduced = (not a_vs_c["tokens_match"]) and a_summary.checkpoints_created > 0
    return {
        "candidate": 1,
        "pr": 30666,
        "reproduced": reproduced,
        "add_special": spec.add_special,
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
    }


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
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    if args.runs < 1:
        raise ValueError(f"--runs must be >= 1, got {args.runs}")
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
    p_tokens, u_tokens = _tokenize_once(
        args.server_bin, args.model, cfg, add_special=args.add_special
    )
    spec = TrialSpec(
        server_bin=args.server_bin,
        model_path=args.model,
        provenance=provenance,
        server_cfg=cfg,
        p_tokens=p_tokens,
        u_tokens=u_tokens,
        add_special=args.add_special,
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
        print(json.dumps(summary), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
