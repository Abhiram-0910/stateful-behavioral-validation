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


def _tokenize_once(
    server_bin: Path, model_path: Path, cfg: ServerSettings
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    with tempfile.TemporaryDirectory(prefix="sbv-repro5-tok-") as tmp_dir:
        tmp = Path(tmp_dir)

        def argv(port: int) -> list[str]:
            return server_argv(cfg, binary=server_bin, model=model_path, port=port, slot_dir=tmp)

        with Server(argv, tmp / "tokenize.log", startup_timeout_s=120, stop_timeout_s=10) as srv:
            base_url = f"http://127.0.0.1:{srv.port}"
            p_res = _post_json(
                f"{base_url}/tokenize", {"content": PREFIX_TEXT, "add_special": True}
            )
            s_res = _post_json(
                f"{base_url}/tokenize", {"content": SUFFIX_TEXT, "add_special": False}
            )
            if not p_res.ok or not isinstance(p_res.body_json, dict):
                raise RuntimeError(f"prefix tokenize failed: {p_res.status} {p_res.body_text}")
            if not s_res.ok or not isinstance(s_res.body_json, dict):
                raise RuntimeError(f"suffix tokenize failed: {s_res.status} {s_res.body_text}")
            prefix_ids = tuple(int(t) for t in p_res.body_json["tokens"])
            suffix_ids = tuple(int(t) for t in s_res.body_json["tokens"])
            return prefix_ids, prefix_ids + suffix_ids


def _run_continuation(
    base_url: str,
    prompt_tokens: Sequence[int],
    *,
    cache_prompt: bool,
) -> ContinuationOutcome:
    payload = greedy_params(cache_prompt=cache_prompt, n_predict=N_PREDICT, id_slot=0)
    payload["prompt"] = list(prompt_tokens)
    outcome = _post_json(f"{base_url}/completion", payload, timeout_s=300.0)
    if not outcome.ok or not isinstance(outcome.body_json, dict):
        raise RuntimeError(f"continuation failed: HTTP {outcome.status}: {outcome.body_text}")
    if "error" in outcome.body_json:
        raise RuntimeError(f"continuation returned error payload: {outcome.body_json['error']}")
    completion = parse_completion(outcome.body_json)
    if len(completion.generated_token_ids) < N_PREDICT:
        raise RuntimeError(
            f"expected >= {N_PREDICT} generated tokens, got {len(completion.generated_token_ids)}"
        )
    timings = outcome.body_json.get("timings")
    raw_cache_n = timings.get("cache_n") if isinstance(timings, dict) else None
    cache_n = int(raw_cache_n) if raw_cache_n is not None else None
    return ContinuationOutcome(completion=completion, cache_n=cache_n)


def _run_save_restore_case(
    spec: TrialSpec,
    logs: CaseLogs,
    *,
    save_env: Mapping[str, str] | None,
) -> tuple[dict[str, Any], Completion]:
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
            cont = _run_continuation(base_url, spec.full_tokens, cache_prompt=True)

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
    return case_record, cont.completion


def _run_state_free_case(spec: TrialSpec, run_log: Path) -> tuple[dict[str, Any], Completion]:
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
                f"http://127.0.0.1:{srv.port}", spec.full_tokens, cache_prompt=False
            )
    case_record = {
        "env": dict(ROTATION_DISABLE_ENV),
        "cache_n": cont.cache_n,
        "completion": completion_to_dict(cont.completion),
    }
    return case_record, cont.completion


def _side(
    completion: Completion,
) -> tuple[Sequence[float | None], Sequence[Sequence[Mapping[str, Any]] | None]]:
    return completion.logprobs, completion.top_logprobs


def _execute_one(
    spec: TrialSpec, out_json: Path, logs_by_case: Mapping[str, CaseLogs]
) -> dict[str, Any]:
    a_record, a_comp = _run_save_restore_case(spec, logs_by_case["a"], save_env=None)
    b_record, b_comp = _run_save_restore_case(
        spec,
        logs_by_case["b"],
        save_env=ROTATION_DISABLE_ENV,
    )
    c_record, c_comp = _run_state_free_case(spec, logs_by_case["c"].run_log)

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
    return {
        "candidate": 5,
        "pr": 28498,
        "engine_commit": spec.provenance.engine_commit,
        "binary_sha256": spec.provenance.binary_sha256,
        "model_sha256": spec.provenance.model_sha256,
        "model": spec.model_path.name,
        "out": out_json.name,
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
    }


def _build_logs(
    out_path: Path, run_index: int, total_runs: int
) -> tuple[Path, dict[str, CaseLogs]]:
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
        flash_attn="on",
        cache_type_k="q8_0",
        cache_type_v="q8_0",
    )
    prefix_tokens, full_tokens = _tokenize_once(args.server_bin, args.model, cfg)
    spec = TrialSpec(
        server_bin=args.server_bin,
        model_path=args.model,
        provenance=provenance,
        server_cfg=cfg,
        prefix_tokens=prefix_tokens,
        full_tokens=full_tokens,
    )
    for run_index in range(1, args.runs + 1):
        out_json, logs_by_case = _build_logs(args.out, run_index, args.runs)
        record = _execute_one(spec, out_json, logs_by_case)
        write_record(out_json, record)
        summary = {
            "run": run_index,
            "out": out_json.name,
            "engine_commit": provenance.engine_commit,
            "binary_sha256": provenance.binary_sha256,
            "model_sha256": provenance.model_sha256,
            "a_restore_status": record["cases"]["a_mismatch"]["restore_response"]["status"],
            "a_cache_n": record["cases"]["a_mismatch"]["cache_n"],
            "b_restore_status": record["cases"]["b_control"]["restore_response"]["status"],
            "b_cache_n": record["cases"]["b_control"]["cache_n"],
            "c_cache_n": record["cases"]["c_state_free"]["cache_n"],
            "a_vs_c": record["comparisons"]["a_vs_c"],
            "b_vs_c": record["comparisons"]["b_vs_c"],
        }
        print(json.dumps(summary), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
