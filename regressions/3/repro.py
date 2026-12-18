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


def _tokenize_once(
    server_bin: Path, model_path: Path, cfg: ServerSettings
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    with tempfile.TemporaryDirectory(prefix="sbv-repro3-tok-") as tmp_dir:
        tmp = Path(tmp_dir)

        def argv(port: int) -> list[str]:
            return server_argv(cfg, binary=server_bin, model=model_path, port=port, slot_dir=tmp)

        with Server(argv, tmp / "tokenize.log", startup_timeout_s=120, stop_timeout_s=10) as srv:
            base_url = f"http://127.0.0.1:{srv.port}"
            s_res = _post_json(
                f"{base_url}/tokenize", {"content": PROMPT_SAVE, "add_special": True}
            )
            v_res = _post_json(
                f"{base_url}/tokenize", {"content": PROMPT_VERIFY, "add_special": True}
            )
            if not s_res.ok or not isinstance(s_res.body_json, dict):
                raise RuntimeError(f"save tokenize failed: {s_res.status} {s_res.body_text}")
            if not v_res.ok or not isinstance(v_res.body_json, dict):
                raise RuntimeError(f"verify tokenize failed: {v_res.status} {v_res.body_text}")
            return (
                tuple(int(t) for t in s_res.body_json["tokens"]),
                tuple(int(t) for t in v_res.body_json["tokens"]),
            )


def _corrupt_slot_file(path: Path) -> dict[str, int]:
    data = bytearray(path.read_bytes())
    total = len(data)
    end = total - (total // 4)
    if total < 3 * CORRUPT_HEADER_KEEP or end <= CORRUPT_HEADER_KEEP:
        raise RuntimeError(f"slot file {path} too small to corrupt cleanly: {total} bytes")
    data[CORRUPT_HEADER_KEEP:end] = b"\xff" * (end - CORRUPT_HEADER_KEEP)
    path.write_bytes(bytes(data))
    return {"total_bytes": total, "corrupt_start": CORRUPT_HEADER_KEEP, "corrupt_end": end}


def _run_verify(base_url: str, tokens: Sequence[int]) -> CompletionOutcome:
    payload = greedy_params(cache_prompt=False, n_predict=N_PREDICT, id_slot=1)
    payload["prompt"] = list(tokens)
    outcome = _post_json(f"{base_url}/completion", payload, timeout_s=300.0)
    if not outcome.ok or not isinstance(outcome.body_json, dict):
        raise RuntimeError(f"verify completion failed: HTTP {outcome.status}: {outcome.body_text}")
    if "error" in outcome.body_json:
        raise RuntimeError(f"verify returned error payload: {outcome.body_json['error']}")
    completion = parse_completion(outcome.body_json)
    if len(completion.generated_token_ids) < N_PREDICT:
        raise RuntimeError(
            f"expected >= {N_PREDICT} generated tokens, got {len(completion.generated_token_ids)}"
        )
    timings = outcome.body_json.get("timings")
    raw_cache_n = timings.get("cache_n") if isinstance(timings, dict) else None
    cache_n = int(raw_cache_n) if raw_cache_n is not None else None
    return CompletionOutcome(completion=completion, cache_n=cache_n)


def _run_save_then_restore(
    spec: TrialSpec,
    save_log: Path,
    restore_log: Path,
    *,
    corrupt_snapshot: bool,
) -> tuple[dict[str, Any], Completion]:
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
            verify = _run_verify(base_url, spec.verify_tokens)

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
    return record, verify.completion


def _run_state_free(spec: TrialSpec, log_path: Path) -> tuple[dict[str, Any], Completion]:
    with tempfile.TemporaryDirectory(prefix="sbv-repro3-base-") as tmp_dir:
        argv = _argv_builder(spec, Path(tmp_dir))
        with Server(argv, log_path, startup_timeout_s=120, stop_timeout_s=10) as srv:
            verify = _run_verify(f"http://127.0.0.1:{srv.port}", spec.verify_tokens)
    return {
        "verify_cache_n": verify.cache_n,
        "completion": completion_to_dict(verify.completion),
    }, verify.completion


def _side(
    comp: Completion,
) -> tuple[Sequence[float | None], Sequence[Sequence[Mapping[str, Any]] | None]]:
    return comp.logprobs, comp.top_logprobs


def _execute_one(spec: TrialSpec, out_json: Path, prefix: Path) -> dict[str, Any]:
    a_save_log = prefix.parent / f"{prefix.name}-a-save.log"
    a_rest_log = prefix.parent / f"{prefix.name}-a-restore.log"
    b_save_log = prefix.parent / f"{prefix.name}-b-save.log"
    b_rest_log = prefix.parent / f"{prefix.name}-b-restore.log"
    c_log = prefix.parent / f"{prefix.name}-c-baseline.log"

    a_rec, a_comp = _run_save_then_restore(spec, a_save_log, a_rest_log, corrupt_snapshot=True)
    b_rec, b_comp = _run_save_then_restore(spec, b_save_log, b_rest_log, corrupt_snapshot=False)
    c_rec, c_comp = _run_state_free(spec, c_log)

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
        "candidate": 3,
        "pr": 27530,
        "engine_commit": spec.provenance.engine_commit,
        "binary_sha256": spec.provenance.binary_sha256,
        "model_sha256": spec.provenance.model_sha256,
        "model": spec.model_path.name,
        "out": out_json.name,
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
    if args.runs < 1:
        raise ValueError(f"--runs must be >= 1, got {args.runs}")
    provenance = load_provenance(args.server_bin, args.model)
    cfg = settings(
        parallel=2,
        cache_ram=0,
        cache_prompt=True,
        kv_unified=True,
        flash_attn="off",
        ctx_size=1024,
    )
    save_tokens, verify_tokens = _tokenize_once(args.server_bin, args.model, cfg)
    spec = TrialSpec(
        server_bin=args.server_bin,
        model_path=args.model,
        provenance=provenance,
        server_cfg=cfg,
        save_tokens=save_tokens,
        verify_tokens=verify_tokens,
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
            "a_restore_status": record["cases"]["a_corrupted_restore"]["restore_response"][
                "status"
            ],
            "b_restore_status": record["cases"]["b_control_clean_restore"]["restore_response"][
                "status"
            ],
            "a_vs_c": record["comparisons"]["a_vs_c"],
            "b_vs_c": record["comparisons"]["b_vs_c"],
        }
        print(json.dumps(summary), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
