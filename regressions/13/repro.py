"""Reproduce Candidate #13 (PR #30367): a global LoRA change keeps the slot's old KV.

Follows the recipe in docs/regressions-new.md, taken from upstream's
tools/server/tests/unit/test_lora.py::test_lora_global_change_clears_slot_cache at fix commit
58a4a6b49ccc5a8915da562e8f384760c817d8d9.

Three sides per run, each on its own fresh server:
- margin sequence: the recipe's steps with greedy_params (n_probs, samplers, seed 42), prompt
  sent as token ids. Step 3 is the stateful side; step 4 is the healthy-state control.
- state-free baselines: a fresh server, scale set once, one request with caching off.
- test-exact: the recipe's raw request fields and its assertions. Reported separately; it never
  decides "reproduced" (no n_probs, so no margins).
"""

from __future__ import annotations

import argparse
import json
import tempfile
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from regressions.common import (
    RunArtifacts,
    compare_runs,
    completion_to_dict,
    greedy_params,
    load_provenance,
    run_fresh_trials,
    settings,
    sha256_file,
)
from sbv.client import Completion, parse_completion
from sbv.config import ServerSettings, server_argv
from sbv.server import Server

PROMPT = (
    "Look in thy glass and tell the face thou viewest, now is the time that face should form "
    "another, whose fresh repair if now thou not renewest, thou dost beguile the world, unbless "
    "some mother."
)
N_PREDICT = 16
SEED = 42
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


@dataclass(frozen=True)
class Spec:
    server_bin: Path
    model: Path
    lora: Path
    cfg: ServerSettings
    prompt_ids: tuple[int, ...]


def _post(url: str, payload: object, timeout_s: float = 300.0) -> Any:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with _OPENER.open(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {url}: {body}") from exc


def _argv(spec: Spec, slot_dir: Path) -> Callable[[int], list[str]]:
    def build(port: int) -> list[str]:
        base = server_argv(
            spec.cfg, binary=spec.server_bin, model=spec.model, port=port, slot_dir=slot_dir
        )
        # Recipe: ServerPreset.stories15m_moe() plus the test's --lora; no init-without-apply.
        return [
            *base,
            "--lora",
            str(spec.lora),
            "--n-predict",
            "64",
            "--temp",
            "0.0",
            "--seed",
            str(SEED),
        ]

    return build


def _set_scale(url: str, scale: float) -> None:
    _post(f"{url}/lora-adapters", [{"id": 0, "scale": scale}])


def _margin_complete(
    url: str, spec: Spec, cache_prompt: bool, lora: list[dict[str, Any]] | None = None
) -> Completion:
    payload = greedy_params(cache_prompt=cache_prompt, n_predict=N_PREDICT, id_slot=0)
    payload["seed"] = SEED
    payload["prompt"] = list(spec.prompt_ids)
    if lora is not None:
        payload["lora"] = lora
    return parse_completion(_post(f"{url}/completion", payload))


def _margin_sequence(spec: Spec, log: Path) -> tuple[dict[str, Completion], list[str]]:
    out: dict[str, Completion] = {}
    with (
        tempfile.TemporaryDirectory(prefix="sbv-repro13-") as tmp,
        Server(_argv(spec, Path(tmp)), log, startup_timeout_s=120, stop_timeout_s=10) as srv,
    ):
        url = f"http://127.0.0.1:{srv.port}"
        _set_scale(url, 0.0)
        out["1a_scale0_nocache"] = _margin_complete(url, spec, False)
        _set_scale(url, 1.0)
        out["1b_scale1_nocache"] = _margin_complete(url, spec, False)
        _set_scale(url, 0.0)
        out["2_scale0_cache"] = _margin_complete(url, spec, True)
        _set_scale(url, 1.0)
        out["3_scale1_cache"] = _margin_complete(url, spec, True)
        out["4_scale1_cache_again"] = _margin_complete(url, spec, True)
        out["5a_request_lora_scale0"] = _margin_complete(url, spec, True, [{"id": 0, "scale": 0.0}])
        out["5b_scale1_cache"] = _margin_complete(url, spec, True)
        stripped = sorted(srv.stripped_env)
    return out, stripped


def _state_free(spec: Spec, log: Path, scale: float) -> Completion:
    with (
        tempfile.TemporaryDirectory(prefix="sbv-repro13-") as tmp,
        Server(_argv(spec, Path(tmp)), log, startup_timeout_s=120, stop_timeout_s=10) as srv,
    ):
        url = f"http://127.0.0.1:{srv.port}"
        _set_scale(url, scale)
        return _margin_complete(url, spec, False)


def _exact_complete(url: str, cache_prompt: bool, lora: object = None) -> dict[str, Any]:
    data: dict[str, Any] = {
        "prompt": PROMPT,
        "cache_prompt": cache_prompt,
        "temperature": 0.0,
        "seed": SEED,
        "n_predict": N_PREDICT,
    }
    if lora is not None:
        data["lora"] = lora
    body = _post(f"{url}/completion", data)
    return {"content": body["content"], "cache_n": body["timings"]["cache_n"]}


def _test_exact(spec: Spec, log: Path) -> dict[str, Any]:
    with (
        tempfile.TemporaryDirectory(prefix="sbv-repro13-") as tmp,
        Server(_argv(spec, Path(tmp)), log, startup_timeout_s=120, stop_timeout_s=10) as srv,
    ):
        url = f"http://127.0.0.1:{srv.port}"
        _set_scale(url, 0.0)
        zero = _exact_complete(url, False)["content"]
        _set_scale(url, 1.0)
        one = _exact_complete(url, False)["content"]
        _set_scale(url, 0.0)
        s2 = _exact_complete(url, True)
        _set_scale(url, 1.0)
        s3 = _exact_complete(url, True)
        s4 = _exact_complete(url, True)
        s5a = _exact_complete(url, True, [{"id": 0, "scale": 0.0}])
        s5b = _exact_complete(url, True)
    asserts = {
        "1_zero_ne_one": zero != one,
        "2_cache_n_0": s2["cache_n"] == 0,
        "2_content_zero": s2["content"] == zero,
        "3_cache_n_0": s3["cache_n"] == 0,
        "3_content_one": s3["content"] == one,
        "4_cache_n_gt_0": s4["cache_n"] > 0,
        "5a_cache_n_0": s5a["cache_n"] == 0,
        "5a_content_zero": s5a["content"] == zero,
        "5b_cache_n_0": s5b["cache_n"] == 0,
        "5b_content_one": s5b["content"] == one,
    }
    return {
        "expected_zero": zero,
        "expected_one": one,
        "steps": {"2": s2, "3": s3, "4": s4, "5a": s5a, "5b": s5b},
        "assertions": asserts,
        "all_pass": all(asserts.values()),
    }


def _cmp(base: Completion, state: Completion) -> dict[str, Any]:
    return compare_runs(
        base.generated_token_ids,
        (base.logprobs, base.top_logprobs),
        state.generated_token_ids,
        (state.logprobs, state.top_logprobs),
    )


def _execute(spec: Spec, art: RunArtifacts, prov: dict[str, str]) -> dict[str, Any]:
    stem = art.stateful_log.with_suffix("")
    seq, stripped = _margin_sequence(spec, art.stateful_log)
    one = _state_free(spec, art.baseline_log, 1.0)
    zero = _state_free(spec, Path(f"{stem}-baseline-scale0.log"), 0.0)
    exact = _test_exact(spec, Path(f"{stem}-test-exact.log"))
    return {
        "candidate": 13,
        "pr": 30367,
        **prov,
        "lora_sha256": sha256_file(spec.lora),
        "model": spec.model.name,
        "prompt_token_count": len(spec.prompt_ids),
        "seed": SEED,
        "n_predict": N_PREDICT,
        "stripped_env_names": stripped,
        "margin_sequence": {
            k: {"cache_n": v.cache_n, **completion_to_dict(v)} for k, v in seq.items()
        },
        "state_free": {"scale1": completion_to_dict(one), "scale0": completion_to_dict(zero)},
        # Verdict side: step 3 vs the state-free scale-1 run.
        "comparison": _cmp(one, seq["3_scale1_cache"]),
        "comparisons": {
            "control_step4_vs_state_free_scale1": _cmp(one, seq["4_scale1_cache_again"]),
            "step2_vs_state_free_scale0": _cmp(zero, seq["2_scale0_cache"]),
            "step5b_vs_state_free_scale1": _cmp(one, seq["5b_scale1_cache"]),
            "lora_effect_scale0_vs_scale1": _cmp(one, zero),
        },
        "test_exact": exact,
    }


def _tokenize(spec: Spec) -> tuple[int, ...]:
    with tempfile.TemporaryDirectory(prefix="sbv-repro13-tok-") as tmp:
        tmp_path = Path(tmp)
        with Server(_argv(spec, tmp_path), tmp_path / "tok.log", 120, 10) as srv:
            res = _post(
                f"http://127.0.0.1:{srv.port}/tokenize", {"content": PROMPT, "add_special": True}
            )
    return tuple(int(t) for t in res["tokens"])


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server-bin", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--lora", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args(argv)
    p = load_provenance(args.server_bin, args.model)
    prov = {
        "engine_commit": p.engine_commit,
        "binary_sha256": p.binary_sha256,
        "model_sha256": p.model_sha256,
    }
    cfg = settings(parallel=1, cache_ram=0, cache_prompt=True, ctx_size=2048, batch_size=1024)
    spec = Spec(args.server_bin, args.model, args.lora, cfg, ())
    spec = Spec(args.server_bin, args.model, args.lora, cfg, _tokenize(spec))

    def one_run(art: RunArtifacts) -> dict[str, Any]:
        rec = _execute(spec, art, prov)
        rec["argv_template"] = _argv(spec, Path("<slot_dir>"))(0)
        return rec

    run_fresh_trials(out_path=args.out, runs=args.runs, execute_one=one_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
