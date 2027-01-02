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

--attempt 2 (declared in docs/regressions-new.md before it was run): the verdict side is step 2
(scale 0, cache_prompt, after 1a and 1b) against the state-free scale-0 run, for each of the
three ATTEMPT2_PROMPTS. Healthy control: a fresh server kept at scale 0 (1a, then the same
request with cache_prompt). No test-exact side; upstream's own test is run separately.

--prompts FILE (T8 round 2, needs --attempt 2): the attempt-2 sides for each prompt in FILE,
one record per prompt and run, with the step-2 bug arm in "comparison" and the controls in
"comparisons". Prompt file, halves and settings are declared in docs/regressions-new.md.
"""

from __future__ import annotations

import argparse
import json
import tempfile
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from regressions.common import (
    PromptCase,
    PromptDataset,
    RunArtifacts,
    compare_runs,
    completion_to_dict,
    greedy_params,
    load_provenance,
    run_fresh_trials,
    settings,
    sha256_file,
)
from regressions.prompt_runs import (
    add_prompt_args,
    eligibility,
    load_prompt_args,
    run_prompt_dataset,
)
from sbv.client import Completion, parse_completion
from sbv.config import ServerSettings, server_argv
from sbv.server import Server

PROMPT = (
    "Look in thy glass and tell the face thou viewest, now is the time that face should form "
    "another, whose fresh repair if now thou not renewest, thou dost beguile the world, unbless "
    "some mother."
)
# Attempt 2 prompts: Sonnets 18, 73 and 116, written down before any attempt-2 run.
ATTEMPT2_PROMPTS = {
    "p1_sonnet18": (
        "Shall I compare thee to a summer's day? Thou art more lovely and more temperate: rough "
        "winds do shake the darling buds of May, and summer's lease hath all too short a date."
    ),
    "p2_sonnet73": (
        "That time of year thou mayst in me behold when yellow leaves, or none, or few, do hang "
        "upon those boughs which shake against the cold, bare ruined choirs, where late the "
        "sweet birds sang."
    ),
    "p3_sonnet116": (
        "Let me not to the marriage of true minds admit impediments. Love is not love which "
        "alters when it alteration finds, or bends with the remover to remove."
    ),
}
N_PREDICT = 16
SEED = 42
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
# Every request a server got, in order, as {"path", "body"}; only --prompts records keep one.
Trace = list[dict[str, Any]] | None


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


def _traced_post(url: str, path: str, body: Any, trace: Trace) -> Any:
    if trace is not None:
        trace.append({"path": path, "body": body})
    return _post(f"{url}{path}", body)


def _set_scale(url: str, scale: float, trace: Trace = None) -> None:
    _traced_post(url, "/lora-adapters", [{"id": 0, "scale": scale}], trace)


def _margin_complete(
    url: str,
    spec: Spec,
    cache_prompt: bool,
    lora: list[dict[str, Any]] | None = None,
    trace: Trace = None,
) -> Completion:
    payload = greedy_params(cache_prompt=cache_prompt, n_predict=N_PREDICT, id_slot=0)
    payload["seed"] = SEED
    payload["prompt"] = list(spec.prompt_ids)
    if lora is not None:
        payload["lora"] = lora
    return parse_completion(_traced_post(url, "/completion", payload, trace))


def _margin_sequence(
    spec: Spec, log: Path, trace: Trace = None
) -> tuple[dict[str, Completion], list[str]]:
    out: dict[str, Completion] = {}
    with (
        tempfile.TemporaryDirectory(prefix="sbv-repro13-") as tmp,
        Server(_argv(spec, Path(tmp)), log, startup_timeout_s=120, stop_timeout_s=10) as srv,
    ):
        url = f"http://127.0.0.1:{srv.port}"

        def step(cache: bool, lora: list[dict[str, Any]] | None = None) -> Completion:
            return _margin_complete(url, spec, cache, lora, trace)

        _set_scale(url, 0.0, trace)
        out["1a_scale0_nocache"] = step(False)
        _set_scale(url, 1.0, trace)
        out["1b_scale1_nocache"] = step(False)
        _set_scale(url, 0.0, trace)
        out["2_scale0_cache"] = step(True)
        _set_scale(url, 1.0, trace)
        out["3_scale1_cache"] = step(True)
        out["4_scale1_cache_again"] = step(True)
        out["5a_request_lora_scale0"] = step(True, [{"id": 0, "scale": 0.0}])
        out["5b_scale1_cache"] = step(True)
        stripped = sorted(srv.stripped_env)
    return out, stripped


def _state_free(spec: Spec, log: Path, scale: float, trace: Trace = None) -> Completion:
    with (
        tempfile.TemporaryDirectory(prefix="sbv-repro13-") as tmp,
        Server(_argv(spec, Path(tmp)), log, startup_timeout_s=120, stop_timeout_s=10) as srv,
    ):
        url = f"http://127.0.0.1:{srv.port}"
        _set_scale(url, scale, trace)
        return _margin_complete(url, spec, False, trace=trace)


def _control_scale0(spec: Spec, log: Path, trace: Trace = None) -> Completion:
    with (
        tempfile.TemporaryDirectory(prefix="sbv-repro13-") as tmp,
        Server(_argv(spec, Path(tmp)), log, startup_timeout_s=120, stop_timeout_s=10) as srv,
    ):
        url = f"http://127.0.0.1:{srv.port}"
        _set_scale(url, 0.0, trace)
        _margin_complete(url, spec, False, trace=trace)
        return _margin_complete(url, spec, True, trace=trace)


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


def _attempt2_arms(
    seq: dict[str, Completion], zero: Completion, one: Completion, ctrl: Completion
) -> dict[str, Any]:
    """Both sides of every attempt-2 comparison, then the comparisons themselves."""
    return {
        "margin_sequence": {
            k: {"cache_n": v.cache_n, **completion_to_dict(v)} for k, v in seq.items()
        },
        "state_free": {"scale1": completion_to_dict(one), "scale0": completion_to_dict(zero)},
        "control_scale0": {"cache_n": ctrl.cache_n, **completion_to_dict(ctrl)},
        # Verdict side (attempt 2): step 2 vs the state-free scale-0 run.
        "comparison": _cmp(zero, seq["2_scale0_cache"]),
        "comparisons": {
            "control_scale0_vs_state_free_scale0": _cmp(zero, ctrl),
            "control_step4_vs_state_free_scale1": _cmp(one, seq["4_scale1_cache_again"]),
            "step3_vs_state_free_scale1": _cmp(one, seq["3_scale1_cache"]),
            "step5b_vs_state_free_scale1": _cmp(one, seq["5b_scale1_cache"]),
            "lora_effect_scale0_vs_scale1": _cmp(one, zero),
        },
    }


def _execute_prompt2(spec: Spec, art: RunArtifacts, key: str) -> dict[str, Any]:
    stem = art.stateful_log.with_suffix("")
    seq, stripped = _margin_sequence(spec, Path(f"{stem}-{key}.log"))
    zero = _state_free(spec, Path(f"{stem}-{key}-baseline-scale0.log"), 0.0)
    one = _state_free(spec, Path(f"{stem}-{key}-baseline-scale1.log"), 1.0)
    ctrl = _control_scale0(spec, Path(f"{stem}-{key}-control-scale0.log"))
    return {
        "prompt": ATTEMPT2_PROMPTS[key],
        "prompt_token_count": len(spec.prompt_ids),
        "stripped_env_names": stripped,
        **_attempt2_arms(seq, zero, one, ctrl),
    }


def _execute_case(
    spec: Spec, case: PromptCase, meta: Mapping[str, str], art: RunArtifacts, prov: dict[str, str]
) -> dict[str, Any]:
    """One --prompts record: attempt 2's sides for one prompt, on fresh servers."""
    prefix = str(art.stateful_log).removesuffix("-stateful.log")
    logs = {
        "margin_sequence": art.stateful_log,
        "state_free_scale0": art.baseline_log,
        "state_free_scale1": Path(f"{prefix}-baseline-scale1.log"),
        "control_scale0": Path(f"{prefix}-control-scale0.log"),
    }
    trace: dict[str, list[dict[str, Any]]] = {key: [] for key in logs}
    seq, stripped = _margin_sequence(spec, logs["margin_sequence"], trace["margin_sequence"])
    zero = _state_free(spec, logs["state_free_scale0"], 0.0, trace["state_free_scale0"])
    one = _state_free(spec, logs["state_free_scale1"], 1.0, trace["state_free_scale1"])
    ctrl = _control_scale0(spec, logs["control_scale0"], trace["control_scale0"])
    step2 = seq["2_scale0_cache"]
    # Eligibility covers the bug arm's two sides; controls are recorded but never decide D8.
    elig = eligibility(
        f"{case.prompt_id} ({art.out_json.stem})",
        [
            ("state_free_scale0", len(zero.generated_token_ids), zero.stop_type),
            ("step2_scale0_cache", len(step2.generated_token_ids), step2.stop_type),
        ],
        N_PREDICT,
    )
    return {
        "candidate": 13,
        "pr": 30367,
        "attempt": 2,
        **elig,
        **prov,
        "server_bin": str(spec.server_bin),
        "model": str(spec.model),
        "lora": str(spec.lora),
        "lora_sha256": sha256_file(spec.lora),
        "seed": SEED,
        "n_predict": N_PREDICT,
        "argv_template": _argv(spec, Path("<slot_dir>"))(0),
        "baseline_log": art.baseline_log.name,
        "stateful_log": art.stateful_log.name,
        "logs": {key: path.name for key, path in logs.items()},
        **meta,
        "prompt_texts": {"prompt": case.fields["prompt"]},
        "tokenize_request": _tokenize_body(case.fields["prompt"]),
        "prompt_token_ids": list(spec.prompt_ids),
        "prompt_token_count": len(spec.prompt_ids),
        "stripped_env_names": stripped,
        "requests": trace,
        **_attempt2_arms(seq, zero, one, ctrl),
    }


def _execute2(specs: dict[str, Spec], art: RunArtifacts, prov: dict[str, str]) -> dict[str, Any]:
    per = {key: _execute_prompt2(spec, art, key) for key, spec in specs.items()}
    any_spec = next(iter(specs.values()))
    return {
        "candidate": 13,
        "pr": 30367,
        "attempt": 2,
        **prov,
        "lora_sha256": sha256_file(any_spec.lora),
        "model": any_spec.model.name,
        "seed": SEED,
        "n_predict": N_PREDICT,
        "comparison": {key: rec["comparison"] for key, rec in per.items()},
        "prompts": per,
    }


def _tokenize_body(text: str) -> dict[str, Any]:
    return {"content": text, "add_special": True}


def _tokenize(spec: Spec, text: str = PROMPT) -> tuple[int, ...]:
    with tempfile.TemporaryDirectory(prefix="sbv-repro13-tok-") as tmp:
        tmp_path = Path(tmp)
        with Server(_argv(spec, tmp_path), tmp_path / "tok.log", 120, 10) as srv:
            res = _post(f"http://127.0.0.1:{srv.port}/tokenize", _tokenize_body(text))
    return tuple(int(t) for t in res["tokens"])


def _run_prompts(
    args: argparse.Namespace, dataset: PromptDataset, spec: Spec, prov: dict[str, str]
) -> None:
    # Tokenized up front, like attempt 2, so every run of a prompt sends the same ids.
    specs = {
        case.prompt_id: replace(spec, prompt_ids=_tokenize(spec, case.fields["prompt"]))
        for case in dataset.cases
    }
    run_prompt_dataset(
        out=args.out,
        runs=args.runs,
        candidate=13,
        dataset=dataset,
        execute_case=lambda case, meta, art: _execute_case(
            specs[case.prompt_id], case, meta, art, prov
        ),
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server-bin", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--lora", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--attempt", type=int, choices=(1, 2), default=1)
    add_prompt_args(parser)
    args = parser.parse_args(argv)
    dataset = load_prompt_args(args, required_fields=("prompt",))
    p = load_provenance(args.server_bin, args.model)
    prov = {
        "engine_commit": p.engine_commit,
        "binary_sha256": p.binary_sha256,
        "model_sha256": p.model_sha256,
    }
    cfg = settings(parallel=1, cache_ram=0, cache_prompt=True, ctx_size=2048, batch_size=1024)
    spec = Spec(args.server_bin, args.model, args.lora, cfg, ())
    if dataset is not None:
        _run_prompts(args, dataset, spec, prov)
        return 0
    if args.attempt == 2:
        specs = {
            key: replace(spec, prompt_ids=_tokenize(spec, text))
            for key, text in ATTEMPT2_PROMPTS.items()
        }

        def run2(art: RunArtifacts) -> dict[str, Any]:
            rec = _execute2(specs, art, prov)
            rec["argv_template"] = _argv(spec, Path("<slot_dir>"))(0)
            return rec

        run_fresh_trials(out_path=args.out, runs=args.runs, execute_one=run2)
        return 0
    spec = Spec(args.server_bin, args.model, args.lora, cfg, _tokenize(spec))

    def one_run(art: RunArtifacts) -> dict[str, Any]:
        rec = _execute(spec, art, prov)
        rec["argv_template"] = _argv(spec, Path("<slot_dir>"))(0)
        return rec

    run_fresh_trials(out_path=args.out, runs=args.runs, execute_one=one_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
