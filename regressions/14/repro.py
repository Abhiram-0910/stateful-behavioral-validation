"""Reproduce Candidate #14 (PR #5420): a repeated prompt re-decodes its last token on top of itself.

At the bad commit a fully cached prompt sets n_past = prompt length, removes the KV from n_past
on, and only then steps n_past back by one. The last prompt token is decoded again while its
old cell stays.

2024 build: requests and replies go through regressions/legacy.py. Each run, on fresh servers:
- stateful: P with cache_prompt, then the identical request again (verdict side), against
- state-free: a fresh server given P with caching off;
- healthy control: P with cache_prompt, then P + SUFFIX with cache_prompt (a prefix hit, so
  n_past stays below the prompt length), against a fresh server given P + SUFFIX, caching off.

--attempt 2 sends legacy.NEUTRAL_PENALTIES with every request. In attempt 1 the default
repetition penalty saw the prompt only with cache_prompt, so the state-free side differed.

--prompts FILE (T8 round 2, needs --attempt 2): the same sides for each prompt in FILE, with
its own suffix for the control, one record per prompt and run. The bug arm (repeated request
vs state-free) is "comparison"; the controls are "comparisons". Declared in
docs/regressions-new.md.
"""

from __future__ import annotations

import argparse
import json
import re
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from regressions.common import (
    PromptCase,
    PromptDataset,
    RunArtifacts,
    compare_runs,
    load_provenance,
    run_fresh_trials,
)
from regressions.legacy import (
    ABSENT_FLAGS,
    ABSENT_REQUEST_FIELDS,
    Interner,
    LegacyCompletion,
    legacy_argv,
    legacy_params,
    legacy_to_dict,
    parse_legacy,
)
from regressions.prompt_runs import (
    add_prompt_args,
    eligibility,
    load_prompt_args,
    run_prompt_dataset,
)
from sbv.server import Server

PROMPT = (
    "The museum of natural history opened its new hall of minerals on a cold morning in "
    "March. Visitors walked past cases of quartz, amethyst and pyrite, and a guide explained "
    "how each crystal had formed deep underground over millions of years. In the last room "
    "stood a meteorite the size of a small car, and the children were allowed to touch it."
)
SUFFIX = " After the visit, the children wrote about the meteorite. One of them wrote:"
N_PREDICT = 64
IN_CACHE_RE = re.compile(r"slot (\d+) : in cache: (\d+) tokens \| to process: (\d+) tokens")
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
# Every request a server got, in order, as {"path", "body"}; only --prompts records keep one.
Trace = list[dict[str, Any]] | None


@dataclass(frozen=True)
class Spec:
    server_bin: Path
    model: Path
    neutral_penalties: bool = False


def _post(url: str, payload: object) -> Any:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with _OPENER.open(req, timeout=600) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {url}: {body}") from exc


def _in_cache(log: Path) -> list[list[int]]:
    text = log.read_text(encoding="utf-8", errors="replace")
    return [[int(x) for x in m] for m in IN_CACHE_RE.findall(text)]


def _serve(spec: Spec, log: Path, body: Callable[[str], Any]) -> tuple[Any, list[str]]:
    log.unlink(missing_ok=True)
    with Server(legacy_argv(spec.server_bin, spec.model), log, 180, 10) as srv:
        result = body(f"http://127.0.0.1:{srv.port}")
        argv = list(srv.argv)
        stripped = sorted(srv.stripped_env)
    return result, [*argv, "# stripped env: " + ",".join(stripped)]


@dataclass(frozen=True)
class Session:
    """One arm's Interner (shared by every arm of a run, so ids compare) and request trace."""

    intern: Interner
    trace: Trace = None


def _complete(spec: Spec, url: str, prompt: str, cache: bool, sess: Session) -> LegacyCompletion:
    params = legacy_params(
        prompt, cache_prompt=cache, n_predict=N_PREDICT, neutral_penalties=spec.neutral_penalties
    )
    if sess.trace is not None:
        sess.trace.append({"path": "/completion", "body": params})
    return parse_legacy(_post(f"{url}/completion", params), sess.intern)


def _two_turn(spec: Spec, log: Path, turns: tuple[str, str], sess: Session) -> dict[str, Any]:
    def body(url: str) -> dict[str, Any]:
        t1 = _complete(spec, url, turns[0], True, sess)
        return {"turn1": t1, "turn2": _complete(spec, url, turns[1], True, sess)}

    res: dict[str, Any]
    res, argv = _serve(spec, log, body)
    return {**res, "argv": argv, "in_cache_log": _in_cache(log)}


def _state_free(spec: Spec, log: Path, prompt: str, sess: Session) -> LegacyCompletion:
    comp: LegacyCompletion
    comp, _ = _serve(spec, log, lambda url: _complete(spec, url, prompt, False, sess))
    return comp


def _cmp(base: LegacyCompletion, state: LegacyCompletion) -> dict[str, Any]:
    return compare_runs(
        base.generated_token_ids, (base.logprobs, base.top_logprobs),
        state.generated_token_ids, (state.logprobs, state.top_logprobs),
    )  # fmt: skip


def _side(res: dict[str, Any]) -> dict[str, Any]:
    return {
        "in_cache_log": res["in_cache_log"],
        "turn1": legacy_to_dict(res["turn1"]),
        "turn2": legacy_to_dict(res["turn2"]),
    }


ARMS = ("stateful", "state_free", "control", "control_state_free")


def _run_arms(
    spec: Spec,
    logs: Mapping[str, Path],
    prompt: str,
    suffix: str,
    traces: Mapping[str, Trace] | None = None,
) -> dict[str, Any]:
    """Each arm on its own fresh server, in this order. One Interner, so ids compare."""
    intern = Interner()
    sess = {arm: Session(intern, (traces or {}).get(arm)) for arm in ARMS}
    return {
        "stateful": _two_turn(spec, logs["stateful"], (prompt, prompt), sess["stateful"]),
        "state_free": _state_free(spec, logs["state_free"], prompt, sess["state_free"]),
        "control": _two_turn(spec, logs["control"], (prompt, prompt + suffix), sess["control"]),
        "control_state_free": _state_free(
            spec, logs["control_state_free"], prompt + suffix, sess["control_state_free"]
        ),
    }


def _arm_fields(arms: Mapping[str, Any]) -> dict[str, Any]:
    """Both sides of every comparison, then the comparisons: bug arm first, then controls."""
    st, base = arms["stateful"], arms["state_free"]
    ctrl, ctrl_base = arms["control"], arms["control_state_free"]
    return {
        "stateful": _side(st), "state_free": legacy_to_dict(base),
        "control": _side(ctrl), "control_state_free": legacy_to_dict(ctrl_base),
        "comparison": _cmp(base, st["turn2"]),
        "comparisons": {
            "control_vs_state_free": _cmp(ctrl_base, ctrl["turn2"]),
            "first_request_vs_state_free": _cmp(base, st["turn1"]),
        },
    }  # fmt: skip


def _request_template(spec: Spec) -> dict[str, Any]:
    return legacy_params(
        "<prompt>", cache_prompt=True, n_predict=N_PREDICT, neutral_penalties=spec.neutral_penalties
    )


def _stop_type(comp: LegacyCompletion) -> str:
    """The 2024 reply's stop flags as one modern stop_type, for the early-EOS check."""
    flags = comp.stop_flags
    if flags["stopped_eos"]:
        return "eos"
    if flags["stopped_word"]:
        return "word"
    return "limit" if flags["stopped_limit"] else "none"


def _execute(spec: Spec, art: RunArtifacts, prov: dict[str, str]) -> dict[str, Any]:
    stem = art.stateful_log.with_suffix("")
    logs = {
        "stateful": art.stateful_log, "state_free": art.baseline_log,
        "control": Path(f"{stem}-control.log"),
        "control_state_free": Path(f"{stem}-control-baseline.log"),
    }  # fmt: skip
    arms = _run_arms(spec, logs, PROMPT, SUFFIX)
    return {
        "candidate": 14, "pr": 5420, "attempt": 2 if spec.neutral_penalties else 1,
        **prov, "model": spec.model.name,
        "request_template": _request_template(spec),
        "argv": arms["stateful"]["argv"], "absent_flags": list(ABSENT_FLAGS),
        "absent_request_fields": list(ABSENT_REQUEST_FIELDS),
        "token_identity": "token string; interned_token_ids are not vocabulary ids",
        "seed": legacy_params("", cache_prompt=False, n_predict=0)["seed"],
        "n_predict": N_PREDICT, "prompt": PROMPT, "suffix": SUFFIX,
        **_arm_fields(arms),
    }  # fmt: skip


def _execute_case(
    spec: Spec, case: PromptCase, meta: Mapping[str, str], art: RunArtifacts, prov: dict[str, str]
) -> dict[str, Any]:
    """One --prompts record: the attempt-2 sides for one prompt and its suffix."""
    prefix = str(art.stateful_log).removesuffix("-stateful.log")
    logs = {
        "stateful": art.stateful_log, "state_free": art.baseline_log,
        "control": Path(f"{prefix}-control.log"),
        "control_state_free": Path(f"{prefix}-control-baseline.log"),
    }  # fmt: skip
    prompt, suffix = case.fields["prompt"], case.fields["suffix"]
    traces: dict[str, list[dict[str, Any]]] = {arm: [] for arm in ARMS}
    arms = _run_arms(spec, logs, prompt, suffix, traces)
    base, turn2 = arms["state_free"], arms["stateful"]["turn2"]
    # Eligibility covers the bug arm's two sides; controls are recorded but never decide D8.
    elig = eligibility(
        f"{case.prompt_id} ({art.out_json.stem})",
        [
            ("state_free", len(base.generated_token_ids), _stop_type(base)),
            ("stateful_turn2", len(turn2.generated_token_ids), _stop_type(turn2)),
        ],
        N_PREDICT,
    )
    return {
        "candidate": 14, "pr": 5420, "attempt": 2, **elig, **prov,
        "server_bin": str(spec.server_bin), "model": str(spec.model),
        "baseline_log": art.baseline_log.name, "stateful_log": art.stateful_log.name,
        "logs": {arm: path.name for arm, path in logs.items()},
        **meta, "prompt_texts": {"prompt": prompt, "suffix": suffix},
        "request_template": _request_template(spec), "requests": traces,
        "argv": arms["stateful"]["argv"], "absent_flags": list(ABSENT_FLAGS),
        "absent_request_fields": list(ABSENT_REQUEST_FIELDS),
        "token_identity": "token string; interned_token_ids are not vocabulary ids",
        "seed": legacy_params("", cache_prompt=False, n_predict=0)["seed"],
        "n_predict": N_PREDICT, **_arm_fields(arms),
    }  # fmt: skip


def _run_prompts(
    args: argparse.Namespace, dataset: PromptDataset, spec: Spec, prov: dict[str, str]
) -> None:
    run_prompt_dataset(
        out=args.out,
        runs=args.runs,
        candidate=14,
        dataset=dataset,
        execute_case=lambda case, meta, art: _execute_case(spec, case, meta, art, prov),
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server-bin", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--attempt", type=int, choices=(1, 2), default=1)
    add_prompt_args(parser)
    args = parser.parse_args(argv)
    dataset = load_prompt_args(args, required_fields=("prompt", "suffix"))
    p = load_provenance(args.server_bin, args.model)
    prov = {"engine_commit": p.engine_commit, "binary_sha256": p.binary_sha256,
            "model_sha256": p.model_sha256}  # fmt: skip
    spec = Spec(args.server_bin, args.model, neutral_penalties=args.attempt == 2)
    if dataset is not None:
        _run_prompts(args, dataset, spec, prov)
        return 0
    run_fresh_trials(
        out_path=args.out, runs=args.runs, execute_one=lambda art: _execute(spec, art, prov)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
