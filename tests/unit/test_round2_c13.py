"""T8 round 2 for #13: records -> to_pairs -> sbv verdict and --heldout, and the runner.

Synthetic data only: the #13 repro runs against an in-process fake server (no llama-server,
network, model or tokenizer), so the records and their request traces have exactly the shape
the real repro writes. The runner test stubs uv, build_at_commit.sh and download_models.sh.
"""

from __future__ import annotations

import importlib
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

import pytest

from sbv.cli import main as sbv_main
from sbv.client import Completion

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from regressions.common import Provenance  # noqa: E402
from regressions.to_pairs import ConvertOptions, _extract_c13, convert_input  # noqa: E402

m13: Any = importlib.import_module("regressions.13.repro")

FILE13 = _REPO_ROOT / "regressions/13/calib_prompts.jsonl"
FIXED = "58a4a6b49ccc5a8915da562e8f384760c817d8d9"
BUGGY = "5a4afd80779ba51166b59986e61a0bfbb9e1a4c6"
STORIES_SHA = "1240dfc1957df9f3550dd6c1d9e64b466fc2f452d8bc34bd4e45e1a1e2ca6055"
BUG_ARM = "step2_vs_state_free_scale0"
CTRL_ARM = "control_scale0_vs_state_free_scale0"


def _ids(text: str) -> tuple[int, ...]:
    """The fake /tokenize: a BOS, then one id per character of the first 12."""
    return (1, *(ord(c) % 90 + 2 for c in text[:12]))


@dataclass
class _Scenario:
    """How the fake server answers. `buggy` reuses KV filled at another LoRA scale."""

    buggy: bool = False
    early_eos_step2: set[tuple[int, ...]] = field(default_factory=set)
    non_finite_step2: set[tuple[int, ...]] = field(default_factory=set)


@dataclass
class _ServerState:
    kind: str
    scale: float = 0.0
    cache_scale: float | None = None
    completions: int = 0


class _Fake:
    def __init__(self, scenario: _Scenario) -> None:
        self.scenario = scenario
        self.current: _ServerState | None = None

    def server(self, argv: Callable[[int], list[str]], log: Path, *_a: Any, **_k: Any) -> Any:
        fake = self
        name = log.name
        kind = "margin" if name.endswith("-stateful.log") else name

        class _Srv:
            port = 1
            stripped_env: ClassVar[set[str]] = set()

            def __enter__(self) -> _Srv:
                argv(self.port)
                fake.current = _ServerState(kind)
                return self

            def __exit__(self, *_exc: object) -> None:
                fake.current = None

        return _Srv()

    def post(self, url: str, payload: Any, timeout_s: float = 300.0) -> Any:
        state = self.current
        assert state is not None
        if url.endswith("/tokenize"):
            return {"tokens": list(_ids(payload["content"]))}
        if url.endswith("/lora-adapters"):
            state.scale = float(payload[0]["scale"])
            return {"success": True}
        return {"_completion": self._complete(state, payload)}

    def _complete(self, state: _ServerState, payload: dict[str, Any]) -> Completion:
        prompt = tuple(payload["prompt"])
        scale = state.scale
        stale = (
            self.scenario.buggy
            and payload["cache_prompt"]
            and state.cache_scale is not None
            and state.cache_scale != scale
        )
        is_step2 = state.kind == "margin" and state.completions == 2
        state.cache_scale = scale
        state.completions += 1
        n = int(payload["n_predict"])
        base = sum(prompt) % 50 + 100 * int(scale) + (37 if stale else 0)
        tokens = [base + i for i in range(n)]
        logprobs: list[float | None] = [-0.1] * n
        non_finite: tuple[int, ...] = ()
        stop = "limit"
        if is_step2 and prompt in self.scenario.early_eos_step2:
            tokens, logprobs, stop = tokens[:2], logprobs[:2], "eos"
        if is_step2 and prompt in self.scenario.non_finite_step2:
            logprobs[1] = None
            non_finite = (1,)
        tops = tuple(
            ({"id": t, "logprob": lp}, {"id": t + 1000, "logprob": -2.0})
            for t, lp in zip(tokens, logprobs, strict=True)
        )
        return Completion(
            tuple(tokens),
            "x",
            tuple(logprobs),
            tops,
            "exact",
            (),
            (),
            non_finite,
            stop,
            False,
            len(prompt),
            0,
            len(prompt) - 1 if payload["cache_prompt"] else 0,
            1,
        )


def _run13(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    side: str,
    scenario: _Scenario,
    *extra: str,
) -> Path:
    """Run the real #13 --prompts mode on the fake server; return its index JSON."""
    fake = _Fake(scenario)
    commit = BUGGY if scenario.buggy else FIXED
    monkeypatch.setattr(m13, "Server", fake.server)
    monkeypatch.setattr(m13, "_post", fake.post)
    monkeypatch.setattr(m13, "parse_completion", lambda reply: reply["_completion"])
    monkeypatch.setattr(
        m13, "load_provenance", lambda *_: Provenance(commit, "b" * 64, STORIES_SHA)
    )
    lora = tmp_path / "moe_shakespeare15M.gguf"
    lora.write_bytes(b"lora")
    out = tmp_path / f"repro-13-attempt2-{side}" / f"{side}.json"
    argv = ["--server-bin", "bin", "--model", "models/stories15M_MOE-F16.gguf"]
    argv += ["--lora", str(lora), "--out", str(out), "--runs", "1", "--attempt", "2"]
    assert m13.main([*argv, "--prompts", str(FILE13), *extra]) == 0
    return out


def _records(index: Path) -> list[tuple[Path, dict[str, Any]]]:
    data = json.loads(index.read_text(encoding="utf-8"))
    paths = [index.parent / e["out"] for e in data["entries"]]
    return [(p, json.loads(p.read_text(encoding="utf-8"))) for p in paths]


def _convert(index: Path, out: Path, side: str) -> dict[str, dict[str, Any]]:
    opts = ConvertOptions(variant="attempt2", side=side)
    return {rs["arm"]: rs for rs in convert_input(index, out, opts)["runstores"]}


def _verdicts(buggy_rs: Path, calib_rs: Path) -> dict[str, dict[str, Any]]:
    """sbv verdict rows by case id (key_a is config_id:case_id:repeat)."""
    assert sbv_main(["verdict", str(buggy_rs), "--reference-engine", str(calib_rs)]) == 0
    lines = (buggy_rs / "verdicts.jsonl").read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines if line.strip()]
    return {row["key_a"].split(":")[1]: row for row in rows}


def test_extractor_takes_both_arms_from_the_recorded_traces(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    index = _run13(monkeypatch, tmp_path, "fixed", _Scenario(), "--limit", "1")
    _, rec = _records(index)[0]
    arms = {a.arm: a for a in _extract_c13(rec)}
    assert list(arms) == [BUG_ARM, CTRL_ARM]

    trace = rec["requests"]
    completions = [e["body"] for e in trace["margin_sequence"] if e["path"] == "/completion"]
    sf_body = next(e["body"] for e in trace["state_free_scale0"] if e["path"] == "/completion")
    ctrl_body = [e["body"] for e in trace["control_scale0"] if e["path"] == "/completion"][1]
    bug, ctrl = arms[BUG_ARM], arms[CTRL_ARM]
    without_prompt = {k: v for k, v in completions[2].items() if k != "prompt"}
    assert bug.stateful.label == "step2_scale0_cache"
    assert bug.stateful.request == without_prompt
    assert bug.stateful.request["cache_prompt"] is True
    assert bug.replay.label == ctrl.replay.label == "state_free_scale0"
    assert bug.replay.request == {k: v for k, v in sf_body.items() if k != "prompt"}
    assert ctrl.stateful.label == "control_scale0"
    assert ctrl.stateful.request == {k: v for k, v in ctrl_body.items() if k != "prompt"}
    for arm in (bug, ctrl):
        assert arm.stateful.prompt_tokens == rec["prompt_token_ids"]
        assert arm.replay.prompt_tokens == rec["prompt_token_ids"]
        assert (arm.seed, arm.n_probs, arm.missing_evidence) == (42, 5, ())
        assert arm.stateful.alignment == "exact"
        assert arm.stateful.null_indexes == () and arm.stateful.ambiguous_indexes == ()
        assert arm.server.parallel == 1 and arm.server.cache_ram == 0
        assert arm.server.cache_prompt is True
        assert (arm.server.ctx_size, arm.server.batch_size) == (2048, 1024)
        assert any("LoRA scale changes" in note for note in arm.normalizations)
        assert any(rec["lora_sha256"] in note for note in arm.normalizations)
    assert [s["text"] for s in bug.steps_toml] == [
        "1a_scale0_nocache",
        "1b_scale1_nocache",
        "2_scale0_cache",
    ]
    assert bug.turn_index == 2
    assert [s["text"] for s in ctrl.steps_toml] == [
        "control_scale0_nocache",
        "control_scale0_cache",
    ]
    assert ctrl.turn_index == 1

    metas = _convert(index, tmp_path / "pairs", "fixed")
    assert set(metas) == {BUG_ARM, CTRL_ARM}
    for meta in metas.values():
        assert meta["skipped_non_replay_comparisons"] == ["lora_effect_scale0_vs_scale1"]
        assert meta["skipped_unplanned_comparisons"] == [
            "control_step4_vs_state_free_scale1",
            "step3_vs_state_free_scale1",
            "step5b_vs_state_free_scale1",
        ]


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda r: r["requests"]["margin_sequence"][5]["body"].update(cache_prompt=False), "cache"),
        (
            lambda r: r["requests"]["margin_sequence"][4].update(body=[{"id": 0, "scale": 1}]),
            "scale",
        ),
        (lambda r: r["requests"]["control_scale0"][2]["body"].update(prompt=[9]), "prompt"),
        (lambda r: r.update(attempt=1), "attempt-2"),
        (lambda r: r["comparisons"].pop("step3_vs_state_free_scale1"), "comparisons"),
    ],
)
def test_extractor_rejects_a_record_that_is_not_the_declared_arms(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    mutate: Callable[[dict[str, Any]], None],
    message: str,
) -> None:
    index = _run13(monkeypatch, tmp_path, "fixed", _Scenario(), "--limit", "1")
    _, rec = _records(index)[0]
    mutate(rec)
    with pytest.raises(ValueError, match=message):
        _extract_c13(rec)


def test_missing_alignment_seed_n_probs_are_missing_evidence_per_arm(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    index = _run13(monkeypatch, tmp_path, "buggy", _Scenario(buggy=True), "--limit", "4")
    recs = _records(index)
    # 0: step 2 lost alignment. 1: step 2's request lost seed. 2: control lost n_probs.
    del recs[0][1]["margin_sequence"]["2_scale0_cache"]["alignment"]
    del recs[1][1]["requests"]["margin_sequence"][5]["body"]["seed"]
    del recs[2][1]["requests"]["control_scale0"][2]["body"]["n_probs"]
    for path, rec in recs[:3]:
        path.write_text(json.dumps(rec), encoding="utf-8")
    ids = [rec["prompt_id"] for _, rec in recs]

    metas = _convert(index, tmp_path / "pairs", "buggy")
    bug, ctrl = metas[BUG_ARM], metas[CTRL_ARM]
    bug_missing = {m["case_id"]: m["missing_fields"] for m in bug["missing_evidence_pairs"]}
    ctrl_missing = {m["case_id"]: m["missing_fields"] for m in ctrl["missing_evidence_pairs"]}
    assert bug_missing == {f"p13-{ids[0]}": ["alignment"], f"p13-{ids[1]}": ["seed"]}
    assert ctrl_missing == {f"p13-{ids[2]}": ["n_probs"]}
    assert (bug["pair_count"], ctrl["pair_count"]) == (2, 3)
    rows = (tmp_path / "pairs" / bug["dir"] / "records.jsonl").read_text().splitlines()
    assert {json.loads(r)["case_id"] for r in rows} == {f"p13-{ids[2]}", f"p13-{ids[3]}"}


_INDEX_FIELDS = ("null_indexes", "ambiguous_indexes", "non_finite_indexes")
_COMPLETION_OF: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
    "step2": lambda r: r["margin_sequence"]["2_scale0_cache"],
    "control": lambda r: r["control_scale0"],
    "state_free": lambda r: r["state_free"]["scale0"],
}
# state_free.scale0 is the replay side of both arms, so a gap there excludes both.
_EXCLUDED_ARMS = {"step2": {BUG_ARM}, "control": {CTRL_ARM}, "state_free": {BUG_ARM, CTRL_ARM}}


@pytest.mark.parametrize("gap", ["absent", "null"])
@pytest.mark.parametrize("side", list(_COMPLETION_OF))
@pytest.mark.parametrize("field_name", _INDEX_FIELDS)
def test_a_missing_index_list_is_missing_evidence_for_the_arms_using_that_side(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, field_name: str, side: str, gap: str
) -> None:
    index = _run13(monkeypatch, tmp_path, "buggy", _Scenario(buggy=True), "--limit", "2")
    recs = _records(index)
    comp = _COMPLETION_OF[side](recs[0][1])
    if gap == "absent":
        del comp[field_name]
    else:
        comp[field_name] = None
    # Record 1 keeps all three lists, set explicitly empty on every side: that is valid.
    for completion_of in _COMPLETION_OF.values():
        for name in _INDEX_FIELDS:
            completion_of(recs[1][1])[name] = []
    for path, rec in recs:
        path.write_text(json.dumps(rec), encoding="utf-8")
    ids = [f"p13-{rec['prompt_id']}" for _, rec in recs]

    metas = _convert(index, tmp_path / "pairs", "buggy")
    assert set(metas) == {BUG_ARM, CTRL_ARM}
    for arm, meta in metas.items():
        missing = {m["case_id"]: m["missing_fields"] for m in meta["missing_evidence_pairs"]}
        rows = (tmp_path / "pairs" / meta["dir"] / "records.jsonl").read_text().splitlines()
        case_ids = {json.loads(r)["case_id"] for r in rows}
        if arm in _EXCLUDED_ARMS[side]:
            assert missing == {ids[0]: [field_name]}
            assert (meta["pair_count"], case_ids) == (1, {ids[1]})
        else:
            assert missing == {}
            assert (meta["pair_count"], case_ids) == (2, set(ids))


def test_empty_index_lists_on_every_side_are_not_missing_evidence(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    index = _run13(monkeypatch, tmp_path, "fixed", _Scenario(), "--limit", "1")
    _, rec = _records(index)[0]
    for completion_of in _COMPLETION_OF.values():
        for name in _INDEX_FIELDS:
            completion_of(rec)[name] = []
    assert [arm.missing_evidence for arm in _extract_c13(rec)] == [(), ()]


def _fixed_calibration(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Path]:
    index = _run13(monkeypatch, tmp_path, "fixed", _Scenario())
    metas = _convert(index, tmp_path / "pairs-fixed", "fixed")
    for meta in metas.values():
        assert (meta["pair_count"], meta["eligible_count"]) == (48, 48)
    return {arm: tmp_path / "pairs-fixed" / meta["dir"] for arm, meta in metas.items()}


def _held_out_prompt(n: int) -> tuple[str, tuple[int, ...]]:
    rows = [json.loads(line) for line in FILE13.read_text(encoding="utf-8").splitlines()]
    row = [r for r in rows if r["group"] == "held_out"][n]
    return row["id"], _ids(row["prompt"])


def test_early_eos_on_step2_keeps_the_generation_and_is_excluded_as_early_eos(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calib = _fixed_calibration(monkeypatch, tmp_path)
    pid, ids = _held_out_prompt(0)
    scenario = _Scenario(buggy=True, early_eos_step2={ids})
    index = _run13(monkeypatch, tmp_path, "buggy", scenario, "--prompt-group", "held_out")
    rec = next(rec for _, rec in _records(index) if rec["prompt_id"] == pid)
    assert [s["label"] for s in rec["ineligible_sides"]] == ["step2_scale0_cache"]

    metas = _convert(index, tmp_path / "pairs-buggy", "buggy")
    bug = metas[BUG_ARM]
    assert bug["ineligible_count"] == 1
    assert bug["ineligible_pairs"][0]["stateful_error"]["type"] == "early_eos"
    assert metas[CTRL_ARM]["ineligible_count"] == 0
    rows = [
        json.loads(line)
        for line in (tmp_path / "pairs-buggy" / bug["dir"] / "records.jsonl")
        .read_text()
        .splitlines()
    ]
    stateful = next(r for r in rows if r["kind"] == "stateful" and r["case_id"] == f"p13-{pid}")
    assert stateful["status"] == "ok" and stateful["error"] is None
    assert stateful["turns"][0]["stop_type"] == "eos"
    assert len(stateful["turns"][0]["generated_token_ids"]) == 2

    by_case = _verdicts(tmp_path / "pairs-buggy" / bug["dir"], calib[BUG_ARM])
    assert (by_case[f"p13-{pid}"]["outcome"], by_case[f"p13-{pid}"]["reason"]) == (
        "ERROR",
        "early_eos",
    )


def test_non_finite_on_step2_is_carried_through_to_the_verdict(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calib = _fixed_calibration(monkeypatch, tmp_path)
    pid, ids = _held_out_prompt(1)
    scenario = _Scenario(buggy=False, non_finite_step2={ids})
    index = _run13(monkeypatch, tmp_path, "buggy", scenario, "--prompt-group", "held_out")
    metas = _convert(index, tmp_path / "pairs-buggy", "buggy")
    rs = tmp_path / "pairs-buggy" / metas[BUG_ARM]["dir"]
    rows = [json.loads(line) for line in (rs / "records.jsonl").read_text().splitlines()]
    stateful = next(r for r in rows if r["kind"] == "stateful" and r["case_id"] == f"p13-{pid}")
    assert stateful["turns"][0]["non_finite_indexes"] == [1]
    assert stateful["turns"][0]["logprobs"][1] is None

    by_case = _verdicts(rs, calib[BUG_ARM])
    assert by_case[f"p13-{pid}"]["non_finite"] is True
    assert (by_case[f"p13-{pid}"]["outcome"], by_case[f"p13-{pid}"]["reason"]) == (
        "ANOMALOUS",
        "non_finite",
    )


def test_full_path_divergent_buggy_and_clean_fixed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    calib = _fixed_calibration(monkeypatch, tmp_path)
    index = _run13(
        monkeypatch, tmp_path, "buggy", _Scenario(buggy=True), "--prompt-group", "held_out"
    )
    metas = _convert(index, tmp_path / "pairs-buggy", "buggy")
    assert {m["pair_count"] for m in metas.values()} == {24}

    rs = tmp_path / "pairs-buggy"
    bug = list(_verdicts(rs / metas[BUG_ARM]["dir"], calib[BUG_ARM]).values())
    ctrl = list(_verdicts(rs / metas[CTRL_ARM]["dir"], calib[CTRL_ARM]).values())
    assert len(bug) == len(ctrl) == 24
    assert {v["outcome"] for v in bug} == {"ANOMALOUS"}
    assert all(v["t_star"] == 0 for v in bug)
    assert {v["outcome"] for v in ctrl} == {"CONSISTENT"}
    assert all(v["t_star"] is None for v in ctrl)

    capsys.readouterr()
    heldout = ["verdict", "--heldout", str(calib[BUG_ARM]), "--heldout", str(calib[CTRL_ARM])]
    assert sbv_main(heldout) == 0
    held = capsys.readouterr().out
    run_lines = [line for line in held.splitlines() if line.startswith("run ")]
    assert [line.split(" ", 2)[2] for line in run_lines] == [
        "0/24 (0.00%, 95% upper 11.7346%) target <= 5% MISS"
    ] * 2
    assert "pooled 0/48 (0.00%" in held


# --- scripts/run_regressions.sh with stubbed uv, build and download -----------------------

_TINY = "models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf"
_GEMMA = "models/gemma-3-1b-it-Q4_K_M.gguf"
_LORA64 = " --lora-scale 64.0 --ignore-eos"
# (buggy, fixed) commits of the six T6 candidates, as scripts/run_regressions.sh has them.
_COMMITS = {
    10: ("69f201a2051ea9b9e9b50c3cc56afd9e2ae64414", "23b0202a189c44a54625aadcb37a946dd1d6278d"),
    5: ("e5983d67043bf989e1d28e037951da559119f479", "210791069bf5460bef3c09b982ee6f0aa9967404"),
    3: ("a1de614ba37d0ee4028c82d71cbcfb47bf1c6938", "08618ff8e735141d8e4e5be28e6d6af170e4757b"),
    6: ("01612b74090df592663cfa01f661c9628f403b59", "d6fb3f6b49b27ef1c0f4cf5128e041f7e7dc03af"),
    1: ("7951f601e89494f2ed12dbd4eb52e254b8401197", "f174553e1621c6a22a64e7bfcbb58d3a5c49e6fb"),
    9: ("3574df84b776611928d9b227bf614be71fbb9849", "52975342ff6b85127ff31930d39e36725fd08809"),
}
# (candidate, variant, model, extra args) of every round-2 variant of the six.
_SIX_ROUND2 = [
    (10, "default", _TINY, ""),
    (10, "bos-prompts", _TINY, " --bos-prompts"),
    (5, "default", _TINY, ""),
    (3, "default", _TINY, ""),
    (6, "default", _TINY, ""),
    (1, "gemma3", _GEMMA, ""),
    (9, "attempt1-scale1", _TINY, ""),
    (9, "attempt2-scale64", _TINY, _LORA64),
]
# (candidate, output dir, file suffix, model, extra args) of every T6 variant, buggy then fixed.
_SIX_T6 = [
    (10, "repro-10", "", _TINY, ""),
    (10, "repro-10", "-bos", _TINY, " --bos-prompts"),
    (5, "repro-5", "", _TINY, ""),
    (3, "repro-3", "", _TINY, ""),
    (6, "repro-6", "", _TINY, ""),
    (1, "repro-1-tinyllama", "", _TINY, ""),
    (1, "repro-1-gemma3", "", _GEMMA, ""),
    (9, "repro-9-attempt1", "", _TINY, ""),
    (9, "repro-9-attempt2", "", _TINY, _LORA64),
]


def _repro_line(cand: int, commit: str, model: str, out: Path, tail: str) -> str:
    return (
        f"uv run python -m regressions.{cand}.repro --server-bin "
        f"engines/{commit[:12]}/cpu/bin/llama-server --model {model} --out {out} {tail}"
    )


def _run_runner(tmp_path: Path, *args: str, fail_download: str = "none") -> tuple[int, Path]:
    """Run a copy of the runner whose uv, build and download scripts only log their argv."""
    root = tmp_path / "root"
    (root / "scripts").mkdir(parents=True)
    shutil.copy(_REPO_ROOT / "scripts/run_regressions.sh", root / "scripts")
    shutil.copy(_REPO_ROOT / "scripts/models.tsv", root / "scripts")
    stubs = {
        root / "scripts/download_models.sh": (
            'echo "download $*" >> "$STUB_LOG"; [[ "$1" != "$STUB_FAIL_DOWNLOAD" ]] || exit 3'
        ),
        root / "scripts/build_at_commit.sh": 'echo "build $*" >> "$STUB_LOG"',
        tmp_path / "bin/uv": (
            'if [[ "$1 $2 $3" == "run python -" ]]; then shift 2; exec "$STUB_PYTHON" "$@"; fi\n'
            'echo "uv $*" >> "$STUB_LOG"'
        ),
    }
    for path, body in stubs.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"#!/usr/bin/env bash\n{body}\n", encoding="utf-8")
        path.chmod(0o755)
    log = tmp_path / "calls.log"
    log.touch()
    env = {
        **os.environ,
        "PATH": f"{tmp_path / 'bin'}{os.pathsep}{os.environ['PATH']}",
        "PYTHONPATH": os.pathsep.join([str(_REPO_ROOT / "src"), str(_REPO_ROOT)]),
        "STUB_LOG": str(log),
        "STUB_PYTHON": sys.executable,
        "STUB_FAIL_DOWNLOAD": fail_download,
    }
    proc = subprocess.run(
        ["bash", str(root / "scripts/run_regressions.sh"), *args],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    (tmp_path / "stderr.txt").write_text(proc.stderr, encoding="utf-8")
    return proc.returncode, root


def _uv_lines(tmp_path: Path) -> list[str]:
    return [line for line in (tmp_path / "calls.log").read_text().splitlines() if line[:3] == "uv "]


def test_runner_round2_13_commands_and_k2_summary(tmp_path: Path) -> None:
    code, root = _run_runner(tmp_path, "--round2", "out", "13")
    out = root / "out"
    # Exit 1 only because the stubbed repro writes no output for to_pairs to read.
    assert code == 1
    tail = "--runs 1 --prompts regressions/13/calib_prompts.jsonl --prompt-group {} --attempt 2"
    tail += " --lora models/moe_shakespeare15M.gguf"
    model = "models/stories15M_MOE-F16.gguf"
    fixed_out, buggy_out = (out / f"repro-13-attempt2/{s}.json" for s in ("fixed", "buggy"))
    assert _uv_lines(tmp_path) == [
        _repro_line(13, FIXED, model, fixed_out, tail.format("all")),
        _repro_line(13, BUGGY, model, buggy_out, tail.format("held_out")),
    ]
    calls = (tmp_path / "calls.log").read_text().splitlines()
    assert "download stories15m-moe-lora-shakespeare F16" in calls
    assert f"build {FIXED} cpu" in calls and f"build {BUGGY} cpu" in calls
    summary = (out / "round2-summary.txt").read_text()
    lines = [line for line in summary.splitlines() if line.startswith("  #13 [attempt2] ")]
    assert [line.split(" | ")[0] for line in lines] == [
        f"  #13 [attempt2] {CTRL_ARM} (CTRL)",
        f"  #13 [attempt2] {BUG_ARM} (BUG)",
    ]
    for line in lines:
        assert line.count("k=2 thresh=0.005") == 2
    entries = json.loads((out / "manifest.json").read_text())["entries"]
    assert [(e["side"], e["runs"], e["lora_file"]) for e in entries] == [
        ("fixed", 1, "moe_shakespeare15M.gguf"),
        ("buggy", 1, "moe_shakespeare15M.gguf"),
    ]


def test_runner_records_a_lora_download_failure_like_a_model_failure(tmp_path: Path) -> None:
    code, root = _run_runner(
        tmp_path, "--round2", "out", "13", fail_download="stories15m-moe-lora-shakespeare"
    )
    assert code == 1
    assert _uv_lines(tmp_path) == []
    entries = json.loads((root / "out/manifest.json").read_text())["entries"]
    assert len(entries) == 2
    for entry in entries:
        assert entry["status"] == "failed"
        assert entry["exit_code"] == 3
        assert (
            entry["error"]
            == "download_models.sh failed for stories15m-moe-lora-shakespeare F16 (exit 3)"
        )
        assert entry["lora_download_command"].endswith(
            "scripts/download_models.sh stories15m-moe-lora-shakespeare F16"
        )
        assert entry["lora_download_exit_code"] == 3
        assert entry["build_command"] is None


def test_runner_t6_mode_rejects_13(tmp_path: Path) -> None:
    code, _ = _run_runner(tmp_path, "out", "13")
    assert code == 2
    assert "candidate 13 runs only with --round2" in (tmp_path / "stderr.txt").read_text()
    assert _uv_lines(tmp_path) == []


def test_runner_round2_commands_for_the_other_six_are_unchanged(tmp_path: Path) -> None:
    _, root = _run_runner(tmp_path, "--round2", "out", "10", "5", "3", "6", "1", "9")
    out = root / "out"
    expected = []
    for cand, variant, model, extra in _SIX_ROUND2:
        buggy, fixed = _COMMITS[cand]
        prompts = f"--runs 1 --prompts regressions/{cand}/calib_prompts.jsonl --prompt-group"
        for side, commit, group in (("fixed", fixed, "all"), ("buggy", buggy, "held_out")):
            path = out / f"repro-{cand}-{variant}/{side}.json"
            expected.append(_repro_line(cand, commit, model, path, f"{prompts} {group}{extra}"))
    assert _uv_lines(tmp_path) == expected
    entries = json.loads((out / "manifest.json").read_text())["entries"]
    assert not any(key.startswith("lora_") for entry in entries for key in entry)


def test_runner_t6_commands_for_the_six_are_unchanged(tmp_path: Path) -> None:
    code, root = _run_runner(tmp_path, "out")
    assert code == 0
    out = root / "out"
    expected = [
        _repro_line(cand, commit, model, out / f"{rel}/{side}{suffix}.json", f"--runs 3{extra}")
        for cand, rel, suffix, model, extra in _SIX_T6
        for side, commit in zip(("buggy", "fixed"), _COMMITS[cand], strict=True)
    ]
    assert _uv_lines(tmp_path) == expected
