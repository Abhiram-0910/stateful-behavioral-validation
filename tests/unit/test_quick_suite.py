"""The quick suite (T5 part B): its two configs, every row of the gate table, and the script."""

import json
import os
import shutil
import signal
import subprocess
import sys
import tomllib
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from sbv.cases import Case, Complete
from sbv.cli import main
from sbv.config import Experiment, load_experiment
from sbv.hashing import canonical_digest
from sbv.store import work_plan
from sbv.verdict import is_fitting_prompt

ROOT = Path(__file__).resolve().parents[2]
PINNED = "1579b02545274244eb159d204218d8dfab37baf0"
OTHER = "c" * 40
STEPS = {
    "p1": ("complete", "complete"),
    "p5": ("complete", "save", "restart", "restore", "complete"),
}
Record = dict[str, Any]
Edit = Callable[[dict[str, Record]], None]


def _load(name: str) -> Experiment:
    return load_experiment(ROOT / f"configs/{name}.toml", ROOT / "scripts/models.tsv")


REF, PROBE = _load("quick-ref-cpu"), _load("quick-probe-cpu")


def _pattern(case: Case) -> str:
    return case.id.partition("-")[0]


def _turns(case: Case) -> list[Complete]:
    return [step for step in case.steps if isinstance(step, Complete)]


# The configs


def _texts(experiment: Experiment, pattern: str) -> set[tuple[tuple[str, str | None], ...]]:
    return {
        tuple((turn.text, turn.reply) for turn in _turns(case))
        for case in experiment.cases
        if _pattern(case) == pattern
    }


@pytest.mark.parametrize(("experiment", "fitting"), [(REF, True), (PROBE, False)])
def test_reference_is_48_fitting_and_candidate_48_held_out_texts_per_pattern(
    experiment: Experiment, fitting: bool
) -> None:
    halves = Counter((_pattern(case), is_fitting_prompt(case.id)) for case in experiment.cases)
    assert halves == {(pattern, fitting): 48 for pattern in STEPS}
    assert [len(_texts(experiment, pattern)) for pattern in STEPS] == [48, 48]


@pytest.mark.parametrize("pattern", STEPS)
def test_no_text_is_on_both_sides_of_a_pattern(pattern: str) -> None:
    assert not _texts(REF, pattern) & _texts(PROBE, pattern)


def test_both_sides_have_the_same_settings() -> None:
    assert (PROBE.run, PROBE.engine, PROBE.model) == (REF.run, REF.engine, REF.model)
    assert PROBE.configs == REF.configs


def test_settings_are_round_4s_with_flash_attention_off_and_16_tokens() -> None:
    round_4 = _load("t4-statecal4-p1-cpu")
    assert [config.server for config in REF.configs] == [round_4.configs[0].server]
    assert REF.configs[0].server.flash_attn == "off"
    assert replace(round_4.run, n_predict=16) == REF.run
    assert (REF.engine, REF.model) == (round_4.engine, round_4.model)
    assert REF.engine.commit == PINNED


def test_each_case_judges_turn_1_after_a_scripted_reply() -> None:
    for case in (*REF.cases, *PROBE.cases):
        assert tuple(step.do for step in case.steps) == STEPS[_pattern(case)]
        first, judged = _turns(case)
        assert first.reply
        assert judged.n_predict is None
        assert judged.expect == (("prompt_cache",) if _pattern(case) == "p1" else ("restore",))


# The gate, on synthetic records that `sbv verdict` judges


def _turn(index: int, prompt: int, *, replayed: bool = False, diverges: bool = False) -> Record:
    tokens = [10, 21 if diverges else 20, *range(30, 44)]
    return {
        "index": index,
        "request": {"n_predict": 16 if index else 8},
        "prompt_token_ids": [prompt, index],
        "generated_token_ids": tokens,
        "logprobs": [-0.75 if replayed else -0.5] * 16,
        "top_logprobs": [
            [{"id": t, "logprob": -0.5}, {"id": 99, "logprob": -0.75}] for t in tokens
        ],
        "stop_type": "limit",
        "not_exercised": False,
    }


def _records(experiment: Experiment, divergent: dict[str, int]) -> dict[str, Record]:
    """Healthy records. The first `divergent` texts of each pattern diverge."""
    seen: Counter[str] = Counter()
    records: dict[str, Record] = {}
    for prompt, case in enumerate(experiment.cases):
        pattern = _pattern(case)
        diverges = seen[pattern] < divergent[pattern]
        seen[pattern] += 1
        key = f"{experiment.configs[0].id}:{case.id}:0"
        shared = {
            "config_id": experiment.configs[0].id,
            "case_id": case.id,
            "repeat": 0,
            "status": "ok",
            "error": None,
        }
        replay = f"{key}:replay-1"
        records[key] = {
            **shared,
            "key": key,
            "kind": "stateful",
            "turns": [_turn(0, prompt), _turn(1, prompt)],
            "replays": [replay],
        }
        records[replay] = {
            **shared,
            "key": replay,
            "kind": "replay",
            "turns": [_turn(1, prompt, replayed=True, diverges=diverges)],
            "replay_of": {"key": key, "turn_index": 1},
        }
    return records


def _write_run(
    path: Path, experiment: Experiment, commit: str, divergent: dict[str, int], edit: Edit | None
) -> Path:
    records = _records(experiment, divergent)
    if edit:
        edit(records)
    plan = list(work_plan(experiment))
    manifest = {
        "plan": plan,
        "config_toml": experiment.text,
        "build": {"build_info": {"commit": commit, "backend": "cpu"}},
        "model": {"sha256": experiment.model.sha256},
        "machine": {"cpu_model": "synthetic"},
        "machine_fingerprint": "synthetic",
    }
    path.mkdir()
    (path / "manifest.json").write_text(json.dumps(manifest))
    with (path / "records.jsonl").open("w") as file:
        for index, key in enumerate(key for key in plan if key in records):
            body = {**records[key], "seq": index}
            file.write(json.dumps({**body, "digest": canonical_digest(body)}) + "\n")
    return path


@pytest.fixture(autouse=True)
def restore_signals() -> Iterator[None]:
    saved = {number: signal.getsignal(number) for number in (signal.SIGINT, signal.SIGTERM)}
    yield
    for number, handler in saved.items():
        signal.signal(number, handler)


def _judge(
    tmp_path: Path,
    *,
    reference: int = 10,
    candidate: dict[str, int] | None = None,
    edit: Edit | None = None,
    edit_reference: Edit | None = None,
) -> tuple[Path, Path]:
    """Both runs, judged by sbv. By default 10 of 48 texts diverge on each side."""
    both = dict.fromkeys(STEPS, reference)
    ref = _write_run(tmp_path / "ref", REF, PINNED, both, edit_reference)
    probe = _write_run(tmp_path / "probe", PROBE, OTHER, {**both, **(candidate or {})}, edit)
    assert main(["verdict", str(probe), "--reference-engine", str(ref)]) == 0
    return probe, ref


def _gate(probe: Path, ref: Path) -> tuple[int, str]:
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts/quick_gate.py"), str(probe), str(ref)],
        capture_output=True,
        text=True,
        check=False,
    )
    return result.returncode, result.stdout + result.stderr


def _rows(probe: Path) -> list[Record]:
    return [json.loads(line) for line in (probe / "verdicts.jsonl").read_text().splitlines()]


def test_sbv_makes_one_group_of_48_texts_per_pattern(tmp_path: Path) -> None:
    probe, ref = _judge(tmp_path)
    rows = _rows(probe)
    groups = Counter(
        (r["probe"], r["kind"], r["turn_index"], r["n_predict"], tuple(r["step_pattern"]))
        for r in rows
    )
    assert groups == {
        ("P1", "replay", 1, 16, STEPS["p1"]): 48,
        ("P5", "replay", 1, 16, STEPS["p5"]): 48,
    }
    assert {r["calibration_rate_prompts"] for r in rows} == {48}
    assert {r["calibration_engine_commit"] for r in rows} == {PINNED}
    code, output = _gate(probe, ref)
    assert (code, output.splitlines()[-1]) == (0, "PASS")
    assert "candidate 10/48, reference 10/48" in output
    assert "threshold 0.005" in output


# Fisher's exact test, one-sided, 48 against 48: 23 against 10 gives p = 0.0043, 22 gives 0.0076.
@pytest.mark.parametrize(("divergent", "expected"), [(22, 0), (23, 1)])
@pytest.mark.parametrize("pattern", STEPS)
def test_rate_test_fails_one_pattern_from_the_smallest_firing_count(
    tmp_path: Path, pattern: str, divergent: int, expected: int
) -> None:
    code, output = _gate(*_judge(tmp_path, candidate={pattern: divergent}))
    assert code == expected, output
    assert output.count("smallest candidate count that fires: 23") == 2


def _first(records: dict[str, Record], *, replay: bool = False, pattern: str = "p1") -> Record:
    kind = "replay" if replay else "stateful"
    return next(
        r for r in records.values() if r["kind"] == kind and r["case_id"].startswith(pattern)
    )


def _non_finite(records: dict[str, Record]) -> None:
    turn = _first(records)["turns"][1]
    turn["logprobs"][0], turn["non_finite_indexes"] = None, [0]


def _run_error(records: dict[str, Record]) -> None:
    _first(records).update(status="error", error={"type": "ServerError"}, turns=[])


def _early_eos(records: dict[str, Record]) -> None:
    turn = _first(records)["turns"][1]
    for field in ("generated_token_ids", "logprobs", "top_logprobs"):
        turn[field] = turn[field][:5]
    turn["stop_type"] = "eos"


def _input_mismatch(records: dict[str, Record]) -> None:
    _first(records)["turns"][1]["prompt_token_ids"] = [-1]


def _not_exercised(records: dict[str, Record]) -> None:
    _first(records, pattern="p5")["turns"][1]["not_exercised"] = True


def _outside_band(records: dict[str, Record]) -> None:
    _first(records, pattern="p5")["turns"][1]["logprobs"][0] = -9.0


def _unattributed(records: dict[str, Record]) -> None:
    _not_exercised(records)
    _outside_band(records)


def _stopped(records: dict[str, Record]) -> None:
    del records[list(records)[-1]]


def test_non_finite_pair_fails_even_if_the_run_is_incomplete(tmp_path: Path) -> None:
    def edit(records: dict[str, Record]) -> None:
        _non_finite(records)
        _not_exercised(records)

    code, output = _gate(*_judge(tmp_path, edit=edit))
    assert code == 1
    assert "is non-finite" in output
    assert "did not exercise" in output


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (_run_error, "is a run error (error)"),
        (_early_eos, "is ERROR (early_eos)"),
        (_input_mismatch, "is INPUT_MISMATCH"),
        (_unattributed, "is UNATTRIBUTED"),
        (_not_exercised, "turn 1 did not exercise its state"),
        (_stopped, "candidate: 191 of 192 planned records"),
    ],
)
def test_candidate_problem_is_incomplete(tmp_path: Path, edit: Edit, message: str) -> None:
    code, output = _gate(*_judge(tmp_path, edit=edit))
    assert (code, output.splitlines()[-1]) == (2, "INCOMPLETE"), output
    assert message in output


def test_unstable_pair_is_incomplete(tmp_path: Path) -> None:
    # Edited after the verdict: the suite runs each text once, so sbv has no repeat to disagree.
    # One text fewer is eligible, so the stored p-values no longer apply.
    probe, ref = _judge(tmp_path)
    rows = _rows(probe)
    rows[0].update(outcome="UNSTABLE", reason="repeat_disagrees", p_value=None)
    for row in rows:
        row["p_value"] = None
    (probe / "verdicts.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    code, output = _gate(probe, ref)
    assert code == 2
    assert "is UNSTABLE (repeat_disagrees)" in output


@pytest.mark.parametrize(
    ("edit", "message"),
    [(_run_error, "is a run error"), (_not_exercised, "did not exercise its state")],
)
def test_reference_problem_is_incomplete(tmp_path: Path, edit: Edit, message: str) -> None:
    code, output = _gate(*_judge(tmp_path, edit_reference=edit))
    assert code == 2
    assert f"incomplete: reference: {REF.configs[0].id}:p" in output
    assert message in output


@pytest.mark.parametrize(("reference", "expected"), [(40, 0), (41, 2)])
def test_no_power_above_40_of_48_divergent_reference_texts(
    tmp_path: Path, reference: int, expected: int
) -> None:
    code, output = _gate(*_judge(tmp_path, reference=reference))
    assert code == expected, output
    assert output.count("has NO POWER") == (2 if expected else 0)


def test_pair_outside_a_band_is_printed_and_passes(tmp_path: Path) -> None:
    code, output = _gate(*_judge(tmp_path, edit=_outside_band))
    assert (code, output.splitlines()[-1]) == (0, "PASS"), output
    assert "is outside a band, which does not fail the gate" in output


def test_missing_verdicts_and_altered_counts_are_never_a_pass_or_a_fail(tmp_path: Path) -> None:
    probe, ref = _judge(tmp_path)
    rows = _rows(probe)
    for row in rows:
        row["t_star"] = 1
    (probe / "verdicts.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    code, output = _gate(probe, ref)
    assert code == 2
    assert "does not give the stored p-value" in output
    (probe / "verdicts.jsonl").unlink()
    assert _gate(probe, ref)[0] == 2


# The script, with a stand-in for `uv` that records each command and starts nothing

STUB = """#!/usr/bin/env bash
echo "$*" >>"$UV_LOG"
case "$2 $3" in
  "sbv run") exit "${RUN_EXIT:-0}" ;;
  "sbv verdict") exit "${VERDICT_EXIT:-0}" ;;
  *) exit "${GATE_EXIT:-0}" ;;
esac
"""


@pytest.fixture
def project(tmp_path: Path) -> Path:
    """A checkout with CPU builds of PINNED and OTHER."""
    for name in ("scripts/quick_suite.sh", "configs/quick-ref-cpu.toml"):
        (tmp_path / name).parent.mkdir(exist_ok=True)
        shutil.copy(ROOT / name, tmp_path / name)
    shutil.copy(ROOT / "configs/quick-probe-cpu.toml", tmp_path / "configs")
    builds = [tmp_path / f"engines/{c[:12]}/cpu/bin/llama-server" for c in (PINNED, OTHER)]
    for path in (*builds, tmp_path / "bin/uv"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(STUB)
        path.chmod(0o755)
    return tmp_path


def _suite(project: Path, *args: str, **env: str) -> subprocess.CompletedProcess[str]:
    path = f"{project / 'bin'}:{os.environ['PATH']}"
    return subprocess.run(
        [str(project / "scripts/quick_suite.sh"), *args],
        cwd=project,
        env={**os.environ, "PATH": path, "UV_LOG": str(project / "uv.log"), **env},
        capture_output=True,
        text=True,
        check=False,
    )


def _commands(project: Path) -> list[str]:
    log = project / "uv.log"
    return log.read_text().splitlines() if log.exists() else []


def test_script_runs_both_engines_then_the_verdict_and_the_gate(project: Path) -> None:
    result = _suite(project, "out", OTHER)
    assert result.returncode == 0, result.stderr
    out = project / "out"
    assert _commands(project) == [
        f"run sbv run {out}/quick-ref-cpu.toml --out {out}/ref",
        f"run sbv run {out}/quick-probe-cpu.toml --out {out}/probe",
        f"run sbv verdict {out}/probe --reference-engine {out}/ref",
        f"run python scripts/quick_gate.py {out}/probe {out}/ref",
    ]
    for role, commit in (("ref", PINNED), ("probe", OTHER)):
        written = tomllib.loads((out / f"quick-{role}-cpu.toml").read_text())
        source = tomllib.loads((ROOT / f"configs/quick-{role}-cpu.toml").read_text())
        source["engine"]["commit"] = commit
        assert written == source


def test_script_takes_a_reference_commit(project: Path) -> None:
    assert _suite(project, "out", PINNED, OTHER).returncode == 0
    written = tomllib.loads((project / "out/quick-ref-cpu.toml").read_text())
    assert written["engine"]["commit"] == OTHER


@pytest.mark.parametrize(
    ("env", "expected", "commands"),
    [
        ({"GATE_EXIT": "1"}, 1, 4),
        ({"GATE_EXIT": "2"}, 2, 4),
        # A run with error records is still judged, because a FAIL outranks them.
        ({"RUN_EXIT": "1", "GATE_EXIT": "2"}, 2, 4),
        ({"RUN_EXIT": "2"}, 2, 1),
        ({"VERDICT_EXIT": "1"}, 2, 3),
    ],
)
def test_script_exits_1_only_when_the_gate_fails(
    project: Path, env: dict[str, str], expected: int, commands: int
) -> None:
    result = _suite(project, "out", OTHER, **env)
    assert result.returncode == expected, result.stderr
    assert len(_commands(project)) == commands


def test_script_names_the_build_command_and_starts_nothing(project: Path) -> None:
    missing = "d" * 40
    result = _suite(project, "out", missing)
    assert result.returncode == 2
    assert f"scripts/build_at_commit.sh {missing} cpu" in result.stderr
    assert _suite(project, "out", "v1.1.1").returncode == 2
    assert _suite(project, "out").returncode == 2
    assert _commands(project) == []
    assert not (project / "out").exists()
