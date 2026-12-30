"""Verdict CLI integration with schema-2 run records."""

import json
import signal
import tomllib
from collections.abc import Iterator
from hashlib import sha256
from pathlib import Path
from typing import Any

import pytest

from sbv.cli import main
from sbv.store import SCHEMA, RunStore

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
SETTINGS: dict[str, bool | int | str] = {
    "flash_attn": "off",
    "parallel": 1,
    "fit": "off",
    "kv_unified": True,
    "cache_ram": 0,
    "cache_prompt": False,
    "cache_idle_slots": False,
    "context_shift": False,
    "cache_reuse": 0,
    "checkpoint_min_step": 64,
    "swa_full": False,
    "ctx_checkpoints": 0,
    "ctx_size": 1024,
    "gpu_layers": 0,
    "device": "none",
    "threads": 2,
    "batch_size": 512,
    "ubatch_size": 512,
    "cache_type_k": "f16",
    "cache_type_v": "f16",
}
REQUEST = {
    "n_predict": 2,
    "temperature": 0.0,
    "samplers": ["temperature"],
    "seed": 42,
    "n_probs": 5,
    "cache_prompt": False,
    "id_slot": 0,
    "return_tokens": True,
}
ENGINE = {"backend": "cpu", "commit": "a" * 40}
MODEL = {"name": "tiny", "quant": "Q4_K_M", "sha256": "b" * 64}


@pytest.fixture(autouse=True)
def restore_signals() -> Iterator[None]:
    saved = {number: signal.getsignal(number) for number in (signal.SIGINT, signal.SIGTERM)}
    yield
    for number, handler in saved.items():
        signal.signal(number, handler)


def turn(
    index: int, prompt: int, *, chosen: int = 10, shift: float = 0.0, n_predict: int = 2
) -> dict[str, Any]:
    return {
        "index": index,
        "request": {**REQUEST, "n_predict": n_predict},
        "prompt_token_ids": [prompt],
        "generated_token_ids": [chosen, 12],
        "logprobs": [-0.5 - shift, -0.5],
        "top_logprobs": [[{"id": chosen, "logprob": -0.5}, {"id": 20, "logprob": -0.625}]],
        "stop_type": "limit",
        "not_exercised": False,
    }


def record(config: str, case: str, turns: list[dict[str, Any]], repeat: int = 0) -> dict[str, Any]:
    return {
        "schema": SCHEMA,
        "kind": "stateful",
        "key": f"{config}:{case}:{repeat}",
        "config_id": config,
        "case_id": case,
        "repeat": repeat,
        "status": "ok",
        "error": None,
        "seed": 42,
        "model": MODEL,
        "engine": ENGINE,
        "server_args": ["llama-server"],
        "turns": turns,
        "replays": [],
    }


def replay(source: dict[str, Any], index: int, generation: dict[str, Any]) -> dict[str, Any]:
    key = f"{source['key']}:replay-{index}"
    source["replays"].append(key)
    return {
        **source,
        "key": key,
        "kind": "replay",
        "turns": [generation],
        "replay_of": {"key": source["key"], "turn_index": index},
    }


def config_text(
    rows: list[dict[str, Any]],
    settings: dict[str, Any],
    *,
    steps: list[dict[str, Any]] | None = None,
) -> str:
    cases: dict[str, int] = {}
    for row in rows:
        cases[row["case_id"]] = max(
            cases.get(row["case_id"], 0), *(t["index"] + 1 for t in row["turns"]), 1
        )
    blocks = ["[run]", "n_predict = 2", "[server]"]
    blocks += [f"{key} = {json.dumps(value)}" for key, value in {**SETTINGS, **settings}.items()]
    for case, count in cases.items():
        blocks += ["[[cases]]", f'id = "{case}"']
        for step in steps or [{"do": "complete", "text": "example"}] * count:
            blocks.append("[[cases.steps]]")
            blocks.extend(f"{key} = {json.dumps(value)}" for key, value in step.items())
    return "\n".join(blocks)


def write_run(
    path: Path, rows: list[dict[str, Any]], settings: dict[str, Any], **fields: Any
) -> Path:
    manifest = {
        "schema": SCHEMA,
        "plan": [row["key"] for row in rows],
        "config_toml": config_text(rows, settings),
        "build": {"build_info": {**ENGINE, "cmake_args": ["-DGGML_CUDA=OFF"]}},
        "model": MODEL,
        "machine": {"cpu_model": "synthetic", "gpu_name": None, "gpu_driver_version": None},
        "machine_fingerprint": "synthetic",
        **fields,
    }
    store = RunStore.open(path, manifest)
    for row in rows:
        store.append(row)
    return path


def calibration(
    path: Path,
    field: str,
    values: list[Any],
    *,
    invalid: bool = False,
    n_predict: int = 2,
    **manifest: Any,
) -> Path:
    cases = [f"cal-{index}" for index in range(80)]
    rows = [
        record(
            f"cal{position}", case, [turn(0, -index, shift=position * 0.25, n_predict=n_predict)]
        )
        for position in range(len(values))
        for index, case in enumerate(cases)
    ]
    if invalid:
        bad = next(row for row in rows if row["config_id"] == "cal0" and fitting(row["case_id"]))
        bad["turns"][0]["logprobs"][0] = None
    return write_run(path, rows, {field: values}, **manifest)


def fitting(case: str) -> bool:
    return int(sha256(case.encode()).hexdigest()[0], 16) % 2 == 0


def state_calibration(
    path: Path,
    replay_turns: tuple[int, ...],
    settings: dict[str, Any],
    *,
    lengths: tuple[int, ...] = (2, 2, 2),
    steps: list[dict[str, Any]] | None = None,
    **manifest: Any,
) -> Path:
    rows = []
    for case in range(80):
        turns = [
            turn(index, 100 * case + index, n_predict=lengths[index])
            for index in range(max(replay_turns) + 1)
        ]
        source = record("state-cal", f"fresh-{case}", turns)
        rows.append(source)
        rows.extend(
            replay(
                source, index, turn(index, 100 * case + index, shift=0.25, n_predict=lengths[index])
            )
            for index in replay_turns
        )
    return write_run(
        path, rows, settings, config_toml=config_text(rows, settings, steps=steps), **manifest
    )


def verdicts(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in (path / "verdicts.jsonl").read_text().splitlines()]


def test_heldout_reports_a_delta_miss_without_fitting_on_the_heldout_prompt(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cases = [f"cal-{index}" for index in range(80)]
    heldout = [case for case in cases if not fitting(case)]
    rows = [
        record(
            name, case, [turn(0, index, shift=1.0 if name == "b" and case == heldout[0] else 0.0)]
        )
        for name in ("a", "b")
        for index, case in enumerate(cases)
    ]
    run = write_run(tmp_path / "cal", rows, {"cache_type_k": ["f16", "q8_0"]})
    assert main(["verdict", "--heldout", str(run)]) == 0
    output = capsys.readouterr().out
    count = f"1/{len(heldout)}"
    assert f"delta {count}" in output and "95% upper" in output
    assert "delta_mu uncalibrated" in output
    assert f"pooled {count}" in output and "target <= 5% MISS" in output
    assert not (run / "verdicts.jsonl").exists()


def test_heldout_counts_a_pair_flagged_by_both_bands_once(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cases = [f"cal-{index}" for index in range(80)]
    heldout = [case for case in cases if not fitting(case)]
    rows = []
    for config, token in (("a", 12), ("b", 13)):
        for i, case in enumerate(cases):
            flagged = config == "b" and case == heldout[0]
            token_zero = config == "b" and case == heldout[1]
            second = 12 if case in heldout[2:4] else token
            generation = turn(0, i, chosen=14 if token_zero else 10, shift=0.5 if flagged else 0.0)
            generation["generated_token_ids"][1] = second
            margin = 1.0 if flagged else 0.125
            generation["top_logprobs"].append(
                [
                    {"id": second, "logprob": -0.5},
                    {"id": 20, "logprob": -0.5 - margin},
                ]
            )
            rows.append(record(config, case, [generation]))
    run = write_run(tmp_path / "cal", rows, {"cache_type_k": ["f16", "q8_0"]})
    assert main(["verdict", "--heldout", str(run)]) == 0
    output = capsys.readouterr().out
    assert f"delta 1/{len(heldout) - 1}" in output
    assert f"delta_mu 1/{len(heldout) - 2}" in output
    assert f"pooled 1/{len(heldout)}" in output


def test_heldout_pools_all_ubatch_contrasts_in_the_replay_matching_set(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run = calibration(tmp_path / "cal", "ubatch_size", [512, 64, 16])
    heldout = sum(not fitting(f"cal-{i}") for i in range(80))
    assert main(["verdict", "--heldout", str(run)]) == 0
    output = capsys.readouterr().out
    assert output.count("delta_mu uncalibrated") == 1
    assert f"delta 0/{heldout * 3}" in output
    assert f"pooled 0/{heldout * 3}" in output
    assert "target <= 5% PASS" in output
    assert "Round 4 PASS" in output


def test_heldout_rate_significance_does_not_count_as_a_band_false_positive(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cases = [f"cal-{index}" for index in range(80)]
    rows = []
    for config in ("a", "b"):
        for i, case in enumerate(cases):
            token = 13 if config == "b" and not fitting(case) else 12
            generation = turn(0, i)
            generation["generated_token_ids"][1] = token
            generation["top_logprobs"].append(
                [
                    {"id": token, "logprob": -0.5},
                    {"id": 20, "logprob": -0.625},
                ]
            )
            rows.append(record(config, case, [generation]))
    run = write_run(tmp_path / "cal", rows, {"cache_type_k": ["f16", "q8_0"]})
    assert main(["verdict", "--heldout", str(run)]) == 0
    output = capsys.readouterr().out
    assert f"pooled 0/{sum(not fitting(case) for case in cases)}" in output
    assert "rate significant" in output


def test_cli_pairs_each_probe_configuration_with_the_first(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    a, b, c = [record(name, "p4-case", [turn(0, 1), turn(1, 2)]) for name in ("a", "b", "c")]
    changed = ["f16", "q8_0", "q4_0"]
    run = write_run(tmp_path / "probe", [a, b, c], {"cache_type_k": changed})
    cal = calibration(tmp_path / "cal", "cache_type_k", changed, invalid=True)
    assert main(["verdict", str(run), "--calibration", str(cal)]) == 0
    output = verdicts(run)
    assert {(item["key_a"], item["key_b"], item["turn_index"]) for item in output} == {
        (a["key"], r["key"], index) for r in (b, c) for index in (0, 1)
    }
    assert {(item["probe"], item["kind"], item["outcome"]) for item in output} == {
        ("P4", "cross_config", "CONSISTENT")
    }
    assert {item["delta"] for item in output} == {0.25, 0.5}
    assert all(
        (item["delta_mu"], item["delta_mu_samples"], item["margin_uncalibrated"]) == (None, 0, True)
        for item in output
    )
    assert all(item["p_value"] == 1.0 for item in output)
    assert output[0]["provenance_a"]["server_args"] == a["server_args"]
    summary = capsys.readouterr().out
    assert "P4 cross_config" in summary and "CONSISTENT=4" in summary
    assert "excluded" in summary and "missing_evidence" in summary


def test_cross_config_can_use_calibration_contrast_excluding_its_first_config(
    tmp_path: Path,
) -> None:
    run = write_run(
        tmp_path / "probe",
        [record(c, "p4-case", [turn(0, 1)]) for c in ("a", "b")],
        {"cache_type_k": ["q8_0", "q4_0"]},
    )
    cal = calibration(tmp_path / "cal", "cache_type_k", ["f16", "q8_0", "q4_0"])
    assert main(["verdict", str(run), "--calibration", str(cal)]) == 0
    assert verdicts(run)[0]["delta"] == 0.25


def test_replay_uses_linked_turn_and_reports_missing_planned_replay(tmp_path: Path) -> None:
    a = record("a", "p1-case", [turn(0, 1), turn(1, 2), turn(2, 3)])
    b = replay(a, 2, turn(2, 3, chosen=13))
    a["replays"].insert(0, f"{a['key']}:replay-1")
    run = write_run(tmp_path / "probe", [a, b], {"cache_prompt": True})
    cal = state_calibration(tmp_path / "cal", (1, 2), {"cache_prompt": True})
    assert main(["verdict", str(run), "--calibration", str(cal)]) == 0
    by_turn = {item["turn_index"]: item for item in verdicts(run)}
    assert (by_turn[1]["outcome"], by_turn[1]["reason"]) == ("ERROR", "missing_side")
    paired = by_turn[2]
    assert (paired["kind"], paired["key_a"], paired["key_b"]) == ("replay", a["key"], b["key"])
    assert (paired["outcome"], paired["t_star"], paired["token_a"], paired["token_b"]) == (
        "EXPECTED",
        0,
        10,
        13,
    )
    assert paired["d"] is None


def test_cli_can_calibrate_both_pair_kinds_from_separate_runs(tmp_path: Path) -> None:
    a, b = [record(name, "p1-case", [turn(0, 1)]) for name in ("a", "b")]
    linked = replay(a, 0, turn(0, 1))
    run = write_run(tmp_path / "probe", [a, linked, b], {"flash_attn": ["off", "on"]})
    reference_commit = "c" * 40
    reference = state_calibration(
        tmp_path / "reference",
        (0,),
        {},
        build={"build_info": {**ENGINE, "commit": reference_commit}},
    )
    cross = calibration(tmp_path / "cross", "flash_attn", ["off", "on"])
    assert (
        main(
            [
                "verdict",
                str(run),
                "--reference-engine",
                str(reference),
                "--calibration",
                str(cross),
            ]
        )
        == 0
    )
    assert {(item["kind"], item["outcome"]) for item in verdicts(run)} == {
        ("replay", "CONSISTENT"),
        ("cross_config", "CONSISTENT"),
    }
    assert {item["kind"]: item["calibration_engine_commit"] for item in verdicts(run)} == {
        "replay": reference_commit,
        "cross_config": ENGINE["commit"],
    }


@pytest.mark.parametrize("case_id", ["p5-fault-payload", "p5-fault-partial"])
def test_fault_replay_matches_healthy_erase_steps_from_the_case(
    tmp_path: Path, case_id: str
) -> None:
    config = tomllib.loads((FIXTURES.parents[1] / "configs/t3-p1-cpu.toml").read_text())
    cases = {case["id"]: case["steps"] for case in config["cases"]}
    setup_length = cases[case_id][0]["n_predict"]
    lengths = (setup_length, config["run"]["n_predict"])
    healthy = [{**cases["p5-erase"][0], "n_predict": setup_length}, *cases["p5-erase"][1:]]
    source = record(
        "buggy-cfg", case_id, [turn(0, 1, n_predict=lengths[0]), turn(1, 2, n_predict=lengths[1])]
    )
    rows = [source, replay(source, 1, turn(1, 2, n_predict=lengths[1]))]
    settings = {"cache_prompt": True}
    run = write_run(
        tmp_path / "probe",
        rows,
        settings,
        config_toml=config_text(rows, settings, steps=cases[case_id]),
    )
    cal = state_calibration(
        tmp_path / "healthy",
        (1,),
        settings,
        lengths=lengths,
        steps=healthy,
    )
    assert main(["verdict", str(run), "--calibration", str(cal)]) == 0
    (row,) = verdicts(run)
    assert (row["outcome"], row["delta"]) == ("CONSISTENT", 0.25)
    assert row["step_pattern"] == ["complete", "save", "erase", "restore", "complete"]


def test_heldout_reads_replay_records_from_a_single_configuration(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run = state_calibration(tmp_path / "state", (1,), {"cache_prompt": True})
    assert main(["verdict", "--heldout", str(run)]) == 0
    output = capsys.readouterr().out
    assert "steps=complete,complete turn=1" in output
    assert "95% upper" in output and "target <= 5% MISS" in output


def test_heldout_reports_d24_per_run_even_when_the_pooled_bound_passes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    first = state_calibration(tmp_path / "first", (1,), {"cache_prompt": True})
    second = calibration(tmp_path / "second", "ubatch_size", [512, 64, 16])
    assert main(["verdict", "--heldout", str(first), "--heldout", str(second)]) == 0
    output = capsys.readouterr().out
    decisions = (FIXTURES.parents[1] / "docs" / "decisions.md").read_text()
    d24 = next(
        line.split(" | ")[1] for line in decisions.splitlines() if line.startswith("| D24 |")
    )
    assert f'D24 (docs/decisions.md): "{d24}"' in output
    assert "Apply D24 per run and across all runs pooled" in output
    assert "target <= 10%" not in output and "target <= 2%" not in output
    first_count = sum(not fitting(f"fresh-{i}") for i in range(80))
    second_count = 3 * sum(not fitting(f"cal-{i}") for i in range(80))
    for label, count, status in (
        (f"run {first}", first_count, "MISS"),
        (f"run {second}", second_count, "PASS"),
        ("pooled", first_count + second_count, "PASS"),
    ):
        upper = 1 - 0.05 ** (1 / count)
        assert f"{label} 0/{count} (0.00%, 95% upper {upper:.4%}) target <= 5% {status}" in output
    assert "Round 4 MISS" in output
    assert main(["verdict", "--heldout", str(first), "--heldout", str(first)]) == 2
    assert "distinct calibration run directories" in capsys.readouterr().err


def test_round4_reports_early_eos_by_half_and_removes_pairs_from_scoring(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cases = [f"fresh-{index}" for index in range(80)]
    fitting_count = sum(map(fitting, cases))
    early_fit = next(case for case in cases if fitting(case))
    early_hold = next(case for case in cases if not fitting(case))
    rows = []
    for prompt, case in enumerate(cases):
        turns = [turn(index, prompt * 10 + index) for index in range(3)]
        source = record("cal", case, turns)
        rows.append(source)
        for index in (1, 2):
            replayed = turn(index, prompt * 10 + index, shift=0.25)
            if case == early_fit:
                turns[index].update(stop_type="eos", generated_token_ids=[10], logprobs=[-2.0])
                replayed.update(generated_token_ids=[10], logprobs=[-0.5])
            if case == early_hold:
                # Empty EOS still has an unambiguous stop reason and no evidence to fit.
                replayed.update(stop_type="eos", generated_token_ids=[], logprobs=[])
            rows.append(replay(source, index, replayed))
    run = write_run(tmp_path / "cal", rows, {"cache_prompt": True})
    assert main(["verdict", "--heldout", str(run)]) == 0
    output = capsys.readouterr().out
    for half in ("fitting", "held-out"):
        assert f"early EOS {run} {half} excluded text IDs=1 pairs=2" in output
        for index in (1, 2):
            assert f"turn={index} {half} excluded text IDs=1 pairs=1" in output
    heldout_count = len(cases) - fitting_count - 1
    assert output.count(f"either band 0/{heldout_count}") == 2
    assert f"pooled 0/{2 * heldout_count}" in output

    source = record("probe", "new", [turn(index, index) for index in range(3)])
    source["turns"][1].update(stop_type="eos", generated_token_ids=[10], logprobs=[-0.5])
    probe = write_run(
        tmp_path / "probe",
        [source, replay(source, 1, turn(1, 1)), replay(source, 2, turn(2, 2))],
        {"cache_prompt": True},
    )
    assert main(["verdict", str(probe), "--calibration", str(run)]) == 0
    early_row, eligible = verdicts(probe)
    assert (early_row["reason"], early_row["p_value"]) == ("early_eos", None)
    assert eligible["calibration_rate_prompts"] == fitting_count - 1
    assert eligible["calibration_prompts"] == fitting_count - 1
    assert eligible["delta"] == 0.25


def test_t8_uses_fixed_commit_replay_pairs_when_explicitly_declared(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    settings = {"cache_prompt": True}
    rows: list[dict[str, Any]] = []
    for prompt, shift in enumerate((0.25, 0.5)):
        source = record("buggy", f"regression-{prompt}", [turn(0, prompt)])
        rows.extend((source, replay(source, 0, turn(0, prompt, shift=shift))))
    buggy = write_run(tmp_path / "buggy", rows, settings)
    fixed_commit = "c" * 40
    fixed = state_calibration(
        tmp_path / "fixed", (0,), settings, build={"build_info": {**ENGINE, "commit": fixed_commit}}
    )
    command = ["verdict", str(buggy)]
    assert main([*command, "--calibration", str(fixed)]) == 2
    assert "different engine commit" in capsys.readouterr().err
    assert main([*command, "--reference-engine", str(fixed)]) == 0
    output = capsys.readouterr().out
    results = verdicts(buggy)
    assert [row["outcome"] for row in results] == ["CONSISTENT", "ANOMALOUS"]
    for row in results:
        assert row["delta"] == 0.25
        assert row["judged_engine_commit"] == ENGINE["commit"]
        assert row["calibration_engine_commit"] == fixed_commit
        assert (
            f"replay {row['key_a']} vs {row['key_b']} turn 0 {row['outcome']} "
            f"judged_engine_commit={ENGINE['commit']} calibration_engine_commit={fixed_commit}"
        ) in output


@pytest.mark.parametrize(
    ("changed", "error"),
    [
        ({"machine": {"cpu_model": "other"}}, "different machine"),
        ({"machine_fingerprint": "other"}, "different machine"),
        ({"model": {**MODEL, "sha256": "d" * 64}}, "requires the judged run's model SHA-256"),
    ],
)
def test_t8_reference_still_requires_comparable_runs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], changed: dict[str, Any], error: str
) -> None:
    settings = {"cache_prompt": True}
    source = record("buggy", "regression", [turn(0, 1)])
    buggy = write_run(tmp_path / "buggy", [source, replay(source, 0, turn(0, 1))], settings)
    fixed = state_calibration(
        tmp_path / "fixed",
        (0,),
        settings,
        build={"build_info": {**ENGINE, "commit": "c" * 40}},
        **changed,
    )
    assert main(["verdict", str(buggy), "--reference-engine", str(fixed)]) == 2
    assert error in capsys.readouterr().err


def test_mixed_n_predict_uses_separate_rate_groups_and_reports_unmatched_setup(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    settings = {"cache_type_k": ["f16", "q8_0"]}
    a, b = [
        record(
            name,
            "p4-case",
            [turn(0, 1, n_predict=1), turn(1, 2, n_predict=8), turn(2, 3, n_predict=64)],
        )
        for name in ("a", "b")
    ]
    b["turns"][1] = turn(1, 2, chosen=13, n_predict=8)
    run = write_run(tmp_path / "probe", [a, b], settings)
    short = calibration(tmp_path / "short", "cache_type_k", ["f16", "q8_0"], n_predict=8)
    long = calibration(tmp_path / "long", "cache_type_k", ["f16", "q4_0", "q8_0"], n_predict=64)
    assert main(["verdict", str(run), "--calibration", str(short), "--calibration", str(long)]) == 0
    setup, short_row, long_row = verdicts(run)
    assert (setup["outcome"], setup["reason"], setup["delta"], setup["p_value"]) == (
        "ERROR",
        "no_matching_calibration",
        None,
        None,
    )
    assert [item["n_predict"] for item in (setup, short_row, long_row)] == [1, 8, 64]
    assert short_row["delta"] == 0.25 and 0 < short_row["p_value"] < 1
    assert long_row["delta"] == 0.5 and long_row["p_value"] == 1.0
    assert f"{a['key']} vs {b['key']} turn 0" in capsys.readouterr().out


@pytest.mark.parametrize("location", ["chosen", "top1", "top2", "unassigned"])
def test_verdict_uses_t3_non_finite_index_metadata(tmp_path: Path, location: str) -> None:
    a, b = turn(0, 1), turn(0, 1)
    a["non_finite_indexes"] = [0]
    if location in {"chosen", "unassigned"}:
        a["logprobs"][0] = None
        if location == "unassigned":
            a["null_indexes"] = [0]
            a["top_logprobs"][0] = None
    else:
        b = turn(0, 1, chosen=13)
        a["top_logprobs"][0][int(location[-1]) - 1]["logprob"] = None
    settings = {"cache_type_k": ["f16", "q8_0"]}
    run = write_run(
        tmp_path / "probe", [record("a", "p4-case", [a]), record("b", "p4-case", [b])], settings
    )
    cal = calibration(tmp_path / "cal", "cache_type_k", ["f16", "q8_0"])
    assert main(["verdict", str(run), "--calibration", str(cal)]) == 0
    (row,) = verdicts(run)
    expected = (
        ("ERROR", "missing_evidence") if location == "unassigned" else ("ANOMALOUS", "non_finite")
    )
    assert (row["outcome"], row["reason"]) == expected


def test_verdict_reports_early_eos_with_non_finite_evidence_as_anomalous(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    a, b = turn(0, 1), turn(0, 1)
    a.update(stop_type="eos", generated_token_ids=[10], logprobs=[None], non_finite_indexes=[0])
    settings = {"cache_type_k": ["f16", "q8_0"]}
    run = write_run(
        tmp_path / "probe", [record("a", "p4-case", [a]), record("b", "p4-case", [b])], settings
    )
    cal = calibration(tmp_path / "cal", "cache_type_k", ["f16", "q8_0"])

    assert main(["verdict", str(run), "--calibration", str(cal)]) == 0

    (row,) = verdicts(run)
    assert (row["outcome"], row["reason"], row["p_value"]) == ("ANOMALOUS", "non_finite", None)
    output = capsys.readouterr().out
    assert f"early EOS {run} judged excluded text IDs=0 pairs=0" in output
    assert "ANOMALOUS=1" in output


def test_pairing_repeats_is_exact_within_configuration_and_turn(tmp_path: Path) -> None:
    rows = [
        record(config, "p4-case", [turn(0, 1, shift=shift)], repeat)
        for config, repeat, shift in (
            ("a", 0, 0.0),
            ("a", 1, 0.25),
            ("b", 0, 0.0),
            ("b", 1, 0.0),
        )
    ]
    run = write_run(tmp_path / "probe", rows, {"cache_type_k": ["f16", "q8_0"]})
    cal = calibration(tmp_path / "cal", "cache_type_k", ["f16", "q8_0"])
    assert main(["verdict", str(run), "--calibration", str(cal)]) == 0
    assert [(item["outcome"], item["p_value"]) for item in verdicts(run)] == [
        ("UNSTABLE", None)
    ] * 2


def test_missing_calibration_match_has_error_and_preserves_prior_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run = write_run(
        tmp_path / "probe",
        [record(c, "p4-case", [turn(0, 1)]) for c in ("a", "b")],
        {"cache_type_k": ["f16", "q8_0"]},
    )
    cal = calibration(tmp_path / "cal", "ubatch_size", [512, 64])
    existing = run / "verdicts.jsonl"
    existing.write_text("prior verdicts\n")
    assert main(["verdict", str(run), "--calibration", str(cal)]) == 2
    assert "no matching calibration pairs" in capsys.readouterr().err
    assert existing.read_text() == "prior verdicts\n"


def test_insufficient_calibration_prints_exclusion_reasons(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run = write_run(
        tmp_path / "probe",
        [record(c, "p4-case", [turn(0, 1)]) for c in ("a", "b")],
        {"cache_type_k": ["f16", "q8_0"]},
    )
    case = next(name for name in (f"cal-{i}" for i in range(80)) if fitting(name))
    bad = turn(0, 1)
    bad["logprobs"][0] = None
    cal = write_run(
        tmp_path / "cal",
        [record("x", case, [bad]), record("y", case, [turn(0, 1)])],
        {"cache_type_k": ["f16", "q8_0"]},
    )
    assert main(["verdict", str(run), "--calibration", str(cal)]) == 2
    error = capsys.readouterr().err
    assert "fitting half kept 0 distinct prompts" in error
    assert f"x:{case}:0" in error and "missing_evidence" in error


def test_calibration_excludes_failed_records_using_planned_n_predict(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    settings = {"cache_type_k": ["f16", "q8_0"]}
    run = write_run(
        tmp_path / "probe", [record(c, "p4-case", [turn(0, 1)]) for c in ("a", "b")], settings
    )
    case = next(name for name in (f"cal-{i}" for i in range(80)) if fitting(name))
    rows = [
        record(c, case, []) | {"error": {"type": "ServerError"}, "status": "error"}
        for c in ("x", "y")
    ]
    cal = write_run(tmp_path / "cal", rows, settings)
    assert main(["verdict", str(run), "--calibration", str(cal)]) == 2
    error = capsys.readouterr().err
    assert "fitting half kept 0 distinct prompts" in error
    assert f"x:{case}:0" in error and "record_error" in error


def test_cli_reads_slice_of_real_t3_replay(tmp_path: Path) -> None:
    # t3r-p1-cuda-a, p5-erase turn 1, token and probability arrays through t*=1.
    source, replayed = map(
        json.loads, (FIXTURES / "t3r-p5-erase-verdict.jsonl").read_text().splitlines()
    )
    run = write_run(
        tmp_path / "slice",
        [source, replayed],
        {"cache_prompt": True},
        build={"build_info": {**ENGINE, "backend": "cuda"}},
    )
    cal = state_calibration(
        tmp_path / "cal",
        (1,),
        {"cache_prompt": True},
        lengths=(8, source["turns"][0]["request"]["n_predict"]),
        build={"build_info": {**ENGINE, "backend": "cuda"}},
    )
    assert main(["verdict", str(run), "--calibration", str(cal)]) == 0
    (result,) = verdicts(run)
    assert (result["probe"], result["kind"], result["t_star"]) == ("P5", "replay", 1)
    assert (result["token_a"], result["token_b"]) == (1407, 12384)
    assert result["rank_b_in_a"] == result["rank_a_in_b"] == 2
    assert result["mu_a"] == 0.029833078384399414
    assert result["mu_b"] == 0.034005165100097656


def test_cli_pairs_original_and_changed_model_by_settings(tmp_path: Path) -> None:
    original_row = record("original-cfg", "one", [turn(0, 1)])
    changed_model = {**MODEL, "sha256": "c" * 64}
    changed_row = {**record("changed-cfg", "one", [turn(0, 1, chosen=13)]), "model": changed_model}
    original = write_run(tmp_path / "original", [original_row], {})
    changed = write_run(tmp_path / "changed", [changed_row], {}, model=changed_model)
    cal = calibration(tmp_path / "cal", "ubatch_size", [512, 64, 16])
    assert (
        main(["verdict", str(original), "--compare", str(changed), "--calibration", str(cal)]) == 0
    )
    (result,) = verdicts(original)
    assert (result["kind"], result["key_a"], result["key_b"]) == (
        "model",
        original_row["key"],
        changed_row["key"],
    )
    assert result["outcome"] == "EXPECTED"
    assert result["provenance_a"]["model"]["sha256"] == MODEL["sha256"]
    assert result["provenance_b"]["model"]["sha256"] == changed_model["sha256"]


def test_model_comparison_lists_unmatched_server_settings(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    original = write_run(tmp_path / "original", [record("a", "one", [turn(0, 1)])], {})
    changed = write_run(
        tmp_path / "changed",
        [record("b", "one", [turn(0, 1)])],
        {"threads": 4},
        model={**MODEL, "sha256": "c" * 64},
    )
    cal = calibration(tmp_path / "cal", "ubatch_size", [512, 64])
    assert (
        main(["verdict", str(original), "--compare", str(changed), "--calibration", str(cal)]) == 0
    )
    output = capsys.readouterr().out
    assert "original configuration a has no match" in output
    assert "changed configuration b has no match" in output
    assert verdicts(original) == []


@pytest.mark.parametrize(
    "changed_sha, calibration_sha, error",
    [
        (MODEL["sha256"], MODEL["sha256"], "model SHA-256 must differ"),
        ("c" * 64, "c" * 64, "calibration must use the original model SHA-256"),
    ],
    ids=["same_model", "wrong_calibration_model"],
)
def test_model_comparison_checks_model_sha256(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    changed_sha: str,
    calibration_sha: str,
    error: str,
) -> None:
    original = write_run(tmp_path / "original", [record("a", "one", [turn(0, 1)])], {})
    changed = write_run(
        tmp_path / "changed",
        [record("b", "one", [turn(0, 1)])],
        {},
        model={**MODEL, "sha256": changed_sha},
    )
    cal = calibration(
        tmp_path / "cal", "ubatch_size", [512, 64], model={**MODEL, "sha256": calibration_sha}
    )
    assert (
        main(["verdict", str(original), "--compare", str(changed), "--calibration", str(cal)]) == 2
    )
    assert error in capsys.readouterr().err


def test_model_comparison_does_not_pair_by_config_position_or_prompt(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    original = write_run(
        tmp_path / "original",
        [
            record("a", "one", [turn(0, 1), turn(1, 2)]),
            record("unmatched", "one", [turn(0, 1), turn(1, 2)]),
        ],
        {"threads": [2, 4]},
    )
    changed = write_run(
        tmp_path / "changed",
        [
            record("other", "one", [turn(0, 1), turn(1, 2)]),
            record("b", "one", [turn(0, 1), turn(1, 3)]),
        ],
        {"threads": [8, 2]},
        model={**MODEL, "sha256": "c" * 64},
    )
    cal = calibration(tmp_path / "cal", "ubatch_size", [512, 64])
    assert (
        main(["verdict", str(original), "--compare", str(changed), "--calibration", str(cal)]) == 0
    )
    results = verdicts(original)
    assert [(item["configs"], item["turn_index"], item["outcome"]) for item in results] == [
        (["a", "b"], 0, "CONSISTENT"),
        (["a", "b"], 1, "INPUT_MISMATCH"),
    ]
    output = capsys.readouterr().out
    assert "original configuration unmatched has no match" in output
    assert "changed configuration other has no match" in output
