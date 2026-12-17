"""`sbv report`: per-configuration summary and token-by-token comparison of two runs."""

import copy
import json
import signal
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from sbv.cli import main
from sbv.store import RunStore


@pytest.fixture(autouse=True)
def restore_signal_handlers() -> Iterator[None]:
    saved = {number: signal.getsignal(number) for number in (signal.SIGINT, signal.SIGTERM)}
    yield
    for number, handler in saved.items():
        signal.signal(number, handler)


def manifest(plan: list[str], **changes: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "schema": 1,
        "sbv_version": "0.1.0",
        "sbv_git_commit": "1" * 40,
        "sbv_git_dirty": False,
        "sbv_source_sha256": "e" * 64,
        "config_digest": "a" * 64,
        "plan": plan,
        "machine": {"cpu_model": "cpu", "gpu_name": "gpu", "nvidia_driver_version": "617.71"},
        "machine_fingerprint": "f" * 16,
        "build": {
            "build_info": {
                "commit": "c" * 40,
                "backend": "cpu",
                "cmake_args": "-DGGML_CUDA=OFF",
                "binary_sha256": "b" * 64,
            },
            "cuda_toolkit_version": "none",
            "cxx_compiler": "GNU 15.2.0",
            "devices": ["(none)"],
        },
        "model": {"name": "tiny", "quant": "Q4_K_M", "sha256": "d" * 64},
    }
    return {**base, **changes}


def turn(tokens: list[int], **changes: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "index": 0,
        "prompt_token_ids": [1, 2, 3],
        "generated_token_ids": tokens,
        "logprobs": [-0.5] * len(tokens),
        "top_logprobs": [[{"id": t, "logprob": -0.5}, {"id": 0, "logprob": -3.0}] for t in tokens],
        "null_indexes": [],
        "ambiguous_indexes": [],
        "non_finite_indexes": [],
        "truncated": False,
    }
    return {**base, **changes}


def record(key: str, turns: list[dict[str, Any]], error: Any = None) -> dict[str, Any]:
    config_id, case_id, repeat = key.split(":")
    return {
        "key": key,
        "status": "error" if error else "ok",
        "config_id": config_id,
        "case_id": case_id,
        "repeat": int(repeat),
        "seed": 42,
        "server_args": ["llama-server", "--flash-attn", "off"],
        "turns": turns,
        "error": error,
    }


def replay(key: str, turns: list[dict[str, Any]], status: str = "ok") -> dict[str, Any]:
    stateful_key, _, name = key.rpartition(":")
    return {
        **record(stateful_key, turns),
        "key": key,
        "kind": "replay",
        "status": status,
        "replay_of": {"key": stateful_key, "turn_index": int(name.removeprefix("replay-"))},
    }


def write_run(path: Path, records: list[dict[str, Any]], **changes: Any) -> Path:
    store = RunStore.open(path, manifest([r["key"] for r in records], **changes))
    for item in records:
        store.append(item)
    return path


def simple_run(path: Path, tokens: list[int], config: str = "aaaa", **changes: Any) -> Path:
    return write_run(path, [record(f"{config}:capital:0", [turn(tokens)])], **changes)


@pytest.fixture
def report(capsys: pytest.CaptureFixture[str]) -> Any:
    def _report(*args: object) -> tuple[int, str]:
        code = main(["report", *map(str, args)])
        captured = capsys.readouterr()
        return code, captured.out + captured.err

    return _report


def test_summary_traces_the_run(tmp_path: Path, report: Any) -> None:
    code, out = report(simple_run(tmp_path / "a", [5, 6]))
    assert code == 0
    for fact in ("c" * 40, "b" * 64, "d" * 64, "-DGGML_CUDA=OFF", "seed: 42", "(none)"):
        assert fact in out
    assert "llama-server --flash-attn off" in out
    assert "records: 1/1" in out


def test_summary_counts_everything_per_config(tmp_path: Path, report: Any) -> None:
    flagged = turn(
        [5, 6, 7],
        null_indexes=[0, 1],
        ambiguous_indexes=[1],
        non_finite_indexes=[2],
        logprobs=[None, None, None],
        top_logprobs=[None, None, [{"id": 7, "logprob": None}]],
        truncated=True,
    )
    records = [
        record("aaaa:capital:0", [flagged]),
        record("bbbb:capital:0", [turn([5])]),
    ]
    _, out = report(write_run(tmp_path / "a", records))
    first, second = out.split("config aaaa")[1].split("config bbbb")
    for line in ("null: 2", "ambiguous: 1", "non-finite: 1", "truncated turns: 1"):
        assert line in first
    for line in ("null: 0", "ambiguous: 0", "non-finite: 0", "truncated turns: 0"):
        assert line in second


def test_no_greedy_violations_is_stated(tmp_path: Path, report: Any) -> None:
    _, out = report(simple_run(tmp_path / "a", [5, 6]))
    assert "greedy violations: 0" in out


def test_a_greedy_violation_is_listed(tmp_path: Path, report: Any) -> None:
    top = [{"id": 9, "logprob": -0.25}, {"id": 6, "logprob": -0.5}]
    bad = turn([5, 6], top_logprobs=[[{"id": 5, "logprob": -0.5}], top])
    _, out = report(write_run(tmp_path / "a", [record("aaaa:capital:0", [bad])]))
    assert "greedy violations: 1" in out
    assert "aaaa:capital:0 turn 0 token 1: id 6 logprob -0.5, top id 9 logprob -0.25" in out


def test_a_tie_with_the_top_candidate_is_not_a_violation(tmp_path: Path, report: Any) -> None:
    top = [{"id": 9, "logprob": -0.5}, {"id": 6, "logprob": -0.5}]
    tied = turn([6], top_logprobs=[top])
    _, out = report(write_run(tmp_path / "a", [record("aaaa:capital:0", [tied])]))
    assert "greedy violations: 0" in out


def test_a_nan_candidate_does_not_hide_a_violation(tmp_path: Path, report: Any) -> None:
    top = [{"id": 1, "logprob": None}, {"id": 9, "logprob": -0.25}]
    bad = turn([6], top_logprobs=[top], non_finite_indexes=[0])
    _, out = report(write_run(tmp_path / "a", [record("aaaa:capital:0", [bad])]))
    assert "greedy violations: 1" in out


def test_error_records_are_listed(tmp_path: Path, report: Any) -> None:
    error = {"type": "EngineCrashed", "message": "exited with code 134"}
    _, out = report(write_run(tmp_path / "a", [record("aaaa:capital:0", [], error)]))
    assert "error: aaaa:capital:0 EngineCrashed: exited with code 134" in out


def test_an_incomplete_run_says_so(tmp_path: Path, report: Any) -> None:
    RunStore.open(tmp_path / "a", manifest(["aaaa:capital:0", "aaaa:capital:1"])).append(
        record("aaaa:capital:0", [turn([5])])
    )
    _, out = report(tmp_path / "a")
    assert "records: 1/2 (incomplete)" in out


def test_torn_lines_are_noted(tmp_path: Path, report: Any) -> None:
    path = simple_run(tmp_path / "a", [5])
    (path / "records.jsonl.torn-0").write_bytes(b'{"ke')
    _, out = report(path)
    assert "torn lines quarantined: records.jsonl.torn-0" in out


def test_report_does_not_modify_a_run_with_a_torn_tail(tmp_path: Path, report: Any) -> None:
    path = simple_run(tmp_path / "a", [5])
    with (path / "records.jsonl").open("ab") as file:
        file.write(b'{"torn')
    before = {p.name: p.read_bytes() for p in path.iterdir()}
    code, out = report(path)
    assert code == 0
    assert "last line is incomplete" in out
    assert {p.name: p.read_bytes() for p in path.iterdir()} == before


@pytest.mark.parametrize(("dirty", "shown"), [(True, True), ("unverified", True), (False, False)])
def test_dirty_checkout_is_a_limitation(
    tmp_path: Path, report: Any, dirty: object, shown: bool
) -> None:
    _, out = report(simple_run(tmp_path / "a", [5], sbv_git_dirty=dirty))
    assert ("LIMITATION" in out) is shown


def test_identical_repeats_are_reported(tmp_path: Path, report: Any) -> None:
    records = [record(f"aaaa:capital:{n}", [turn([5, 6])]) for n in (0, 1)]
    _, out = report(write_run(tmp_path / "a", records))
    assert "repeats: identical 2/2 tokens in 1 pair(s)" in out


def test_divergent_repeats_are_reported(tmp_path: Path, report: Any) -> None:
    records = [
        record("aaaa:capital:0", [turn([5, 6, 7])]),
        record("aaaa:capital:1", [turn([5, 9, 7])]),
    ]
    _, out = report(write_run(tmp_path / "a", records))
    assert "first divergent token at index 1: 6 vs 9" in out


def test_identical_runs(tmp_path: Path, report: Any) -> None:
    code, out = report(
        simple_run(tmp_path / "a", [5, 6, 7]), "--compare", simple_run(tmp_path / "b", [5, 6, 7])
    )
    assert code == 0
    assert "identical 3/3 tokens in 1 pair(s)" in out
    assert "logprobs and top-k identical" in out


def test_divergent_runs_report_the_first_index_and_both_ids(tmp_path: Path, report: Any) -> None:
    code, out = report(
        simple_run(tmp_path / "a", [5, 6, 7]), "--compare", simple_run(tmp_path / "b", [5, 8, 9])
    )
    assert code == 0
    assert "aaaa:capital:0 turn 0: first divergent token at index 1: 6 vs 8" in out
    assert "identical 1/3 tokens" in out


def test_one_sequence_ending_early_is_a_divergence(tmp_path: Path, report: Any) -> None:
    _, out = report(
        simple_run(tmp_path / "a", [5, 6, 7]), "--compare", simple_run(tmp_path / "b", [5])
    )
    assert "first divergent token at index 1: 6 vs end" in out


def test_same_tokens_with_different_logprobs(tmp_path: Path, report: Any) -> None:
    other = turn([5, 6], logprobs=[-0.5, -0.5000001])
    b = write_run(tmp_path / "b", [record("aaaa:capital:0", [other])])
    _, out = report(simple_run(tmp_path / "a", [5, 6]), "--compare", b)
    assert "identical 2/2 tokens" in out
    assert "logprobs or top-k differ at 1 token(s)" in out


def test_differing_prompt_ids_are_flagged_and_not_compared(tmp_path: Path, report: Any) -> None:
    other = turn([5], prompt_token_ids=[9])
    b = write_run(tmp_path / "b", [record("aaaa:capital:0", [other])])
    _, out = report(simple_run(tmp_path / "a", [5]), "--compare", b)
    assert "aaaa:capital:0 turn 0: prompt token ids differ, not compared" in out
    assert "no pairs compared" in out


def test_a_case_that_failed_on_one_side_is_not_compared(tmp_path: Path, report: Any) -> None:
    error = {"type": "RequestTimeout", "message": "slow"}
    b = write_run(tmp_path / "b", [record("aaaa:capital:0", [], error)])
    _, out = report(simple_run(tmp_path / "a", [5]), "--compare", b)
    assert "aaaa:capital:0: error in B (RequestTimeout), not compared" in out


def test_a_case_missing_on_one_side_is_named(tmp_path: Path, report: Any) -> None:
    records = [record("aaaa:capital:0", [turn([5])]), record("aaaa:list:0", [turn([6])])]
    _, out = report(
        write_run(tmp_path / "a", records), "--compare", simple_run(tmp_path / "b", [5])
    )
    assert "aaaa:list:0: only in A" in out


def test_configs_are_paired_by_position_across_backends(tmp_path: Path, report: Any) -> None:
    build = copy.deepcopy(manifest([])["build"])
    build["build_info"].update(backend="cuda", binary_sha256="9" * 64, cmake_args="-DGGML_CUDA=ON")
    build.update(cuda_toolkit_version="13.3.73", cxx_compiler="GNU 14.0.0")
    b = simple_run(tmp_path / "b", [5], config="zzzz", build=build)
    code, out = report(simple_run(tmp_path / "a", [5]), "--compare", b)
    assert code == 0
    assert "identical 1/1 tokens in 1 pair(s)" in out
    for line in (
        "backend: cpu vs cuda",
        f"binary_sha256: {'b' * 64} vs {'9' * 64}",
        "cmake_args: -DGGML_CUDA=OFF vs -DGGML_CUDA=ON",
        "cuda_toolkit_version: none vs 13.3.73",
        "cxx_compiler: GNU 15.2.0 vs GNU 14.0.0",
    ):
        assert line in out


def test_a_different_machine_is_refused(tmp_path: Path, report: Any) -> None:
    machine = {"cpu_model": "cpu", "gpu_name": "gpu", "nvidia_driver_version": "999.99"}
    b = simple_run(tmp_path / "b", [5], machine=machine, machine_fingerprint="0" * 16)
    code, out = report(simple_run(tmp_path / "a", [5]), "--compare", b)
    assert code == 2
    assert "refusing to compare: different machine" in out
    assert "nvidia_driver_version: 617.71 vs 999.99" in out
    assert "identical" not in out


def test_an_edited_machine_block_is_refused_even_with_the_old_fingerprint(
    tmp_path: Path, report: Any
) -> None:
    b = simple_run(tmp_path / "b", [5])
    path = b / "manifest.json"
    edited = json.loads(path.read_text())
    edited["machine"]["nvidia_driver_version"] = "999.99"
    path.write_text(json.dumps(edited))
    code, out = report(simple_run(tmp_path / "a", [5]), "--compare", b)
    assert code == 2
    assert "nvidia_driver_version: 617.71 vs 999.99" in out


def test_a_different_engine_commit_is_refused(tmp_path: Path, report: Any) -> None:
    build = copy.deepcopy(manifest([])["build"])
    build["build_info"]["commit"] = "7" * 40
    b = simple_run(tmp_path / "b", [5], build=build)
    code, out = report(simple_run(tmp_path / "a", [5]), "--compare", b)
    assert code == 2
    assert "refusing to compare: different engine commit" in out
    assert f"{'c' * 40} vs {'7' * 40}" in out


def test_a_directory_that_is_not_a_run_exits_2(tmp_path: Path, report: Any) -> None:
    code, out = report(tmp_path)
    assert code == 2
    assert "manifest" in out


def test_a_run_without_repeats_does_not_claim_anything_was_identical(
    tmp_path: Path, report: Any
) -> None:
    _, out = report(simple_run(tmp_path / "a", [5]))
    assert "repeats: no pairs compared" in out
    assert "identical" not in out


def test_a_replay_is_not_counted_as_a_repeat(tmp_path: Path, report: Any) -> None:
    records = [
        {**record("aaaa:chat:0", [turn([5, 6])]), "kind": "stateful"},
        replay("aaaa:chat:0:replay-1", [turn([5, 9], index=1)]),
        {**record("aaaa:chat:1", [turn([5, 6])]), "kind": "stateful"},
        replay("aaaa:chat:1:replay-1", [turn([5, 9], index=1)]),
    ]
    _, out = report(write_run(tmp_path / "a", records))
    assert "repeats: identical 2/2 tokens in 1 pair(s)" in out
    assert "first divergent" not in out


def test_summary_counts_stateful_and_replay_records_apart(tmp_path: Path, report: Any) -> None:
    records = [
        record("aaaa:chat:0", [turn([5])], {"type": "EngineCrashed", "message": "134"}),
        replay("aaaa:chat:0:replay-1", [turn([5], index=1)]),
        {**replay("aaaa:chat:0:replay-2", [], "skipped"), "reason": "turn 2 did not complete"},
    ]
    _, out = report(write_run(tmp_path / "a", records))
    assert "cases x repeats: 1 records, 0 ok, 1 error" in out
    assert "replays: 2 records, 1 ok, 0 error, 1 skipped" in out
    assert "skipped: aaaa:chat:0:replay-2: turn 2 did not complete" in out


def test_compare_keeps_a_stateful_record_and_its_replay_apart(tmp_path: Path, report: Any) -> None:
    a = [record("aaaa:chat:0", [turn([5, 6])]), replay("aaaa:chat:0:replay-1", [turn([7, 8])])]
    b = [record("bbbb:chat:0", [turn([5, 6])]), replay("bbbb:chat:0:replay-1", [turn([7, 9])])]
    _, out = report(write_run(tmp_path / "a", a), "--compare", write_run(tmp_path / "b", b))
    assert "aaaa:chat:0:replay-1 turn 0: first divergent token at index 1: 8 vs 9" in out
    assert "identical 3/4 tokens in 2 pair(s)" in out


def test_a_skipped_replay_is_not_compared(tmp_path: Path, report: Any) -> None:
    a = [record("aaaa:chat:0", [turn([5])]), replay("aaaa:chat:0:replay-1", [turn([7])])]
    b = [record("aaaa:chat:0", [turn([5])]), replay("aaaa:chat:0:replay-1", [], "skipped")]
    _, out = report(write_run(tmp_path / "a", a), "--compare", write_run(tmp_path / "b", b))
    assert "aaaa:chat:0:replay-1: skipped in B, not compared" in out


def test_a_different_number_of_turns_is_not_compared(tmp_path: Path, report: Any) -> None:
    b = write_run(tmp_path / "b", [record("aaaa:capital:0", [turn([5]), turn([6], index=1)])])
    code, out = report(simple_run(tmp_path / "a", [5]), "--compare", b)
    assert code == 0
    assert "aaaa:capital:0: 1 vs 2 turns, not compared" in out


def chat(config: str, turns: list[dict[str, Any]], **changes: Any) -> dict[str, Any]:
    """A schema 2 stateful record whose turn 1 is replayed."""
    base = {**record(f"{config}:chat:0", turns), "kind": "stateful"}
    return {**base, "replays": [f"{config}:chat:0:replay-1"], **changes}


def stateful_turns(second: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    first = turn([5], cache_n=0, cache_n_expected=0, replayed=False, expected=[], exercised=[])
    rest = {"cache_n": 3, "cache_n_expected": 3, "replayed": True, "expected": ["prompt_cache"]}
    later = turn([6, 7], index=1, **{**rest, "exercised": ["prompt_cache"], **(second or {})})
    return [first, {**later, "not_exercised": later["exercised"] == []}]


def test_a_stateful_turn_and_its_replay_are_paired(tmp_path: Path, report: Any) -> None:
    replayed = turn([6, 9], index=1, top_logprobs=[[{"id": 6, "logprob": -0.5}], None])
    records = [chat("aaaa", stateful_turns()), replay("aaaa:chat:0:replay-1", [replayed])]
    _, out = report(write_run(tmp_path / "a", records))
    section = out.split("stateful vs replay:")[1]
    assert (
        "aaaa:chat:0:replay-1 turn 1: first divergent token at index 1: 7 vs 9; "
        "top-1 minus top-2 margin 2.5 vs unknown"
    ) in section
    assert "identical pairs: 0/1" in section
    assert "skipped replays: 0" in section
    assert "not_exercised: 0 of 1 replayed turn(s)" in section


def test_identical_pairs_and_skips_are_counted(tmp_path: Path, report: Any) -> None:
    skipped = {**replay("aaaa:chat:1:replay-1", [], "skipped"), "reason": "turn 1 did not complete"}
    records = [
        chat("aaaa", stateful_turns()),
        replay("aaaa:chat:0:replay-1", [turn([6, 7], index=1)]),
        {**chat("aaaa", stateful_turns()[:1]), "key": "aaaa:chat:1", "repeat": 1},
        skipped,
    ]
    _, out = report(write_run(tmp_path / "a", records))
    section = out.split("stateful vs replay:")[1]
    assert "identical pairs: 1/1" in section
    assert "skipped replays: 1" in section


def test_findings_in_the_state_section(tmp_path: Path, report: Any) -> None:
    second = {
        "cache_n": 2,
        "exercised": [],
        "context_shifts": [{"n_keep": 1, "n_left": 254, "n_discard": 127}],
    }
    replayed = turn([6, 7], index=1, context_shifts=[])
    records = [chat("aaaa", stateful_turns(second)), replay("aaaa:chat:0:replay-1", [replayed])]
    _, out = report(write_run(tmp_path / "a", records))
    section = out.split("stateful vs replay:")[1]
    assert "not_exercised: 1 of 1 replayed turn(s)" in section
    assert "aaaa:chat:0 turn 1: expected prompt_cache, exercised nothing" in section
    assert "cache_n mismatches: 1" in section
    assert "aaaa:chat:0 turn 1: cache_n 2, cache_n_expected 3" in section
    assert "context shift mismatches: 1" in section
    assert (
        "aaaa:chat:0:replay-1 turn 1: stateful [{'n_keep': 1, 'n_left': 254, 'n_discard': 127}]"
        " vs replay []"
    ) in section


def test_exercised_mechanisms_are_counted(tmp_path: Path, report: Any) -> None:
    second = {"exercised": ["prompt_cache", "batch_split"]}
    _, out = report(write_run(tmp_path / "a", [chat("aaaa", stateful_turns(second))]))
    assert "exercised: prompt_cache 1, batch_split 1, context_shift 0, restore 0" in out


def test_each_slot_fault_is_listed_with_the_restore_after_it(tmp_path: Path, report: Any) -> None:
    corrupt = {
        "event": "corrupt",
        "filename": "aaaa.chat.0.slot",
        "changes": [{"offset": 1234, "old": 1, "new": 254}],
        "sha256_before": "1" * 64,
        "sha256_after": "2" * 64,
    }
    refused = {"event": "restore", "accepted": False, "http_status": 400, "message": "Unable to x"}
    events = [{"event": "save"}, corrupt, {"event": "erase"}, refused]
    turns = stateful_turns({"state_events": events})
    crashed = {**chat("aaaa", turns[:1]), "key": "aaaa:chat:1", "repeat": 1}
    crashed["pending_events"] = [corrupt, {"event": "restore", "accepted": None}]
    _, out = report(write_run(tmp_path / "a", [chat("aaaa", turns), crashed]))
    assert "slot faults: 2" in out
    assert (
        "aaaa:chat:0: aaaa.chat.0.slot offset 1234: 1 -> 254; restore refused: Unable to x"
    ) in out
    assert "aaaa:chat:1: aaaa.chat.0.slot offset 1234: 1 -> 254; restore had no outcome" in out


def test_a_schema_1_run_has_no_replays_to_pair(tmp_path: Path, report: Any) -> None:
    code, out = report(simple_run(tmp_path / "a", [5]))
    assert code == 0
    assert "stateful vs replay: no replay records" in out


def test_cross_config_pairs_each_config_with_the_first(tmp_path: Path, report: Any) -> None:
    def config(name: str, flash: str, tokens: list[list[int]], prompts: list[int]) -> Any:
        turns = [
            turn(t, index=i, prompt_token_ids=[1, p])
            for i, (t, p) in enumerate(zip(tokens, prompts, strict=True))
        ]
        args = ["llama-server", "--port", name, "--flash-attn", flash, "--no-cache-prompt"]
        return {**record(f"{name}:chat:0", turns), "server_args": args}

    records = [
        config("aaaa", "off", [[5, 6], [7], [8]], [1, 2, 3]),
        config("bbbb", "on", [[5, 9], [7], [8]], [1, 2, 4]),
    ]
    _, out = report(write_run(tmp_path / "a", records))
    section = out.split("cross-config:")[1]
    assert "aaaa vs bbbb" in section
    assert "--flash-attn: off vs on" in section
    assert "--port" not in section
    assert "bbbb:chat:0 turn 0: first divergent token at index 1: 6 vs 9" in section
    assert "comparable turns: 2; prompt ids differ: 1" in section


def test_cross_config_needs_two_configs(tmp_path: Path, report: Any) -> None:
    _, out = report(simple_run(tmp_path / "a", [5]))
    assert "cross-config: one configuration" in out
