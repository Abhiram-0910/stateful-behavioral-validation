"""Determinism map comparisons on synthetic stored runs."""

import json
from pathlib import Path
from runpy import run_path
from typing import Any

import pytest
from test_verdict_cli import config_text, record, replay, turn, write_run

from sbv.verdict import is_fitting_prompt

MAP = run_path(str(Path(__file__).resolve().parents[2] / "scripts/determinism_map.py"))
clopper_pearson = MAP["clopper_pearson"]
repeat_cells = MAP["repeat_cells"]
paired_cells = MAP["paired_cells"]
available_pairs = MAP["available_pairs"]


@pytest.mark.parametrize(
    ("divergent", "texts", "interval"),
    [
        (0, 10, (0.0, 0.3084971078187608)),
        (10, 10, (0.6915028921812392, 1.0)),
        (1, 2, (0.01257911709342505, 0.9874208829065749)),
    ],
)
def test_exact_two_sided_interval(
    divergent: int, texts: int, interval: tuple[float, float]
) -> None:
    assert clopper_pearson(divergent, texts) == pytest.approx(interval)


def test_m1_uses_distinct_texts_and_keeps_raw_token_identity(tmp_path: Path) -> None:
    def samples(shift: float) -> list[dict[str, Any]]:
        return [record("config", "same", [turn(0, 1, shift=shift)], repeat) for repeat in (0, 1)]

    a = write_run(tmp_path / "cpu-a", samples(0), {})
    b = write_run(tmp_path / "cpu-b", samples(0.25), {})
    rows, identity = repeat_cells((a, b), "T1")
    assert identity == (4, 4)
    assert len(rows) == 1
    assert rows[0]["texts"] == rows[0]["logprobs_only"] == 1
    assert rows[0]["divergent"] == 0
    assert rows[0]["d_max"] == 0.25


def test_m4_reports_both_halves_and_fits_bands_only_on_fitting_half(tmp_path: Path) -> None:
    rows = []
    fitting = 0
    for index in range(80):
        case = f"case-{index}"
        is_fitting = is_fitting_prompt(case)
        fitting += is_fitting
        source = record("config", case, [turn(0, index), turn(1, index, n_predict=3)])
        other = turn(0, index, shift=0.25 if is_fitting else 0.5)
        other["generated_token_ids"][1] = 13
        other["top_logprobs"].append(other["top_logprobs"][0])
        source["turns"][0]["top_logprobs"].append(source["turns"][0]["top_logprobs"][0])
        rows.extend([source, replay(source, 0, other)])
        rows.append(replay(source, 1, turn(1, index, n_predict=3)))
    steps = [
        {"do": "complete", "text": "first", "n_predict": 2},
        {"do": "complete", "text": "second", "n_predict": 3},
    ]
    run = write_run(
        tmp_path / "t4-statecal4-p1-cpu", rows, {}, config_toml=config_text(rows, {}, steps=steps)
    )
    cells = paired_cells((run, run), "M4", "P1")
    assert [row["n_predict"] for row in cells] == [2, 3]
    diverging, agreeing = cells
    assert diverging["texts"] == diverging["divergent"] == 80
    assert diverging["t_median"] == diverging["t_q1"] == diverging["t_q3"] == 1
    assert diverging["d_max"] == 0.5
    assert diverging["delta"] == 0.25
    assert fitting >= 20
    assert diverging["mu_max"] == diverging["delta_mu"] == 0.125
    assert agreeing["texts"] == 80 and agreeing["divergent"] == 0


def test_m4_counts_each_exclusion(tmp_path: Path) -> None:
    rows = []
    for index, reason in enumerate(
        (
            "ok",
            "early_eos",
            "error",
            "prompt",
            "request",
            "nonfinite",
            "skipped",
            "missing_evidence",
        )
    ):
        a, b = turn(0, index), turn(0, index)
        source = record("config", reason, [a])
        other = replay(source, 0, b)
        if reason == "early_eos":
            b.update(stop_type="eos", generated_token_ids=[10])
        elif reason == "error":
            other.update(status="error", error={"type": "test"}, turns=[])
        elif reason == "skipped":
            other.update(status="skipped", turns=[])
        elif reason == "missing_evidence":
            b["logprobs"][0] = None
        elif reason == "prompt":
            b["prompt_token_ids"] = [100]
        elif reason == "request":
            b["request"]["seed"] = 123
        elif reason == "nonfinite":
            b["logprobs"][0] = None
            b["non_finite_indexes"] = [0]
        rows.extend([source, other])
    run = write_run(tmp_path / "t4-statecal4-p1-cpu", rows, {})
    (row,) = paired_cells((run, run), "M4", "P1")
    assert {
        key: row[key]
        for key in (
            "texts",
            "early_eos",
            "error",
            "prompt_mismatch",
            "request_mismatch",
            "unstable",
        )
    } == {
        "texts": 2,
        "early_eos": 1,
        "error": 3,
        "prompt_mismatch": 1,
        "request_mismatch": 1,
        "unstable": 0,
    }
    assert row["non_finite"] == 1
    assert "fitting half" in row["band_unavailable"]


def test_m1_counts_unstable_repeats_as_one_excluded_text(tmp_path: Path) -> None:
    rows = [
        record("config", "repeat", [turn(0, 10, shift=repeat * 0.25)], repeat) for repeat in (0, 1)
    ]
    a = write_run(tmp_path / "cpu-a", rows, {})
    b = write_run(tmp_path / "cpu-b", rows, {})
    (row,), _ = repeat_cells((a, b), "T1")
    assert row["texts"] == 0 and row["unstable"] == 1
    assert row["ci95_low"] is row["ci95_high"] is None


def test_m1_groups_patterns_and_record_kinds_at_the_same_turn(tmp_path: Path) -> None:
    def samples() -> list[dict[str, Any]]:
        first = record("config", "first", [turn(0, 1)])
        second = record("config", "longer", [turn(0, 2), turn(1, 3)])
        return [first, second, replay(second, 0, turn(0, 2))]

    a = write_run(tmp_path / "a", samples(), {})
    b = write_run(tmp_path / "b", samples(), {})
    rows, _ = repeat_cells((a, b), "P1")
    assert [(row["turn"], row["texts"], row["kind_a"]) for row in rows] == [
        (0, 2, "replay|stateful"),
        (1, 1, "stateful"),
    ]
    assert rows[0]["step_pattern"] == "complete|complete,complete"


def test_m2_matches_settings_across_backends_and_uses_replays(tmp_path: Path) -> None:
    def samples(config: str, backend: str, shift: int = 0) -> list[dict[str, Any]]:
        rows = []
        for case, prompt in (("agree", 1), ("mismatch", 2)):
            source = record(config, case, [turn(0, prompt, chosen=10 + shift)])
            other = turn(0, prompt + (shift if case == "mismatch" else 0))
            other["stop_type"] = "eos" if case == "mismatch" and shift else "limit"
            if other["stop_type"] == "eos":
                other["generated_token_ids"] = [10]
            for row in (source, replay(source, 0, other)):
                row["engine"] = {**row["engine"], "backend": backend}
                rows.append(row)
        return rows

    a = write_run(tmp_path / "cpu", samples("cpu", "cpu"), {})
    cuda_rows = samples("matched", "cuda", 1) + samples("different-threads", "cuda", 1)
    b = write_run(
        tmp_path / "cuda",
        cuda_rows,
        {"threads": [2, 4], "device": "CUDA0", "gpu_layers": 99},
        build={"build_info": {**cuda_rows[0]["engine"], "cmake_args": ["-DGGML_CUDA=ON"]}},
    )
    (row,) = paired_cells((a, b), "M2", "P1")
    assert row["backend"] == "cpu/cuda" and row["config_b"] == "matched"
    assert row["kind_a"] == row["kind_b"] == "replay"
    assert row["texts"] == 1 and row["divergent"] == 0
    assert row["prompt_mismatch"] == row["prompt_mismatch_pairs"] == 1
    assert row["early_eos"] == 0
    (t1,) = paired_cells((a, b), "M2", "T1")
    assert t1["kind_a"] == t1["kind_b"] == "stateful"
    assert t1["texts"] == t1["divergent"] == 2 and t1["t_zero"] == 2


@pytest.mark.parametrize(("probe", "anchor"), [("P1", 512), ("P2", 32), ("P4", 512)])
def test_m3_uses_only_the_partition_anchor_and_matching_cache(
    tmp_path: Path, probe: str, anchor: int
) -> None:
    sizes, caches = [64, anchor, 1], ["f16", "q8_0"]
    axes = {"ubatch_size": sizes, "cache_type_k": caches}
    rows = [
        record(f"c{size}-{cache}", "sample", [turn(0, 1, shift=size / 1024)])
        for size in sizes
        for cache in caches
    ]
    run = write_run(tmp_path / "calibration", rows, axes)
    cells = paired_cells((run, run), "M3", probe)
    assert len(cells) == 4
    for row in cells:
        a, b = (json.loads(row[f"endpoint_{side}"])["settings"] for side in ("a", "b"))
        assert {k for k in a if a[k] != b[k]} == {"ubatch_size"}
        assert a["ubatch_size"] == anchor and b["ubatch_size"] in (64, 1)
        assert row["texts"] == row["logprobs_only"] == 1


@pytest.mark.parametrize(
    ("axes", "factors"),
    [
        (
            {"flash_attn": ["off", "on"], "cache_type_k": ["f16", "q8_0"]},
            {"flash_attn", "cache_type_k"},
        ),
        (
            {"flash_attn": "on", "cache_type_k": ["f16", "q8_0"], "cache_type_v": ["f16", "q8_0"]},
            {"cache_type_k", "cache_type_v"},
        ),
    ],
)
def test_m5_changes_exactly_one_axis_and_uses_only_replay(
    tmp_path: Path, axes: dict[str, Any], factors: set[str]
) -> None:
    rows = []
    for index in range(4):
        source = record(f"c{index}", "sample", [turn(0, 1, chosen=10 + index)])
        rows.extend([source, replay(source, 0, turn(0, 1, shift=index * 0.25))])
    run = write_run(tmp_path / "round4", rows, axes)
    cells = paired_cells((run, run), "M5", "P4")
    assert len(cells) == 4 and {row["factor"] for row in cells} == factors
    for row in cells:
        a, b = (json.loads(row[f"endpoint_{side}"])["settings"] for side in ("a", "b"))
        assert {k for k in a if a[k] != b[k]} == {row["factor"]}
        assert row["kind_a"] == row["kind_b"] == "replay"
        assert row["texts"] == row["logprobs_only"] == 1 and row["divergent"] == 0


def test_incomplete_run_lists_the_planned_cells_without_statistics(tmp_path: Path) -> None:
    source = record("config", "sample", [turn(0, 1), turn(1, 2)])
    rows = [source, replay(source, 0, turn(0, 1)), replay(source, 1, turn(1, 2))]
    run = write_run(tmp_path / "incomplete", rows, {})
    records = run / "records.jsonl"
    records.write_bytes(records.read_bytes().splitlines(keepends=True)[0])
    cells = paired_cells((run, run), "M4", "P1")
    assert [row["turn"] for row in cells] == [0, 1]
    assert all("incomplete run" in row["missing"] and "texts" not in row for row in cells)


def test_missing_manifest_is_listed_without_starting_a_run(tmp_path: Path) -> None:
    missing = tmp_path / "missing"
    (row,) = available_pairs((missing, missing), "M3", "P2")
    assert row["comparison"] == "M3" and row["probe"] == "P2"
    assert "manifest.json" in row["missing"] and not missing.exists()
