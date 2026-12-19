"""The T4 calibration files hold what the spec's matching rule needs for every T3 pair."""

import dataclasses
from collections.abc import Iterator
from hashlib import sha256
from pathlib import Path

import pytest

from sbv.cases import Action, Complete, Corrupt, replayed_turns
from sbv.config import Experiment, ServerSettings, load_experiment

ROOT = Path(__file__).resolve().parents[2]
BACKENDS = {"cpu": ("none", 0), "cuda": ("CUDA0", "all")}
# ubatch_size 1 forces the one-token path that generated tokens take in a stateful turn (T4 H2).
AXIS = {512, 64, 16, 1}
# P2's T3 runs use batch_size 128 and ubatch_size 32, and llama.cpp clamps a ubatch above the
# batch (src/llama-context.cpp:321), so the P2 axis has P2's own 32 in place of 512.
P2_AXIS = {32, 64, 16, 1}
# name: (n_predict values, the T3 file whose other server fields it copies, ubatch_size axis).
CALIBRATIONS = {
    "p1": ({64}, "t3-p1", AXIS),
    "p4": ({64}, "t3-p1", AXIS),
    "short-p1": ({8}, "t3-p1", AXIS),
    "short-p4": ({8}, "t3-p1", AXIS),
    "p2": ({16, 200}, "t3-p2", P2_AXIS),
}
PROBE_LENGTH = ("p1", "p4", "short-p1", "short-p4")
Endpoints = tuple[tuple[str, ...], frozenset[tuple[object, ...]]]


def _load(name: str) -> Experiment:
    return load_experiment(ROOT / f"configs/{name}.toml", ROOT / "scripts/models.tsv")


def _fitting(case_id: str) -> bool:
    return int(sha256(case_id.encode()).hexdigest()[0], 16) % 2 == 0


def _endpoints(a: ServerSettings, b: ServerSettings) -> Endpoints:
    """The differing fields and the two value tuples on them, taken together (T4 spec)."""
    left, right = dataclasses.asdict(a), dataclasses.asdict(b)
    fields = tuple(sorted(f for f in left if left[f] != right[f]))
    return fields, frozenset({tuple(left[f] for f in fields), tuple(right[f] for f in fields)})


def _kv(server: ServerSettings) -> tuple[str, str, str]:
    return server.flash_attn, server.cache_type_k, server.cache_type_v


def _n_predicts(experiment: Experiment) -> set[int]:
    return {
        step.n_predict or experiment.run.n_predict
        for case in experiment.cases
        for step in case.steps
        if isinstance(step, Complete)
    }


def _t3_turns(experiment: Experiment) -> Iterator[tuple[str, int, int, bool]]:
    """(case, turn, n_predict, replayed) for every turn, each of which forms cross-config pairs."""
    for case in experiment.cases:
        turns = [step for step in case.steps if isinstance(step, Complete)]
        for index, step in enumerate(turns):
            n_predict = step.n_predict or experiment.run.n_predict
            yield case.id, index, n_predict, index in replayed_turns(case)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("name", PROBE_LENGTH)
def test_calibration_cases(backend: str, name: str) -> None:
    experiment = _load(f"t4-calib-{name}-{backend}")
    short = name.startswith("short")
    assert experiment.cases == _load(f"t4-calib-{'short-p1' if short else 'p1'}-cpu").cases
    t3_run = _load(f"t3-p1-{backend}").run
    (n_predict,) = CALIBRATIONS[name][0]
    assert experiment.run == dataclasses.replace(t3_run, n_predict=n_predict)
    texts = set()
    for case in experiment.cases:
        (step,) = case.steps
        assert isinstance(step, Complete)
        assert (step.n_predict, step.reply, step.expect) == (None, None, ())
        texts.add(step.text)
    assert len(texts) == len(experiment.cases) >= 40
    fitting = sum(_fitting(case.id) for case in experiment.cases)
    assert (fitting, len(experiment.cases) - fitting) == (24, 24)
    for config in experiment.configs:
        assert (config.server.device, config.server.gpu_layers) == BACKENDS[backend]


@pytest.mark.parametrize("backend", BACKENDS)
def test_p2_calibration_cases(backend: str) -> None:
    experiment = _load(f"t4-calib-p2-{backend}")
    assert experiment.cases == _load("t4-calib-p2-cpu").cases
    assert experiment.run == _load(f"t3-p2-{backend}").run
    buckets: dict[str, list[str]] = {}
    texts: dict[int, set[str]] = {16: set(), 200: set()}
    for case in experiment.cases:
        (step,) = case.steps
        assert isinstance(step, Complete)
        assert (step.reply, step.expect) == (None, ())
        _, n_predict, length, _ = case.id.split("-", 3)
        assert step.n_predict == int(n_predict)
        texts[step.n_predict].add(step.text)
        buckets.setdefault(f"{n_predict}-{length}", []).append(case.id)
    assert {k: len(v) for k, v in texts.items()} == {16: 48, 200: 48}
    assert sorted(buckets) == ["016-234", "016-415", "200-469"]
    for ids in buckets.values():
        assert sum(map(_fitting, ids)) * 2 == len(ids)
    for config in experiment.configs:
        assert (config.server.device, config.server.gpu_layers) == BACKENDS[backend]


@pytest.mark.parametrize("backend", BACKENDS)
def test_short_and_long_calibrations_use_the_same_matrices(backend: str) -> None:
    for name in ("p1", "p4"):
        long, short = _load(f"t4-calib-{name}-{backend}"), _load(f"t4-calib-short-{name}-{backend}")
        assert [c.server for c in long.configs] == [c.server for c in short.configs]


@pytest.mark.parametrize("backend", BACKENDS)
def test_calibration_fixes_every_other_field_as_t3(backend: str) -> None:
    # The cache is off as in a T3 replay; pairs are matched only on fields that vary in a run.
    varied = {"flash_attn", "cache_type_k", "cache_type_v", "ubatch_size"}
    for name, (_, base, axis) in CALIBRATIONS.items():
        t3 = dataclasses.asdict(_load(f"{base}-{backend}").configs[0].server)
        t3 |= {"cache_prompt": False}
        ubatches = set()
        for config in _load(f"t4-calib-{name}-{backend}").configs:
            server = dataclasses.asdict(config.server)
            assert {k: v for k, v in server.items() if k not in varied} == {
                k: v for k, v in t3.items() if k not in varied
            }
            ubatches.add(server["ubatch_size"])
        assert ubatches == axis, name


def _covered(
    runs: list[tuple[list[ServerSettings], set[int]]],
    baseline: ServerSettings,
    server: ServerSettings,
    replay: bool,
) -> bool:
    if replay:
        # Every ubatch contrast of the axis with the probe's FA and K/V types, in one run.
        return any(
            {s.ubatch_size for s in run if _kv(s) == _kv(server)} == axis for run, axis in runs
        )
    # The same joint endpoints, at the T3 ubatch, in one run.
    wanted = _endpoints(baseline, server)
    return any(
        _endpoints(a, b) == wanted and a.ubatch_size == baseline.ubatch_size
        for run, _ in runs
        for a in run
        for b in run
    )


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("probe", ["p1", "p2", "p4"])
def test_every_t3_pair_finds_a_calibration_with_its_n_predict(backend: str, probe: str) -> None:
    calibrations = {name: _load(f"t4-calib-{name}-{backend}") for name in CALIBRATIONS}
    for name, experiment in calibrations.items():
        assert _n_predicts(experiment) == CALIBRATIONS[name][0]
    t3 = _load(f"t3-{probe}-{backend}")
    servers = [c.server for c in t3.configs]
    unmatched = set()
    for case, turn, n_predict, replayed in _t3_turns(t3):
        if n_predict == 1:
            continue  # the setup turn of a fault case: reported as unmatched (T4 spec)
        runs = [
            ([c.server for c in experiment.configs], CALIBRATIONS[name][2])
            for name, experiment in calibrations.items()
            if n_predict in CALIBRATIONS[name][0]
        ]
        for server in servers:
            pairs = [False] + ([True] if replayed else [])
            if server == servers[0]:
                pairs = pairs[1:]  # no cross-config pair of the first configuration with itself
            for replay in pairs:
                if not _covered(runs, servers[0], server, replay):
                    unmatched.add((case, turn, n_predict, replay, _kv(server)))
    assert not unmatched


def test_endpoints_tell_the_two_diagonals_apart() -> None:
    (base,) = [c.server for c in _load("t4-calib-p4-cpu").configs[:1]]
    ff, qq = base, dataclasses.replace(base, cache_type_k="q8_0", cache_type_v="q8_0")
    fq = dataclasses.replace(base, cache_type_v="q8_0")
    qf = dataclasses.replace(base, cache_type_k="q8_0")
    assert _endpoints(ff, qq) == _endpoints(qq, ff)
    assert _endpoints(ff, qq) != _endpoints(fq, qf)


# Slot file of the fault cases (src/llama-kv-cache.cpp:2550-2645 at the pinned commit): after the
# header, all 22 K sections, then all 22 V sections, nothing after. With n = 6 saved cells each
# section is a 12-byte header and 512 * 6 data bytes, with FA on or off.
LAYERS, SECTION = 22, 12 + 512 * 6


@pytest.mark.parametrize("backend", BACKENDS)
def test_fault_sweep_hits_data_bytes_over_k_v_and_layers(backend: str) -> None:
    sweep = _load(f"t4-fault-sweep-{backend}")
    t3 = _load(f"t3-p1-{backend}")
    assert [c.server for c in sweep.configs] == [c.server for c in t3.configs]
    assert sweep.run == t3.run
    assert sweep.cases == _load("t4-fault-sweep-cpu").cases
    partial = next(case for case in t3.cases if case.id == "p5-fault-partial")
    hits = set()
    for case in sweep.cases:
        first, save, corrupt, erase, restore, last = case.steps
        # Same first turn as p5-fault-partial, whose prompt is 6 tokens in the T3 records.
        assert (first, last) == (partial.steps[0], partial.steps[-1])
        assert (save, erase, restore) == (Action("save"), Action("erase"), Action("restore"))
        assert isinstance(corrupt, Corrupt) and corrupt.xor == 255
        section, byte = divmod(2 * LAYERS * SECTION + corrupt.offset, SECTION)
        assert 0 <= section < 2 * LAYERS
        assert byte >= 12 and (byte - 12) % 2 == 1  # high byte of an f16 element
        hits.add(("KV"[section // LAYERS], section % LAYERS))
    assert hits == {(kind, layer) for kind in "KV" for layer in (0, 5, 11, 16, 21)}
