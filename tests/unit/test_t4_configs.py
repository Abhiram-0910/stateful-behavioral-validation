"""The T4 calibration files hold what the spec's matching rule needs for every T3 pair."""

import dataclasses
from hashlib import sha256
from pathlib import Path

import pytest

from sbv.cases import Action, Complete, Corrupt
from sbv.config import Experiment, ServerSettings, load_experiment

ROOT = Path(__file__).resolve().parents[2]
BACKENDS = {"cpu": ("none", 0), "cuda": ("CUDA0", "all")}
CALIBRATIONS = ("p1", "p4")
UBATCHES = {512, 64, 16}
Contrast = frozenset[tuple[str, frozenset[object]]]


def _load(name: str) -> Experiment:
    return load_experiment(ROOT / f"configs/{name}.toml", ROOT / "scripts/models.tsv")


def _fitting(case_id: str) -> bool:
    return int(sha256(case_id.encode()).hexdigest()[0], 16) % 2 == 0


def _contrast(a: ServerSettings, b: ServerSettings) -> Contrast:
    left, right = dataclasses.asdict(a), dataclasses.asdict(b)
    return frozenset(
        (field, frozenset((value, right[field])))
        for field, value in left.items()
        if value != right[field]
    )


def _kv(server: ServerSettings) -> tuple[str, str, str]:
    return server.flash_attn, server.cache_type_k, server.cache_type_v


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("probe", CALIBRATIONS)
def test_calibration_cases(backend: str, probe: str) -> None:
    experiment = _load(f"t4-calib-{probe}-{backend}")
    reference = _load("t4-calib-p1-cpu")
    assert experiment.cases == reference.cases
    assert experiment.run == _load(f"t3-p1-{backend}").run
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
def test_calibration_fixes_every_other_field_as_t3(backend: str) -> None:
    # The cache is off as in a T3 replay; pairs are matched only on fields that vary in a run.
    t3 = dataclasses.asdict(_load(f"t3-p1-{backend}").configs[0].server) | {"cache_prompt": False}
    varied = {"flash_attn", "cache_type_k", "cache_type_v", "ubatch_size"}
    for probe in CALIBRATIONS:
        for config in _load(f"t4-calib-{probe}-{backend}").configs:
            server = dataclasses.asdict(config.server)
            assert {k: v for k, v in server.items() if k not in varied} == {
                k: v for k, v in t3.items() if k not in varied
            }
            assert server["ubatch_size"] in UBATCHES


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("probe", ["p1", "p2", "p4"])
def test_one_calibration_run_covers_each_t3_pair(backend: str, probe: str) -> None:
    servers = [
        [c.server for c in _load(f"t4-calib-{name}-{backend}").configs] for name in CALIBRATIONS
    ]
    t3 = [c.server for c in _load(f"t3-{probe}-{backend}").configs]
    for server in t3:
        # A replay pair needs every ubatch contrast with the probe's FA and K/V types.
        assert any(
            {s.ubatch_size for s in run if _kv(s) == _kv(server)} == UBATCHES for run in servers
        ), _kv(server)
        # A cross-config pair needs the same contrast, at the T3 ubatch, in one run.
        wanted = _contrast(t3[0], server)
        if wanted:
            assert any(
                _contrast(a, b) == wanted and a.ubatch_size == 512
                for run in servers
                for a in run
                for b in run
            ), wanted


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
