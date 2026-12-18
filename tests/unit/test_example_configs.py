"""The committed T1 and T3 experiment files load and are what the acceptance runs assume."""

import dataclasses
from pathlib import Path

import pytest

from sbv.cases import Complete, Corrupt
from sbv.config import Experiment, load_experiment
from sbv.store import work_plan

ROOT = Path(__file__).resolve().parents[2]
BACKENDS = {"cpu": ("none", 0), "cuda": ("CUDA0", "all")}


@pytest.mark.parametrize("backend", BACKENDS)
def test_t1_config(backend: str) -> None:
    experiment = load_experiment(ROOT / f"configs/t1-{backend}.toml", ROOT / "scripts/models.tsv")
    assert experiment.engine.backend == backend
    assert [c.server.flash_attn for c in experiment.configs] == ["off", "on"]
    for config in experiment.configs:
        assert (config.server.device, config.server.gpu_layers) == BACKENDS[backend]
    assert experiment.run.repeats == 2
    assert len(experiment.cases) >= 8


def test_both_backends_send_the_same_cases() -> None:
    cpu, cuda = (
        load_experiment(ROOT / f"configs/t1-{b}.toml", ROOT / "scripts/models.tsv")
        for b in BACKENDS
    )
    assert cpu.cases == cuda.cases
    assert cpu.run == cuda.run


# Copied from the manifests of the T1 acceptance runs runs/cpu-a and runs/cuda-a.
T1_IDENTITY = {
    "cpu": (
        "8f5a13728d72d23d8ab47246149c9b0b1fd458d9cac0012e481adfffecaa85f0",
        ["e8b5dfe12d37f02b", "a7bbb54a951ffbf1"],
    ),
    "cuda": (
        "dd8446d1336a5f162851ffa3f86102432c9615f9347715b02ce565a197d3e0ba",
        ["a2b483ba7fbf8a79", "908265cf63789d8c"],
    ),
}


@pytest.mark.parametrize("backend", BACKENDS)
def test_t1_digests_and_config_ids_are_unchanged(backend: str) -> None:
    experiment = load_experiment(ROOT / f"configs/t1-{backend}.toml", ROOT / "scripts/models.tsv")
    assert (experiment.digest, [c.id for c in experiment.configs]) == T1_IDENTITY[backend]


@pytest.mark.parametrize("backend", BACKENDS)
def test_t1_work_plan_is_unchanged(backend: str) -> None:
    experiment = load_experiment(ROOT / f"configs/t1-{backend}.toml", ROOT / "scripts/models.tsv")
    assert work_plan(experiment) == tuple(
        f"{config.id}:{case.id}:{repeat}"
        for config in experiment.configs
        for case in experiment.cases
        for repeat in range(experiment.run.repeats)
    )


T3 = ("p1", "p2", "p4")


def load(name: str) -> Experiment:
    return load_experiment(ROOT / f"configs/{name}.toml", ROOT / "scripts/models.tsv")


@pytest.mark.parametrize("probe", T3)
def test_t3_backends_differ_only_in_backend_device_and_gpu_layers(probe: str) -> None:
    cpu, cuda = (load(f"t3-{probe}-{b}") for b in BACKENDS)
    assert (cpu.engine.backend, cuda.engine.backend) == ("cpu", "cuda")
    assert (cpu.run, cpu.model, cpu.cases) == (cuda.run, cuda.model, cuda.cases)
    assert len(cpu.configs) == len(cuda.configs)
    for a, b in zip(cpu.configs, cuda.configs, strict=True):
        assert (a.server.device, a.server.gpu_layers) == BACKENDS["cpu"]
        assert (b.server.device, b.server.gpu_layers) == BACKENDS["cuda"]
        moved = dataclasses.replace(b.server, device=a.server.device, gpu_layers=0)
        assert moved == a.server


def axes(experiment: Experiment) -> list[tuple[str, str, str]]:
    return [
        (c.server.flash_attn, c.server.cache_type_k, c.server.cache_type_v)
        for c in experiment.configs
    ]


def test_t3_axes_follow_the_plan() -> None:
    assert axes(load("t3-p1-cpu")) == [("off", "f16", "f16"), ("on", "f16", "f16")]
    assert sorted(axes(load("t3-p4-cpu"))) == sorted(
        ("on", k, v) for k in ("f16", "q8_0") for v in ("f16", "q8_0")
    )
    assert sorted(axes(load("t3-p2-cpu"))) == [("off", "f16", "f16"), ("off", "q8_0", "f16")]


def test_t3_shared_server_settings() -> None:
    for probe in T3:
        for config in load(f"t3-{probe}-cpu").configs:
            server = config.server
            assert (server.parallel, server.cache_ram, server.cache_reuse) == (1, 0, 0)
            assert (server.ctx_checkpoints, server.cache_prompt) == (0, True)
    p2 = load("t3-p2-cpu").configs[0].server
    assert (p2.ctx_size, p2.batch_size, p2.ubatch_size, p2.context_shift) == (512, 128, 32, True)
    assert load("t3-p1-cpu").configs[0].server.context_shift is False


def test_t3_cases_follow_the_plan() -> None:
    p1, p4 = load("t3-p1-cpu"), load("t3-p4-cpu")
    assert [c.id for c in p1.cases] == [
        "p1-chat", "p1-story", "p5-erase", "p5-restart",
        "p5-fault-header", "p5-fault-payload", "p5-fault-partial",
    ]  # fmt: skip
    assert [c.id for c in p4.cases] == ["p1-chat", "p1-story", "p5-restart"]
    assert [c.id for c in load("t3-p2-cpu").cases] == ["p2-growth"]
    for experiment in (p1, p4):
        assert (experiment.run.repeats, experiment.run.n_predict, experiment.run.n_probs) == (
            1,
            64,
            10,
        )
        for case in experiment.cases:
            first = case.steps[0]
            assert isinstance(first, Complete)
            assert first.n_predict == (1 if case.id == "p5-fault-partial" else 8)
            if case.id.startswith("p5-fault"):
                assert all(not getattr(s, "expect", ()) for s in case.steps)


# "The three primary colours are" with BOS, from the real /tokenize of TinyLlama.
PARTIAL_PROMPT_TOKENS = 6


def test_t3_fault_offsets() -> None:
    cases = {case.id: case for case in load("t3-p1-cpu").cases}
    faults = {
        name: [s for s in cases[name].steps if isinstance(s, Corrupt)]
        for name in ("p5-fault-header", "p5-fault-payload", "p5-fault-partial")
    }
    assert faults == {
        "p5-fault-header": [Corrupt(0, 255)],
        "p5-fault-payload": [Corrupt(-1, 255)],
        "p5-fault-partial": [Corrupt(-(512 * PARTIAL_PROMPT_TOKENS + 12), 255)],
    }


def test_t3_p2_turns() -> None:
    (case,) = load("t3-p2-cpu").cases
    turns = [s for s in case.steps if isinstance(s, Complete)]
    assert [t.n_predict for t in turns] == [16, 16, 200]
    assert [t.expect for t in turns] == [
        (),
        ("prompt_cache", "batch_split"),
        ("prompt_cache", "context_shift"),
    ]


@pytest.mark.parametrize("name", [f"t3-{p}-{b}" for p in T3 for b in BACKENDS])
def test_t3_work_plan_has_a_replay_after_each_stateful_record(name: str) -> None:
    experiment = load(name)
    plan = work_plan(experiment)
    stateful = [key for key in plan if key.count(":") == 2]
    assert len(stateful) == len(experiment.configs) * len(experiment.cases)
    assert all(key.count(":") == 3 for key in set(plan) - set(stateful))


@pytest.mark.parametrize("name", [f"t3-{p}-{b}" for p in ("p1", "p4") for b in BACKENDS])
def test_t3_every_turn_but_the_last_has_a_scripted_reply(name: str) -> None:
    # Scripted replies keep each turn's prompt independent of what earlier turns generated,
    # so cross-config pairs stay comparable.
    for case in load(name).cases:
        turns = [s for s in case.steps if isinstance(s, Complete)]
        assert all(t.reply for t in turns[:-1]), case.id
        assert turns[-1].reply is None, case.id


def test_t3_p2_has_no_scripted_reply() -> None:
    (case,) = load("t3-p2-cpu").cases
    assert all(s.reply is None for s in case.steps if isinstance(s, Complete))
