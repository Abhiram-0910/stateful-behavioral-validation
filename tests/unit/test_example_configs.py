"""The committed T1 experiment files load and are what the acceptance runs assume."""

from pathlib import Path

import pytest

from sbv.config import load_experiment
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
