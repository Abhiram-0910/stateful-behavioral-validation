"""The committed T1 experiment files load and are what the acceptance runs assume."""

from pathlib import Path

import pytest

from sbv.config import load_experiment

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
