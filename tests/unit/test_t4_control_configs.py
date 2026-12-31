"""The T4 bit-flip and fault-baseline configs differ from their sources only where they must."""

from pathlib import Path

import pytest

from sbv.cases import Corrupt
from sbv.config import Experiment, load_experiment

ROOT = Path(__file__).resolve().parents[2]
FLIPS = {"orig": "Q4_K_M", **{f"k{k}": f"Q4_K_M-flip-blk11-attn_v-k{k}" for k in (1, 8, 64)}}


def _load(name: str) -> Experiment:
    return load_experiment(ROOT / f"configs/{name}.toml", ROOT / "scripts/models.tsv")


@pytest.mark.parametrize("backend", ["cpu", "cuda"])
@pytest.mark.parametrize("name", FLIPS)
def test_bitflip_config_is_first_calibration_config(backend: str, name: str) -> None:
    calibration, flip = _load(f"t4-calib-p1-{backend}"), _load(f"t4-bitflip-{name}-{backend}")
    assert flip.model.quant == FLIPS[name]
    assert [c.server for c in flip.configs] == [calibration.configs[0].server]
    assert (flip.run, flip.engine, flip.cases) == (
        calibration.run,
        calibration.engine,
        calibration.cases,
    )


@pytest.mark.parametrize("backend", ["cpu", "cuda"])
def test_fault_baseline_is_sweep_case_without_corrupt(backend: str) -> None:
    sweep, baseline = _load(f"t4-fault-sweep-{backend}"), _load(f"t4-fault-baseline-{backend}")
    assert [c.id for c in baseline.configs] == [c.id for c in sweep.configs]
    (case,) = baseline.cases
    for fault in sweep.cases:
        assert tuple(s for s in fault.steps if not isinstance(s, Corrupt)) == case.steps
