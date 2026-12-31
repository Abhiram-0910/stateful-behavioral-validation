"""The fault population configs hold the pre-registered faults, prompts and twins (T4 spec)."""

import re
import tomllib
from collections import defaultdict
from pathlib import Path
from typing import Any

import pytest

from sbv.cases import Corrupt
from sbv.config import Experiment, load_experiment

ROOT = Path(__file__).resolve().parents[2]
OWN = "t4-fault-population-"
LAYERS = (0, 5, 11, 16, 21)
CODES = [100 + layer for layer in LAYERS] + [200 + layer for layer in LAYERS]
ID = re.compile(r"p(\d+)-n(\d+)-(\d\d)")


def _load(name: str) -> Experiment:
    return load_experiment(ROOT / f"configs/{name}.toml", ROOT / "scripts/models.tsv")


def _offset(code: int, cells: int) -> int:
    size = 12 + 512 * cells
    layer, sections = code % 100, 44 if code < 200 else 22
    return -(sections - layer) * size + 12 + 1737


def _texts(steps: list[dict[str, Any]]) -> list[str]:
    return [s[f] for s in steps for f in ("text", "reply") if isinstance(s.get(f), str)]


def _shingles(text: str) -> set[tuple[str, ...]]:
    words = re.findall(r"[a-z0-9']+", text.lower())
    return {tuple(words[i : i + 5]) for i in range(len(words) - 4)}


@pytest.mark.parametrize("backend", ["cpu", "cuda"])
def test_faults_prompts_and_twins(backend: str) -> None:
    population, sweep = _load(f"{OWN}{backend}"), _load(f"t4-fault-sweep-{backend}")
    assert [c.id for c in population.configs] == [c.id for c in sweep.configs]
    assert (population.run, population.engine, population.model) == (
        sweep.run,
        sweep.engine,
        sweep.model,
    )
    by_prompt: dict[str, dict[int, Any]] = defaultdict(dict)
    for case in population.cases:
        match = ID.fullmatch(case.id)
        assert match, case.id
        code, cells, prompt = int(match[1]), int(match[2]), match[3]
        assert cells >= 4  # byte 1737 is inside 512 * cells of data, and cell 3 < cells
        corrupt = [s for s in case.steps if isinstance(s, Corrupt)]
        if code == 900:
            assert not corrupt
        else:
            assert [(c.offset, c.xor) for c in corrupt] == [(_offset(code, cells), 255)]
        by_prompt[prompt][code] = case
    assert len(by_prompt) == 48
    for cases in by_prompt.values():
        assert sorted(cases) == [*CODES, 900]
        twin = cases[900].steps
        for code in CODES:
            assert tuple(s for s in cases[code].steps if not isinstance(s, Corrupt)) == twin


def test_cpu_and_cuda_share_cases() -> None:
    assert _load(f"{OWN}cpu").cases == _load(f"{OWN}cuda").cases


def test_sweep_offsets_are_the_six_cell_case() -> None:
    sweep = {case.id: case for case in _load("t4-fault-sweep-cpu").cases}
    for code in CODES:
        kind = "k" if code < 200 else "v"
        (corrupt,) = [
            s for s in sweep[f"fault-{kind}-l{code % 100:02d}"].steps if isinstance(s, Corrupt)
        ]
        assert corrupt.offset == _offset(code, 6)


def test_prompts_are_fresh() -> None:
    ours: set[str] = set()
    for case in tomllib.loads((ROOT / f"configs/{OWN}cpu.toml").read_text())["cases"]:
        ours.update(_texts(case["steps"]))
    used: set[str] = set()
    for path in sorted((ROOT / "configs").glob("*.toml")):
        if not path.name.startswith(OWN):
            for case in tomllib.loads(path.read_text()).get("cases", []):
                used.update(_texts(case.get("steps", case.get("turns", []))))
    assert not ours & used
    used_shingles = set().union(*map(_shingles, used))
    assert not set().union(*map(_shingles, ours)) & used_shingles
