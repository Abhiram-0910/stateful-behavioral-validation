"""The T4 state-calibration files hold a healthy run of every T3 replay pattern (round 3, D25)."""

from collections import Counter
from hashlib import sha256
from pathlib import Path

import pytest

from sbv.cases import Case, Complete, Corrupt, replayed_turns
from sbv.config import Experiment, load_experiment

ROOT = Path(__file__).resolve().parents[2]
BACKENDS = ("cpu", "cuda")
# Each state-calibration file and the T3 file whose configurations it copies.
STATECAL = {"p1": "t3-p1", "p5": "t3-p1", "p4": "t3-p4", "p2": "t3-p2"}
CASES_PER_PATTERN = 48
Pattern = tuple[tuple[str, int | None, bool], ...]


def _load(name: str) -> Experiment:
    return load_experiment(ROOT / f"configs/{name}.toml", ROOT / "scripts/models.tsv")


def _fitting(case_id: str) -> bool:
    return int(sha256(case_id.encode()).hexdigest()[0], 16) % 2 == 0


def _pattern(case: Case, n_predict: int) -> Pattern:
    """Step kinds, each turn's n_predict and whether it has a scripted reply. A corrupt step is
    the fault under test, so a fault case's healthy pattern is its pattern without it."""
    return tuple(
        (step.do, step.n_predict or n_predict, step.reply is not None)
        if isinstance(step, Complete)
        else (step.do, None, False)
        for step in case.steps
        if not isinstance(step, Corrupt)
    )


def _texts(case: Case) -> list[str]:
    return [
        text
        for step in case.steps
        if isinstance(step, Complete)
        for text in (step.text, step.reply)
        if text is not None
    ]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("probe", STATECAL)
def test_statecal_copies_the_t3_configurations(probe: str, backend: str) -> None:
    statecal, t3 = _load(f"t4-statecal-{probe}-{backend}"), _load(f"{STATECAL[probe]}-{backend}")
    assert [c.id for c in statecal.configs] == [c.id for c in t3.configs]
    assert (statecal.run, statecal.engine, statecal.model) == (t3.run, t3.engine, t3.model)


@pytest.mark.parametrize("probe", STATECAL)
def test_cpu_and_cuda_hold_the_same_cases(probe: str) -> None:
    assert _load(f"t4-statecal-{probe}-cpu").cases == _load(f"t4-statecal-{probe}-cuda").cases


@pytest.mark.parametrize("backend", BACKENDS)
def test_every_t3_replay_pattern_is_calibrated(backend: str) -> None:
    for base in sorted(set(STATECAL.values())):
        t3 = _load(f"{base}-{backend}")
        patterns: dict[Pattern, list[str]] = {}
        for probe in (p for p, b in STATECAL.items() if b == base):
            statecal = _load(f"t4-statecal-{probe}-{backend}")
            for case in statecal.cases:
                patterns.setdefault(_pattern(case, statecal.run.n_predict), []).append(case.id)
        needed = {_pattern(case, t3.run.n_predict) for case in t3.cases if replayed_turns(case)}
        assert needed <= patterns.keys(), f"{base}: {needed - patterns.keys()}"
        for pattern, ids in patterns.items():
            assert pattern in needed, f"{base}: {pattern} is not a T3 pattern"
            assert len(ids) == CASES_PER_PATTERN, f"{base}: {pattern}"
            assert sum(map(_fitting, ids)) == CASES_PER_PATTERN // 2, f"{base}: {pattern}"


@pytest.mark.parametrize("probe", STATECAL)
def test_statecal_text_is_fresh_and_distinct(probe: str) -> None:
    statecal = _load(f"t4-statecal-{probe}-cpu")
    t3_texts = {
        text
        for name in ("t3-p1-cpu", "t3-p4-cpu", "t3-p2-cpu")
        for case in _load(name).cases
        for text in _texts(case)
    }
    assert not t3_texts & {text for case in statecal.cases for text in _texts(case)}
    by_pattern = Counter(
        (_pattern(case, statecal.run.n_predict), tuple(_texts(case))) for case in statecal.cases
    )
    assert max(by_pattern.values()) == 1, "a pattern repeats a case's texts"
