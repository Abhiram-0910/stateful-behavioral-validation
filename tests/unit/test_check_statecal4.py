"""scripts/check_statecal4.py accepts the round-4 configs and refuses each fault it looks for."""

import re
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import pytest

from sbv.cases import Case, replayed_turns
from sbv.config import Experiment, load_experiment

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/check_statecal4.py"
BACKENDS = ("cpu", "cuda")
# Each round-4 file and the T3 file whose configurations it copies.
STATECAL = {"p1": "t3-p1", "p5": "t3-p1", "p4": "t3-p4", "p2": "t3-p2"}


def _path(name: str) -> Path:
    return ROOT / f"configs/{name}.toml"


def _load(name: str) -> Experiment:
    return load_experiment(_path(name), ROOT / "scripts/models.tsv")


def _check(*paths: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *map(str, paths)], capture_output=True, text=True, check=False
    )


def _fitting(case_id: str) -> bool:
    return int(sha256(case_id.encode()).hexdigest()[0], 16) % 2 == 0


def _steps(case: Case) -> tuple[str, ...]:
    return tuple(step.do for step in case.steps if step.do != "corrupt")


def test_round_4_configs_pass() -> None:
    result = _check()
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("backend", BACKENDS)
def test_configurations_and_step_patterns_are_t3s(backend: str) -> None:
    for base in sorted(set(STATECAL.values())):
        t3 = _load(f"{base}-{backend}")
        covered = set()
        for probe in (p for p, b in STATECAL.items() if b == base):
            statecal = _load(f"t4-statecal4-{probe}-{backend}")
            assert [c.id for c in statecal.configs] == [c.id for c in t3.configs]
            assert (statecal.run, statecal.engine, statecal.model) == (t3.run, t3.engine, t3.model)
            covered |= {_steps(case) for case in statecal.cases}
        assert covered == {_steps(case) for case in t3.cases if replayed_turns(case)}


@pytest.mark.parametrize("probe", STATECAL)
def test_cpu_and_cuda_hold_the_same_cases(probe: str) -> None:
    assert _load(f"t4-statecal4-{probe}-cpu").cases == _load(f"t4-statecal4-{probe}-cuda").cases


def _blocks(name: str = "t4-statecal4-p2-cpu") -> tuple[str, list[str]]:
    head, *cases = _path(name).read_text().split("[[cases]]\n")
    return head, cases


def _write(path: Path, head: str, cases: list[str]) -> Path:
    path.write_text(head + "".join("[[cases]]\n" + case for case in cases))
    return path


def _id(case: str) -> str:
    match = re.search(r'id = "([^"]+)"', case)
    assert match
    return match[1]


def test_refuses_a_text_in_both_halves(tmp_path: Path) -> None:
    head, cases = _blocks()
    fitting = next(case for case in cases if _fitting(_id(case)))
    index = next(i for i, case in enumerate(cases) if not _fitting(_id(case)))
    cases[index] = fitting.replace(_id(fitting), _id(cases[index]))
    result = _check(_write(tmp_path / "crossed.toml", head, cases))
    assert result.returncode == 1
    assert "both halves" in result.stderr
    assert _id(fitting) in result.stderr


# A run with 4 matching sets needs 200 per half; p4, with 12, needs 100.
@pytest.mark.parametrize(("probe", "minimum"), [("p1", 200), ("p5", 200), ("p2", 200), ("p4", 100)])
@pytest.mark.parametrize("fitting", [True, False])
def test_refuses_a_set_below_its_minimum(
    tmp_path: Path, probe: str, minimum: int, fitting: bool
) -> None:
    head, cases = _blocks(f"t4-statecal4-{probe}-cpu")
    steps = _steps(_load(f"t4-statecal4-{probe}-cpu").cases[0])
    pattern = [case for case in cases if tuple(re.findall(r'do = "(\w+)"', case)) == steps]
    half = [case for case in pattern if _fitting(_id(case)) == fitting]
    path = tmp_path / "small.toml"

    enough = [case for case in cases if case not in half[minimum:]]
    assert _check(_write(path, head, enough)).returncode == 0

    result = _check(_write(path, head, [case for case in enough if case != half[0]]))
    assert result.returncode == 1
    assert f"{minimum - 1} {'fitting' if fitting else 'held-out'}" in result.stderr
    assert f"below {minimum}" in result.stderr


def test_counts_repeated_prompts_once(tmp_path: Path) -> None:
    head, cases = _blocks()
    fitting = [i for i, case in enumerate(cases) if _fitting(_id(case))]
    for index in fitting[1:]:
        cases[index] = cases[fitting[0]].replace(_id(cases[fitting[0]]), _id(cases[index]))
    result = _check(_write(tmp_path / "repeated.toml", head, cases))
    assert result.returncode == 1
    assert " 1 fitting" in result.stderr


def test_refuses_text_from_an_earlier_round(tmp_path: Path) -> None:
    old = _load("t3-p2-cpu").cases[0].steps[0]
    head, cases = _blocks()
    cases[0] = re.sub(r'text = "[^"\\]*(?:\\.[^"\\]*)*"', f'text = "{old.text}"', cases[0], count=1)  # type: ignore[union-attr]
    result = _check(_write(tmp_path / "stale.toml", head, cases))
    assert result.returncode == 1
    assert "t3-p2-cpu.toml" in result.stderr
