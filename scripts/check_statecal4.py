"""Check the round-4 state-calibration configs before a run.

Usage: uv run python scripts/check_statecal4.py [CONFIG ...]

Without arguments it checks every configs/t4-statecal4-*.toml. It prints each matching set with
its planned pairs per half, and exits 1 if
- a text or reply occurs in both halves of one backend's files,
- a matching set has too few distinct prompts in either half: 200 in a run with at most 4
  matching sets, where few held-out pairs decide D24, and 100 (the T4 spec) in a larger run, or
- a text or reply occurs in any other file in configs/.

A matching set is a configuration, a step pattern, a turn index and that turn's n_predict. These
are planned pairs: a run can still exclude some of them, so count the eligible ones after it.
"""

import sys
from collections import defaultdict
from collections.abc import Iterator
from hashlib import sha256
from pathlib import Path

from sbv.cases import Case, Complete, replayed_turns
from sbv.config import Experiment, load_experiment

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "scripts/models.tsv"
# The fewest pairs per half, for a run with at most SMALL_RUN matching sets and for a larger one.
SMALL_RUN = 4
MINIMUM_SMALL, MINIMUM = 200, 100
HALVES = ("fitting", "held-out")
# Step pattern, turn index, n_predict. One file's configurations all hold the same cases.
SetKey = tuple[tuple[str, ...], int, int]


def half(case_id: str) -> str:
    return HALVES[int(sha256(case_id.encode()).hexdigest()[0], 16) % 2]


def turns(case: Case) -> list[Complete]:
    return [step for step in case.steps if isinstance(step, Complete)]


def texts(case: Case) -> Iterator[str]:
    for turn in turns(case):
        yield turn.text.strip()
        if turn.reply is not None:
            yield turn.reply.strip()


def planned_sets(experiment: Experiment) -> dict[SetKey, dict[str, set[tuple[str, ...]]]]:
    """The distinct prompts of each matching set's fitting and held-out halves."""
    sets: dict[SetKey, dict[str, set[tuple[str, ...]]]] = {}
    for case in experiment.cases:
        steps = tuple(step.do for step in case.steps if step.do != "corrupt")
        for index in replayed_turns(case):
            history = turns(case)[: index + 1]
            key = steps, index, history[-1].n_predict or experiment.run.n_predict
            prompt = tuple(part for turn in history for part in (turn.text, turn.reply or ""))
            halves = sets.setdefault(key, {name: set() for name in HALVES})
            halves[half(case.id)].add(prompt[:-1])
    return sets


def small_sets(name: str, experiment: Experiment) -> Iterator[str]:
    print(f"{name}: {len(experiment.cases)} cases, {len(experiment.configs)} configs")
    sets = planned_sets(experiment)
    small = len(experiment.configs) * len(sets) <= SMALL_RUN
    minimum = MINIMUM_SMALL if small else MINIMUM
    for (steps, index, length), prompts in sets.items():
        fitting, held_out = (len(prompts[half_name]) for half_name in HALVES)
        line = f"turn {index} n_predict {length}: {fitting} fitting, {held_out} held-out"
        print(f"  {len(experiment.configs)} x {','.join(steps)} {line}")
        if min(fitting, held_out) < minimum:
            yield f"{name}: {','.join(steps)} {line}, below {minimum} in a half"


def reused_texts(ours: set[str]) -> Iterator[str]:
    for path in sorted((ROOT / "configs").glob("*.toml")):
        if path.name.startswith("t4-statecal4-"):
            continue
        for case in load_experiment(path, MODELS).cases:
            if reused := ours & set(texts(case)):
                yield f"{path.name}: {case.id} already has {min(reused)[:60]!r}"


def check(paths: list[Path]) -> list[str]:
    problems: list[str] = []
    # Per backend, the cases that hold each text.
    owners: dict[tuple[str, str], set[str]] = defaultdict(set)
    for path in paths:
        experiment = load_experiment(path, MODELS)
        problems += small_sets(path.name, experiment)
        for case in experiment.cases:
            for text in texts(case):
                owners[experiment.engine.backend, text].add(case.id)
    for (backend, text), ids in owners.items():
        if len({half(case_id) for case_id in ids}) > 1:
            problems.append(f"{backend}: {sorted(ids)} share a text in both halves: {text[:60]!r}")
    return problems + list(reused_texts({text for _, text in owners}))


def main() -> int:
    paths = [Path(arg) for arg in sys.argv[1:]]
    paths = paths or sorted((ROOT / "configs").glob("t4-statecal4-*.toml"))
    if not paths:
        print("error: no configs/t4-statecal4-*.toml", file=sys.stderr)
        return 1
    problems = check(paths)
    for problem in problems:
        print(f"error: {problem}", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
