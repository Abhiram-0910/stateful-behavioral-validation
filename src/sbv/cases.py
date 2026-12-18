"""Cases as ordered steps: parsing, the rules between steps, and which turns are replayed."""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

from sbv.errors import ConfigError

MECHANISMS = ("prompt_cache", "batch_split", "context_shift", "restore", "restore_rejected")


@dataclass(frozen=True)
class Complete:
    """Send the conversation so far plus `text`, and generate. With a `reply`, the next turn
    continues from this turn's prompt and the scripted reply instead of the generated tokens."""

    do: ClassVar[str] = "complete"
    text: str
    n_predict: int | None = None  # None means run.n_predict
    expect: tuple[str, ...] = ()
    reply: str | None = None


@dataclass(frozen=True)
class Corrupt:
    """XOR one byte of the saved slot file. A negative offset counts from the end."""

    do: ClassVar[str] = "corrupt"
    offset: int
    xor: int


@dataclass(frozen=True)
class Action:
    """`save`, `erase`, `restart` or `restore`, which take no arguments."""

    do: str


Step = Complete | Corrupt | Action


@dataclass(frozen=True)
class Case:
    id: str
    steps: tuple[Step, ...]


# Required and optional keys of each step, besides `do`.
_KEYS: dict[str, tuple[set[str], set[str]]] = {
    "complete": ({"text"}, {"n_predict", "expect", "reply"}),
    "save": (set(), set()),
    "corrupt": ({"offset", "xor"}, set()),
    "erase": (set(), set()),
    "restart": (set(), set()),
    "restore": (set(), set()),
}


def _check_keys(
    where: str, table: Mapping[str, Any], required: set[str], optional: set[str]
) -> None:
    keys = set(table)
    for kind, names in (("missing", required - keys), ("unknown", keys - required - optional)):
        if names:
            raise ConfigError(f"{kind} key: {', '.join(f'{where}.{n}' for n in sorted(names))}")


def _integer(
    where: str, value: object, lowest: int | None = None, highest: int | None = None
) -> int:
    # Exact type: bool is a subclass of int, and `xor = true` must not mean 1.
    if type(value) is not int:
        raise ConfigError(f"{where}: expected int, got {value!r}")
    if (lowest is not None and value < lowest) or (highest is not None and value > highest):
        bounds = f"at least {lowest}" if highest is None else f"from {lowest} to {highest}"
        raise ConfigError(f"{where}: must be {bounds}, got {value!r}")
    return value


def _expect(where: str, value: object) -> tuple[str, ...]:
    if (
        not isinstance(value, list)
        or any(mechanism not in MECHANISMS for mechanism in value)
        or len(set(value)) != len(value)
    ):
        raise ConfigError(f"{where}: expected distinct values from {MECHANISMS}, got {value!r}")
    return tuple(value)


def _step(where: str, table: object) -> Step:
    if not isinstance(table, dict):
        raise ConfigError(f"{where}: each step must be a table, got {table!r}")
    do = table.get("do")
    if not isinstance(do, str) or do not in _KEYS:
        raise ConfigError(f"{where}.do: expected one of {tuple(_KEYS)}, got {do!r}")
    required, optional = _KEYS[do]
    _check_keys(where, table, {"do", *required}, optional)
    if do == "complete":
        for key in ("text", "reply"):
            if key in table and not isinstance(table[key], str):
                raise ConfigError(f"{where}.{key}: expected str, got {table[key]!r}")
        n_predict = table.get("n_predict")
        return Complete(
            table["text"],
            None if n_predict is None else _integer(f"{where}.n_predict", n_predict, 1),
            _expect(f"{where}.expect", table.get("expect", [])),
            table.get("reply"),
        )
    if do == "corrupt":
        offset = _integer(f"{where}.offset", table["offset"])
        return Corrupt(offset, _integer(f"{where}.xor", table["xor"], 1, 255))
    return Action(do)


def _check_order(case_id: str, steps: Sequence[Step]) -> None:
    for position, first_or_last in (("first", steps[0]), ("last", steps[-1])):
        if not isinstance(first_or_last, Complete):
            message = f"the {position} step must be complete, got {first_or_last.do}"
            raise ConfigError(f"case {case_id}: {message}")
    last = max(i for i, step in enumerate(steps) if isinstance(step, Complete))
    if isinstance(step := steps[last], Complete) and step.reply is not None:
        message = f"step {last} (complete) has a reply, but no later turn would send it"
        raise ConfigError(f"case {case_id}: {message}")
    names = [step.do for step in steps]
    for index, name in enumerate(names):
        if name in ("restore", "corrupt") and "save" not in names[:index]:
            raise ConfigError(f"case {case_id}: step {index} ({name}) needs an earlier save")
        # A save before the restore would overwrite the corrupted file.
        following = (n for n in names[index + 1 :] if n in ("save", "restore"))
        if name == "corrupt" and next(following, None) != "restore":
            message = f"step {index} (corrupt) needs a later restore, with no save between them"
            raise ConfigError(f"case {case_id}: {message}")


def _steps(case_id: str, table: Mapping[str, Any]) -> tuple[Step, ...]:
    name = "turns" if "turns" in table else "steps"
    items = table[name]
    if not isinstance(items, list) or not items:
        raise ConfigError(f"case {case_id}: {name} must be a non-empty list, got {items!r}")
    if name == "turns":
        for turn in items:
            if not isinstance(turn, dict):
                raise ConfigError(f"case {case_id}: each turn must be a table, got {turn!r}")
            _check_keys(f"cases.{case_id}.turns", turn, {"text"}, set())
        items = [{"do": "complete", "text": turn["text"]} for turn in items]
    steps = tuple(_step(f"cases.{case_id}.steps[{i}]", item) for i, item in enumerate(items))
    _check_order(case_id, steps)
    return steps


def _case(table: object) -> Case:
    if not isinstance(table, dict):
        raise ConfigError(f"cases: expected a table, got {table!r}")
    case_id = table.get("id")
    # The id becomes part of a record key and of log and slot filenames.
    if not isinstance(case_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", case_id):
        raise ConfigError(f"cases.id: use letters, digits, '_' and '-', got {case_id!r}")
    _check_keys("cases", table, {"id"}, {"turns", "steps"})
    if "turns" in table and "steps" in table:
        raise ConfigError(f"case {case_id}: give turns or steps, not both")
    if "turns" not in table and "steps" not in table:
        raise ConfigError(f"missing key: cases.{case_id}.turns or cases.{case_id}.steps")
    return Case(case_id, _steps(case_id, table))


def parse_cases(value: object) -> tuple[Case, ...]:
    if not isinstance(value, list) or not value:
        raise ConfigError(f"cases: expected at least one [[cases]] table, got {value!r}")
    cases = tuple(_case(table) for table in value)
    ids = [case.id for case in cases]
    for case_id in ids:
        if ids.count(case_id) > 1:
            raise ConfigError(f"duplicate case id: {case_id}")
    return cases


def replayed_turns(case: Case) -> tuple[int, ...]:
    """Indexes of the turns that run on state: every turn but the first of a server process."""
    replayed = []
    turn = 0
    for index, step in enumerate(case.steps):
        if isinstance(step, Complete):
            if index > 0 and case.steps[index - 1] != Action("restart"):
                replayed.append(turn)
            turn += 1
    return tuple(replayed)
