"""Cases as steps: the turns shorthand, every rule between steps, and the replayed turns."""

import tomllib
from pathlib import Path
from typing import Any

import pytest

from sbv.cases import Action, Case, Complete, Corrupt, parse_cases, replayed_turns
from sbv.config import load_experiment
from sbv.errors import ConfigError

ROOT = Path(__file__).resolve().parents[2]
COMPLETE = {"do": "complete", "text": "a"}


def steps(*items: dict[str, Any]) -> Case:
    (case,) = parse_cases([{"id": "c", "steps": list(items)}])
    return case


def step(**table: Any) -> dict[str, Any]:
    return table


def sequence(order: list[str]) -> list[dict[str, Any]]:
    arguments: dict[str, dict[str, Any]] = {
        "complete": {"text": "a"},
        "corrupt": {"offset": 0, "xor": 1},
    }
    return [{"do": do, **arguments.get(do, {})} for do in order]


def test_turns_are_complete_steps() -> None:
    (case,) = parse_cases([{"id": "c", "turns": [{"text": "a"}, {"text": "b"}]}])
    assert case == Case("c", (Complete("a"), Complete("b")))
    assert case == steps(COMPLETE, step(do="complete", text="b"))


def test_every_step_kind_is_parsed() -> None:
    case = steps(
        step(do="complete", text="a", n_predict=8),
        step(do="save"),
        step(do="corrupt", offset=-1, xor=255),
        step(do="erase"),
        step(do="restart"),
        step(do="restore"),
        step(do="complete", text="b", expect=["restore", "prompt_cache"]),
    )
    assert case.steps == (
        Complete("a", n_predict=8),
        Action("save"),
        Corrupt(offset=-1, xor=255),
        Action("erase"),
        Action("restart"),
        Action("restore"),
        Complete("b", expect=("restore", "prompt_cache")),
    )
    assert [s.do for s in case.steps] == [
        "complete", "save", "corrupt", "erase", "restart", "restore", "complete",
    ]  # fmt: skip


@pytest.mark.parametrize("backend", ["cpu", "cuda"])
def test_t1_files_give_the_same_cases_as_before(backend: str) -> None:
    path = ROOT / f"configs/t1-{backend}.toml"
    tables = tomllib.loads(path.read_text())["cases"]
    expected = tuple(
        Case(table["id"], tuple(Complete(turn["text"]) for turn in table["turns"]))
        for table in tables
    )
    assert load_experiment(path, ROOT / "scripts/models.tsv").cases == expected


@pytest.mark.parametrize(
    ("table", "message"),
    [
        ({"id": "c", "turns": [{"text": "a"}], "steps": [COMPLETE]}, "c: give turns or steps"),
        ({"id": "c"}, r"missing key: cases\.c\.turns or cases\.c\.steps"),
        ({"id": "c", "steps": []}, r"c: steps must be a non-empty list, got \[\]"),
        ({"id": "c", "steps": COMPLETE}, "c: steps must be a non-empty list"),
        ({"id": "c", "turns": [{"text": "a", "do": "save"}]}, r"unknown key: cases\.c\.turns\.do"),
        ({"id": "c", "steps": [COMPLETE], "repeat": 2}, r"unknown key: cases\.repeat"),
    ],
)
def test_bad_case_tables_are_rejected(table: dict[str, Any], message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        parse_cases([table])


@pytest.mark.parametrize(
    ("bad", "message"),
    [
        ("save", r"steps\[1\]: each step must be a table, got 'save'"),
        (step(text="a"), r"steps\[1\]\.do: expected one of .*, got None"),
        (step(do="rewind"), r"steps\[1\]\.do: expected one of .*, got 'rewind'"),
        (step(do=["save"]), r"steps\[1\]\.do: .*got \['save'\]"),
        (step(do="complete"), r"missing key: cases\.c\.steps\[1\]\.text"),
        (step(do="complete", text=3), r"steps\[1\]\.text: expected str, got 3"),
        (step(do="complete", text="a", n_predict=0), r"n_predict: must be at least 1, got 0"),
        (step(do="complete", text="a", n_predict=True), r"n_predict: expected int, got True"),
        (step(do="complete", text="a", n_predict="8"), r"n_predict: expected int, got '8'"),
        (step(do="complete", text="a", expect="restore"), r"expect: .*got 'restore'"),
        (step(do="complete", text="a", expect=["cache"]), r"expect: .*got \['cache'\]"),
        (step(do="complete", text="a", expect=["restore", "restore"]), r"expect: .*'restore'\]"),
        (step(do="complete", text="a", seed=1), r"unknown key: cases\.c\.steps\[1\]\.seed"),
        (step(do="save", filename="x.slot"), r"unknown key: cases\.c\.steps\[1\]\.filename"),
        (step(do="restart", expect=["restore"]), r"unknown key: .*steps\[1\]\.expect"),
        (step(do="corrupt", xor=1), r"missing key: cases\.c\.steps\[1\]\.offset"),
        (step(do="corrupt", offset=0), r"missing key: cases\.c\.steps\[1\]\.xor"),
        (step(do="corrupt", offset=1.5, xor=1), r"offset: expected int, got 1\.5"),
        (step(do="corrupt", offset=True, xor=1), r"offset: expected int, got True"),
        (step(do="corrupt", offset=0, xor=0), r"xor: must be from 1 to 255, got 0"),
        (step(do="corrupt", offset=0, xor=256), r"xor: must be from 1 to 255, got 256"),
    ],
)
def test_each_bad_step_is_named(bad: Any, message: str) -> None:
    # Placed between a save and a restore, so only the step itself can be wrong.
    with pytest.raises(ConfigError, match=message):
        steps(COMPLETE, bad, step(do="save"), step(do="restore"), COMPLETE)


@pytest.mark.parametrize(
    ("order", "message"),
    [
        (["save", "complete"], r"case c: the first step must be complete, got save"),
        (["complete", "save"], r"case c: the last step must be complete, got save"),
        (["complete", "restore", "complete"], r"case c: step 1 \(restore\) needs an earlier save"),
        (
            ["complete", "corrupt", "save", "restore", "complete"],
            r"case c: step 1 \(corrupt\) needs an earlier save",
        ),
        (
            ["complete", "save", "corrupt", "complete"],
            r"case c: step 2 \(corrupt\) needs a later restore",
        ),
        (
            # The second save would overwrite the corrupted file before the restore reads it.
            ["complete", "save", "corrupt", "save", "restore", "complete"],
            r"case c: step 2 \(corrupt\) needs a later restore, with no save between them",
        ),
    ],
)
def test_each_bad_order_is_named(order: list[str], message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        steps(*sequence(order))


@pytest.mark.parametrize(
    "order",
    [
        ["complete", "save", "corrupt", "restore", "complete"],
        ["complete", "save", "corrupt", "corrupt", "erase", "restore", "complete"],
        ["complete", "save", "corrupt", "restore", "save", "restore", "complete"],
    ],
)
def test_a_corrupt_followed_by_its_restore_is_accepted(order: list[str]) -> None:
    assert [s.do for s in steps(*sequence(order)).steps] == order


@pytest.mark.parametrize(
    ("order", "replayed"),
    [
        (["complete"], ()),
        (["complete", "complete", "complete"], (1, 2)),
        (["complete", "save", "erase", "restore", "complete"], (1,)),
        (["complete", "save", "restart", "restore", "complete"], (1,)),
        (["complete", "save", "corrupt", "erase", "restore", "complete"], (1,)),
        (["complete", "restart", "complete", "complete"], (2,)),
        (["complete", "erase", "complete"], (1,)),
    ],
)
def test_replayed_turns(order: list[str], replayed: tuple[int, ...]) -> None:
    assert replayed_turns(steps(*sequence(order))) == replayed


def test_a_complete_step_may_have_a_scripted_reply() -> None:
    case = steps(step(do="complete", text="a", reply="r"), step(do="complete", text="b"))
    assert case.steps == (Complete("a", reply="r"), Complete("b"))


def test_a_reply_must_be_a_string() -> None:
    with pytest.raises(ConfigError, match=r"steps\[0\]\.reply: expected str, got 5"):
        steps(step(do="complete", text="a", reply=5), COMPLETE)


def test_the_last_complete_step_has_no_reply() -> None:
    with pytest.raises(ConfigError, match=r"case c: step 1 \(complete\) has a reply"):
        steps(COMPLETE, step(do="complete", text="b", reply="r"))
