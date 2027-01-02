"""--prompts mode of the #13 and #14 repros, on in-process fakes (no server, network or model)."""

import hashlib
import importlib
import json
import sys
from pathlib import Path
from typing import Any

import pytest

# regressions/ is a plain directory at the repo root, not an installed package, and pytest
# only puts tests/ on the path; the scripts themselves run with `python -m` from the root.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from regressions.common import Provenance, load_prompt_dataset, prompt_half_for_id
from regressions.legacy import LegacyCompletion
from sbv.client import Completion

ROOT = Path(__file__).resolve().parents[2]
m13: Any = importlib.import_module("regressions.13.repro")
m14: Any = importlib.import_module("regressions.14.repro")
FILE13 = ROOT / "regressions/13/calib_prompts.jsonl"
FILE14 = ROOT / "regressions/14/calib_prompts.jsonl"


def _sha_half(pid: str) -> str:
    return (
        "fitting" if int(hashlib.sha256(pid.encode()).hexdigest()[0], 16) % 2 == 0 else "held_out"
    )


def _write(path: Path, rows: list[dict[str, str]]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _row(pid: str, **fields: str) -> dict[str, str]:
    return {"id": pid, "group": prompt_half_for_id(pid), "prompt": f"text {pid}", **fields}


def _other(group: str) -> str:
    return "held_out" if group == "fitting" else "fitting"


# ---- the committed prompt files ----------------------------------------------------------


@pytest.mark.parametrize(
    ("path", "fields"), [(FILE13, ("prompt",)), (FILE14, ("prompt", "suffix"))]
)
def test_committed_files_have_24_24_halves_by_the_sha256_rule(
    path: Path, fields: tuple[str, ...]
) -> None:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 48
    assert [tuple(r) for r in rows] == [("id", "group", *fields)] * 48
    assert all(r["group"] == _sha_half(r["id"]) for r in rows)
    assert sum(r["group"] == "fitting" for r in rows) == 24
    assert len({r["id"] for r in rows}) == 48
    assert len({r["prompt"] for r in rows}) == 48


@pytest.mark.parametrize(
    ("path", "fields"), [(FILE13, ("prompt",)), (FILE14, ("prompt", "suffix"))]
)
def test_committed_files_load_and_split_into_halves(path: Path, fields: tuple[str, ...]) -> None:
    whole = load_prompt_dataset(path, required_fields=fields)
    fit = load_prompt_dataset(path, required_fields=fields, group="fitting")
    held = load_prompt_dataset(path, required_fields=fields, group="held_out")
    assert len(whole.cases) == 48
    assert len(fit.cases) == len(held.cases) == 24
    assert {c.prompt_group for c in fit.cases} == {"fitting"}
    assert {c.prompt_group for c in held.cases} == {"held_out"}
    assert {c.prompt_id for c in fit.cases} | {c.prompt_id for c in held.cases} == {
        c.prompt_id for c in whole.cases
    }
    assert whole.prompts_file == path.relative_to(ROOT).as_posix()
    assert whole.prompts_sha256 == hashlib.sha256(path.read_bytes()).hexdigest()


# ---- the loader ---------------------------------------------------------------------------


def test_loader_keeps_file_order_and_applies_limit_after_group(tmp_path: Path) -> None:
    ids = [f"t-{i:02d}a" for i in range(1, 13)]
    path = _write(tmp_path / "p.jsonl", [_row(pid) for pid in ids])
    held = [pid for pid in ids if prompt_half_for_id(pid) == "held_out"]
    got = load_prompt_dataset(path, required_fields=("prompt",), group="held_out", limit=2)
    assert [c.prompt_id for c in got.cases] == held[:2]
    assert got.cases[0].fields == {"prompt": f"text {held[0]}"}


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ([{**_row("t-01a"), "group": _other(prompt_half_for_id("t-01a"))}], "mismatches T4"),
        ([_row("t-01a", suffix="s"), _row("t-01a", suffix="s")], "duplicate prompt id"),
        ([_row("t-01a", suffix=" ")], "missing or empty field 'suffix'"),
        ([_row("t-01a")], "missing or empty field 'suffix'"),
        ([{"id": "../x", "group": "fitting", "prompt": "x"}], "unsafe prompt id"),
    ],
)
def test_loader_rejects_bad_rows(tmp_path: Path, rows: list[dict[str, str]], message: str) -> None:
    path = _write(tmp_path / "p.jsonl", rows)
    with pytest.raises(ValueError, match=message):
        load_prompt_dataset(path, required_fields=("prompt", "suffix"))


def test_loader_rejects_a_group_with_no_prompts(tmp_path: Path) -> None:
    pid = "t-01a"
    other = _other(prompt_half_for_id(pid))
    path = _write(tmp_path / "p.jsonl", [_row(pid)])
    with pytest.raises(ValueError, match=f"no entries for group '{other}'"):
        load_prompt_dataset(path, required_fields=("prompt",), group=other)


# ---- fakes --------------------------------------------------------------------------------


def _comp(tokens: list[int], stop: str = "limit") -> Completion:
    return Completion(
        generated_token_ids=tuple(tokens),
        generated_text="t",
        logprobs=tuple(-0.1 for _ in tokens),
        top_logprobs=tuple(
            ({"id": t, "logprob": -0.1}, {"id": 0, "logprob": -2.0}) for t in tokens
        ),
        alignment="token",
        null_indexes=(),
        ambiguous_indexes=(),
        non_finite_indexes=(),
        stop_type=stop,
        truncated=False,
        tokens_evaluated=5,
        tokens_cached=5,
        cache_n=0,
        prompt_n=5,
    )


def _legacy(tokens: list[str], eos: bool = False) -> LegacyCompletion:
    return LegacyCompletion(
        token_strs=tuple(tokens),
        generated_token_ids=tuple(int(t[1:]) for t in tokens),
        logprobs=tuple(-0.1 for _ in tokens),
        top_logprobs=tuple(({"id": 0, "tok_str": t, "logprob": -0.1},) for t in tokens),
        content="".join(tokens),
        tokens_cached=79,
        tokens_evaluated=79,
        prompt_n=0,
        stop_flags={"stopped_eos": eos, "stopped_limit": not eos, "stopped_word": False},
    )


def _no_provenance(*_: object) -> Provenance:
    raise AssertionError("argument errors must be raised before provenance is read")


def _fake13(monkeypatch: pytest.MonkeyPatch, short_step2_for: str = "") -> list[str]:
    """Step 2 diverges from the state-free scale-0 run at token 1; every control matches."""
    calls: list[str] = []
    good, bad = list(range(1, 17)), [1, 99, *range(3, 17)]

    def seq(spec: Any, log: Path, trace: Any = None) -> tuple[dict[str, Completion], list[str]]:
        calls.append(f"seq {log.name}")
        if trace is not None:
            trace.append({"path": "/completion", "body": {"prompt": list(spec.prompt_ids)}})
        short = log.name.startswith(f"out-{short_step2_for}-") if short_step2_for else False
        step2 = _comp([1, 99], "eos") if short else _comp(bad)
        steps = ["1a_scale0_nocache", "1b_scale1_nocache", "3_scale1_cache"]
        steps += ["4_scale1_cache_again", "5a_request_lora_scale0", "5b_scale1_cache"]
        return {"2_scale0_cache": step2, **{s: _comp(good) for s in steps}}, ["LLAMA_X"]

    def state_free(spec: Any, log: Path, scale: float, trace: Any = None) -> Completion:
        calls.append(f"free{scale} {log.name}")
        return _comp(good)

    def control(spec: Any, log: Path, trace: Any = None) -> Completion:
        calls.append(f"ctrl {log.name}")
        return _comp(good)

    monkeypatch.setattr(m13, "_margin_sequence", seq)
    monkeypatch.setattr(m13, "_state_free", state_free)
    monkeypatch.setattr(m13, "_control_scale0", control)
    monkeypatch.setattr(m13, "_tokenize", lambda spec, text: (1, len(text)))
    monkeypatch.setattr(m13, "load_provenance", lambda b, m: Provenance("c", "b", "m"))
    monkeypatch.setattr(m13, "sha256_file", lambda p: "lora-sha")
    return calls


def _fake14(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, ...]]:
    """The repeated request diverges from the state-free run at token 2; controls match."""
    calls: list[tuple[str, ...]] = []
    good = [f"w{i}" for i in range(64)]
    bad = [*good[:2], "w99", *good[3:]]

    def two_turn(spec: Any, log: Path, turns: tuple[str, str], sess: Any) -> dict[str, Any]:
        calls.append(("two_turn", log.name, *turns))
        if sess.trace is not None:
            sess.trace.extend({"path": "/completion", "body": {"prompt": t}} for t in turns)
        second = _legacy(bad) if turns[0] == turns[1] else _legacy(good)
        return {"turn1": _legacy(good), "turn2": second, "argv": ["srv"], "in_cache_log": []}

    def state_free(spec: Any, log: Path, prompt: str, sess: Any) -> LegacyCompletion:
        calls.append(("state_free", log.name, prompt))
        return _legacy(good)

    monkeypatch.setattr(m14, "_two_turn", two_turn)
    monkeypatch.setattr(m14, "_state_free", state_free)
    monkeypatch.setattr(m14, "load_provenance", lambda b, m: Provenance("c", "b", "m"))
    return calls


BASE13 = ["--server-bin", "bin", "--model", "m.gguf", "--lora", "l.gguf"]
BASE14 = ["--server-bin", "bin", "--model", "m.gguf"]


# ---- argument errors ----------------------------------------------------------------------


@pytest.mark.parametrize(("mod", "base"), [(m13, BASE13), (m14, BASE14)])
@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["--limit", "2"], "--limit requires --prompts"),
        (["--prompt-group", "fitting"], "--prompt-group requires --prompts"),
        (["--prompts", "p.jsonl"], "--prompts requires --attempt 2, got --attempt 1"),
        (["--prompts", "p.jsonl", "--attempt", "1"], "--prompts requires --attempt 2"),
    ],
)
def test_argument_errors(
    monkeypatch: pytest.MonkeyPatch, mod: Any, base: list[str], extra: list[str], message: str
) -> None:
    monkeypatch.setattr(mod, "load_provenance", _no_provenance)
    with pytest.raises(ValueError, match=message):
        mod.main([*base, "--out", "o.json", *extra])


@pytest.mark.parametrize(("mod", "base", "path"), [(m13, BASE13, FILE13), (m14, BASE14, FILE14)])
def test_bad_limit_and_missing_file_fail_before_any_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, mod: Any, base: list[str], path: Path
) -> None:
    monkeypatch.setattr(mod, "load_provenance", _no_provenance)
    args = [*base, "--out", str(tmp_path / "o.json"), "--attempt", "2"]
    with pytest.raises(ValueError, match="--limit must be >= 1, got 0"):
        mod.main([*args, "--prompts", str(path), "--limit", "0"])
    with pytest.raises(FileNotFoundError, match="prompts file not found"):
        mod.main([*args, "--prompts", str(tmp_path / "missing.jsonl")])
    with pytest.raises(SystemExit):
        mod.main([*args, "--prompts", str(path), "--prompt-group", "both"])


def test_runs_below_one_is_rejected_in_prompts_mode(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _fake14(monkeypatch)
    args = [*BASE14, "--out", str(tmp_path / "o.json"), "--attempt", "2", "--runs", "0"]
    with pytest.raises(ValueError, match="--runs must be >= 1, got 0"):
        m14.main([*args, "--prompts", str(FILE14)])


# ---- records and index --------------------------------------------------------------------


def test_13_one_record_per_prompt_and_run_with_step2_as_the_bug_arm(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    calls = _fake13(monkeypatch)
    out = tmp_path / "out.json"
    args = ["--attempt", "2", "--runs", "2", "--prompt-group", "fitting", "--limit", "2"]
    assert m13.main([*BASE13, "--out", str(out), "--prompts", str(FILE13), *args]) == 0

    fit = load_prompt_dataset(FILE13, required_fields=("prompt",), group="fitting", limit=2)
    ids = [c.prompt_id for c in fit.cases]
    names = sorted(p.name for p in tmp_path.glob("*.json"))
    assert names == sorted(["out.json", *(f"out-{i}-run{r}.json" for i in ids for r in (1, 2))])
    assert f"seq out-{ids[0]}-run1-stateful.log" in calls
    assert f"free0.0 out-{ids[0]}-run1-baseline.log" in calls
    assert f"free1.0 out-{ids[0]}-run1-baseline-scale1.log" in calls
    assert f"ctrl out-{ids[0]}-run1-control-scale0.log" in calls

    rec = json.loads((tmp_path / f"out-{ids[1]}-run2.json").read_text())
    text = fit.cases[1].fields["prompt"]
    assert (rec["candidate"], rec["attempt"], rec["seed"], rec["n_predict"]) == (13, 2, 42, 16)
    assert rec["prompt_id"] == ids[1] and rec["prompt_group"] == "fitting"
    assert rec["prompts_file"] == "regressions/13/calib_prompts.jsonl"
    assert rec["prompts_sha256"] == fit.prompts_sha256
    assert rec["prompt_texts"] == {"prompt": text}
    assert rec["prompt_token_ids"] == [1, len(text)]
    assert rec["tokenize_request"] == {"content": text, "add_special": True}
    assert rec["requests"]["margin_sequence"] == [
        {"path": "/completion", "body": {"prompt": [1, len(text)]}}
    ]
    assert rec["comparison"]["first_divergence"]["token_index"] == 1
    assert set(rec["comparisons"]) == {
        "control_scale0_vs_state_free_scale0",
        "control_step4_vs_state_free_scale1",
        "step3_vs_state_free_scale1",
        "step5b_vs_state_free_scale1",
        "lora_effect_scale0_vs_scale1",
    }
    assert all(c["tokens_match"] for c in rec["comparisons"].values())
    assert rec["margin_sequence"]["2_scale0_cache"]["generated_token_ids"][1] == 99
    assert (rec["eligible"], rec["ineligible_reason"], rec["ineligible_sides"]) == (True, None, [])

    index = json.loads(out.read_text())
    assert index["candidate"] == 13
    assert (index["prompt_count"], index["runs_per_prompt"]) == (2, 2)
    assert index["prompts_sha256"] == fit.prompts_sha256
    assert [(e["prompt_id"], e["run"]) for e in index["entries"]] == [
        (i, r) for i in ids for r in (1, 2)
    ]
    assert index["eligible_count"] == 4 and index["ineligible_count"] == 0
    printed = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [p["out"] for p in printed] == [e["out"] for e in index["entries"]]


def test_13_early_eos_on_the_bug_arm_marks_the_record_ineligible(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    held = load_prompt_dataset(FILE13, required_fields=("prompt",), group="held_out", limit=1)
    pid = held.cases[0].prompt_id
    _fake13(monkeypatch, short_step2_for=pid)
    out = tmp_path / "out.json"
    args = ["--attempt", "2", "--runs", "1", "--prompt-group", "held_out", "--limit", "1"]
    m13.main([*BASE13, "--out", str(out), "--prompts", str(FILE13), *args])
    rec = json.loads((tmp_path / f"out-{pid}.json").read_text())
    assert rec["eligible"] is False and rec["ineligible_reason"] == "early_eos"
    assert rec["ineligible_sides"] == [
        {
            "label": "step2_scale0_cache",
            "stop_type": "eos",
            "generated_count": 2,
            "expected_n_predict": 16,
            "reason": "early_eos",
        }
    ]
    index = json.loads(out.read_text())
    assert index["ineligible_count"] == 1
    assert index["ineligible_by_group"] == {"fitting": 0, "held_out": 1}
    assert index["ineligible_prompt_ids"] == [pid]


def test_14_one_record_per_prompt_with_the_repeated_request_as_the_bug_arm(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls = _fake14(monkeypatch)
    out = tmp_path / "out.json"
    args = ["--attempt", "2", "--runs", "1", "--limit", "3"]
    assert m14.main([*BASE14, "--out", str(out), "--prompts", str(FILE14), *args]) == 0

    ds = load_prompt_dataset(FILE14, required_fields=("prompt", "suffix"), limit=3)
    case = ds.cases[0]
    p, s = case.fields["prompt"], case.fields["suffix"]
    stem = f"out-{case.prompt_id}-run1"
    assert calls[:4] == [
        ("two_turn", f"{stem}-stateful.log", p, p),
        ("state_free", f"{stem}-baseline.log", p),
        ("two_turn", f"{stem}-control.log", p, p + s),
        ("state_free", f"{stem}-control-baseline.log", p + s),
    ]
    rec = json.loads((tmp_path / f"out-{case.prompt_id}.json").read_text())
    assert (rec["candidate"], rec["attempt"], rec["n_predict"]) == (14, 2, 64)
    assert rec["prompt_texts"] == {"prompt": p, "suffix": s}
    assert rec["request_template"]["repeat_penalty"] == 1.0
    assert rec["requests"]["stateful"] == [
        {"path": "/completion", "body": {"prompt": p}},
        {"path": "/completion", "body": {"prompt": p}},
    ]
    assert rec["comparison"]["first_divergence"]["token_index"] == 2
    assert set(rec["comparisons"]) == {"control_vs_state_free", "first_request_vs_state_free"}
    assert all(c["tokens_match"] for c in rec["comparisons"].values())
    assert rec["eligible"] is True
    index = json.loads(out.read_text())
    assert [e["prompt_id"] for e in index["entries"]] == [c.prompt_id for c in ds.cases]
    assert [e["out"] for e in index["entries"]] == [f"out-{c.prompt_id}.json" for c in ds.cases]


def test_14_without_prompts_keeps_the_attempt_output_names(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls = _fake14(monkeypatch)
    out = tmp_path / "out.json"
    assert m14.main([*BASE14, "--out", str(out), "--attempt", "2", "--runs", "2"]) == 0
    assert sorted(p.name for p in tmp_path.glob("*.json")) == ["out-run1.json", "out-run2.json"]
    assert calls[0] == ("two_turn", "out-run1-stateful.log", m14.PROMPT, m14.PROMPT)
    assert calls[2][3] == m14.PROMPT + m14.SUFFIX
    rec = json.loads((tmp_path / "out-run1.json").read_text())
    assert "prompt_id" not in rec and "requests" not in rec
    assert (rec["prompt"], rec["suffix"]) == (m14.PROMPT, m14.SUFFIX)


def test_legacy_stop_type_maps_eos_to_an_early_stop() -> None:
    assert m14._stop_type(_legacy(["w1"], eos=True)) == "eos"
    assert m14._stop_type(_legacy(["w1"])) == "limit"
