"""`sbv run` end to end, with the fake server installed as the pinned engine."""

import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from sbv.cli import main
from sbv.config import load_experiment
from sbv.steps import expected_cache_n
from sbv.store import RunStore, run_lock

FAKE = Path(__file__).resolve().parents[1] / "fake_llama_server.py"
COMMIT = "1579b02545274244eb159d204218d8dfab37baf0"
OUT = Path("runs/x")

SETTINGS = f"""
[run]
seed = 42
n_predict = 2
n_probs = 1
repeats = 2
add_special = true
parse_special = false
startup_timeout_s = 20
request_timeout_s = 120
stop_timeout_s = 2
[engine]
commit = "{COMMIT}"
backend = "cpu"
[model]
name = "tiny"
quant = "Q4_K_M"
[server]
flash_attn = "off"
parallel = 1
fit = "off"
kv_unified = false
cache_ram = 0
cache_prompt = false
cache_idle_slots = false
context_shift = false
cache_reuse = 0
checkpoint_min_step = 8192
swa_full = false
ctx_checkpoints = 0
ctx_size = 512
gpu_layers = 0
device = "none"
threads = 1
batch_size = 512
ubatch_size = 512
cache_type_k = "f16"
cache_type_v = "f16"
"""


def write_config(*cases: tuple[str, list[str]]) -> None:
    tables = "".join(
        f'[[cases]]\nid = "{case_id}"\nturns = [{", ".join(_turn(t) for t in turns)}]\n'
        for case_id, turns in cases
    )
    Path("config.toml").write_text(SETTINGS + tables)


def _turn(text: str) -> str:
    return f'{{ text = "{text}" }}'


C = '{ do = "complete", text = "x" }'
CORRUPT_LAST = '{ do = "corrupt", offset = -1, xor = 255 }'
SAVE, ERASE, RESTART, RESTORE = (
    f'{{ do = "{do}" }}' for do in ("save", "erase", "restart", "restore")
)


def write_steps(
    *cases: tuple[str, list[str]], cache_prompt: bool = True, context_shift: bool = False
) -> None:
    """Cases written as steps, one repeat each, with the server's prompt cache and context
    shift on or off."""
    settings = (
        SETTINGS.replace("repeats = 2", "repeats = 1")
        .replace("cache_prompt = false", f"cache_prompt = {str(cache_prompt).lower()}")
        .replace("context_shift = false", f"context_shift = {str(context_shift).lower()}")
    )
    tables = "".join(
        f'[[cases]]\nid = "{case_id}"\nsteps = [{", ".join(steps)}]\n' for case_id, steps in cases
    )
    Path("config.toml").write_text(settings + tables)


def only_record() -> dict[str, Any]:
    """The stateful record of a one-case, one-repeat run."""
    (record,) = [r for r in records() if r["kind"] == "stateful"]
    return record


@pytest.fixture(autouse=True)
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FAKE_MODE", "ok")
    engine = Path("engines") / COMMIT[:12] / "cpu"
    (engine / "bin").mkdir(parents=True)
    binary = engine / "bin" / "llama-server"
    binary.write_text(f"#!{sys.executable}\n{FAKE.read_text()}")
    binary.chmod(0o755)
    info = {
        "commit": COMMIT,
        "backend": "cpu",
        "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
    }
    (engine / "build-info.json").write_text(json.dumps(info))
    Path("models").mkdir()
    Path("models/tiny.gguf").write_bytes(b"not a real model")
    Path("scripts").mkdir()
    sha = hashlib.sha256(b"not a real model").hexdigest()
    Path("scripts/models.tsv").write_text(f"tiny\tQ4_K_M\torg/tiny\t{'a' * 40}\ttiny.gguf\t{sha}\n")
    write_config(("one", ["first"]), ("two", ["second"]))
    saved = {number: signal.getsignal(number) for number in (signal.SIGINT, signal.SIGTERM)}
    yield
    for number, handler in saved.items():
        signal.signal(number, handler)


def run() -> int:
    return main(["run", "config.toml", "--out", str(OUT)])


def records() -> list[dict[str, Any]]:
    path = OUT / "records.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def server_pids() -> list[int]:
    logs = "".join(path.read_text() for path in (OUT / "logs").glob("*.log"))
    return [int(word[4:]) for word in logs.split() if word.startswith("pid=")]


def is_running(pid: int) -> bool:
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except (FileNotFoundError, ProcessLookupError):
        return False
    return stat.rsplit(")", 1)[1].split()[0] != "Z"


def test_full_run_writes_one_record_per_planned_key() -> None:
    assert run() == 0
    manifest = json.loads((OUT / "manifest.json").read_text())
    assert [r["key"] for r in records()] == manifest["plan"]
    assert len(records()) == 4
    assert [r["status"] for r in records()] == ["ok"] * 4


def test_every_key_gets_a_fresh_server_process() -> None:
    run()
    pids = [r["turns"][0]["state_events"][0]["pid"] for r in records()]
    assert len(set(pids)) == 4
    assert not any(is_running(pid) for pid in pids)


def test_a_record_traces_to_engine_flags_model_and_seed() -> None:
    run()
    record = records()[0]
    manifest = json.loads((OUT / "manifest.json").read_text())
    assert record["seed"] == 42
    assert record["engine"] == {
        "commit": COMMIT,
        "backend": "cpu",
        "binary_sha256": manifest["build"]["build_info"]["binary_sha256"],
        "devices": ["(none)"],
    }
    assert record["model"] == manifest["model"]
    assert record["machine_fingerprint"] == manifest["machine_fingerprint"]
    args = record["server_args"]
    assert args[:3] == [
        f"engines/{COMMIT[:12]}/cpu/bin/llama-server",
        "--model",
        "models/tiny.gguf",
    ]
    assert args[args.index("--slot-save-path") + 1] == "runs/x/slots"
    assert record["server_log"] == f"logs/{record['config_id']}.one.0.log"
    assert (OUT / record["server_log"]).is_file()


def test_a_turn_stores_the_request_and_the_reply() -> None:
    run()
    (turn,) = records()[0]["turns"]
    assert turn["index"] == 0
    assert turn["prompt_text"] == "first"
    assert turn["tokenize"] == {"add_special": True, "parse_special": False}
    assert turn["prompt_token_ids"] == [1, 2, 3]
    assert turn["request"]["temperature"] == 0
    assert turn["generated_token_ids"] == [100, 101]
    assert turn["generated_text"] == "ab"
    assert turn["logprobs"] == [-0.5, -0.5]
    assert turn["truncated"] is False
    assert turn["non_finite_indexes"] == []


def test_a_later_turn_continues_from_the_token_ids_without_a_new_bos() -> None:
    write_config(("chat", ["first", "second", "third"]))
    run()
    turns = records()[0]["turns"]
    # The fake tokenizer gives [1, 2, 3] with add_special and [2, 3] without; it generates
    # [100, 101].
    assert turns[0]["prompt_token_ids"] == [1, 2, 3]
    assert turns[1]["prompt_token_ids"] == [1, 2, 3, 100, 101, 2, 3]
    assert turns[2]["prompt_token_ids"] == [1, 2, 3, 100, 101, 2, 3, 100, 101, 2, 3]
    assert [t["tokenize"]["add_special"] for t in turns] == [True, False, False]


def test_a_step_n_predict_overrides_the_run_value() -> None:
    write_steps(("c", ['{ do = "complete", text = "x", n_predict = 8 }', C]))
    run()
    assert [t["request"]["n_predict"] for t in only_record()["turns"]] == [8, 2]


def test_save_erase_and_restore_are_recorded_before_the_next_turn() -> None:
    write_steps(
        ("c", [C, SAVE, ERASE, RESTORE, '{ do = "complete", text = "y", expect = ["restore"] }'])
    )
    assert run() == 0
    record = only_record()
    filename = f"{record['config_id']}.c.0.slot"
    slot = OUT / "slots" / filename
    turn = record["turns"][1]
    assert turn["state_events"] == [
        {
            "event": "save",
            "filename": filename,
            "n_saved": 4,
            "n_written": slot.stat().st_size,
            "sha256": hashlib.sha256(slot.read_bytes()).hexdigest(),
        },
        {"event": "erase", "n_erased": 4},
        {"event": "restore", "accepted": True, "n_restored": 4, "n_read": slot.stat().st_size},
    ]
    assert turn["expected"] == ["restore"]
    assert "pending_events" not in record


def test_restart_gives_a_new_process_with_its_own_log() -> None:
    write_steps(("c", [C, RESTART, C]))
    assert run() == 0
    record = only_record()
    first, second = (t["state_events"] for t in record["turns"])
    stem = f"{record['config_id']}.c.0"
    assert first == [
        {"event": "server_start", "pid": first[0]["pid"], "server_log": f"logs/{stem}.log"}
    ]
    assert second == [
        {"event": "restart", "old_pid": first[0]["pid"]},
        {
            "event": "server_start",
            "pid": second[1]["pid"],
            "server_log": f"logs/{stem}.restart-1.log",
        },
    ]
    assert second[1]["pid"] != first[0]["pid"]
    assert f"pid={second[1]['pid']}" in (OUT / f"logs/{stem}.restart-1.log").read_text()
    assert not any(is_running(pid) for pid in (first[0]["pid"], second[1]["pid"]))
    assert record["server_log"] == f"logs/{stem}.log"


def test_a_refused_restore_is_recorded_and_the_case_goes_on() -> None:
    # The fake writes a slot file with a bad magic when the filename has this marker.
    write_steps(("bad__bad_magic__", [C, SAVE, RESTORE, C]))
    assert run() == 0
    record = only_record()
    assert record["status"] == "ok"
    assert len(record["turns"]) == 2
    save, restore = record["turns"][1]["state_events"]
    assert save["event"] == "save"
    assert restore == {
        "event": "restore",
        "accepted": False,
        "http_status": 400,
        "message": "Unable to restore slot: "
        "No available space in KV cache or invalid slot save file",
    }


@pytest.mark.parametrize(
    ("case_id", "error_type", "exit_code"),
    [
        ("x__invalid_filename__", "RequestFailed", None),
        ("x__crash_restore__", "EngineCrashed", 134),
    ],
)
def test_a_restore_that_fails_otherwise_is_an_error_record_with_its_pending_events(
    case_id: str, error_type: str, exit_code: int | None
) -> None:
    write_steps((case_id, [C, SAVE, CORRUPT_LAST, ERASE, RESTORE, C]))
    assert run() == 1
    record = only_record()
    assert record["status"] == "error"
    assert len(record["turns"]) == 1
    error = record["error"]
    assert (error["type"], error["exit_code"], error["turn_index"]) == (error_type, exit_code, 0)
    events = ["save", "corrupt", "erase", "restore"]
    assert [e["event"] for e in record["pending_events"]] == events
    assert record["pending_events"][-1] == {"event": "restore", "accepted": None}


def test_a_corrupted_header_is_refused_and_the_case_goes_on() -> None:
    write_steps(("c", [C, SAVE, '{ do = "corrupt", offset = 0, xor = 255 }', ERASE, RESTORE, C]))
    assert run() == 0
    record = only_record()
    slot = OUT / "slots" / f"{record['config_id']}.c.0.slot"
    save, corrupt, _erase, restore = record["turns"][1]["state_events"]
    assert corrupt == {
        "event": "corrupt",
        "filename": slot.name,
        "changes": [{"offset": 0, "old": ord("g"), "new": ord("g") ^ 255}],
        "sha256_before": save["sha256"],
        "sha256_after": hashlib.sha256(slot.read_bytes()).hexdigest(),
    }
    assert restore["accepted"] is False
    assert record["turns"][1]["cache_n_expected"] == 0


def test_a_corrupted_payload_byte_is_restored_when_the_engine_accepts_it() -> None:
    write_steps(("c", [C, SAVE, CORRUPT_LAST, ERASE, RESTORE, C]))
    assert run() == 0
    events = only_record()["turns"][1]["state_events"]
    (change,) = events[1]["changes"]
    assert change["offset"] == (OUT / "slots" / events[0]["filename"]).stat().st_size - 1
    assert events[3]["accepted"] is True


def test_an_offset_outside_the_slot_file_is_an_error_record() -> None:
    write_steps(("c", [C, SAVE, '{ do = "corrupt", offset = 4096, xor = 1 }', RESTORE, C]))
    assert run() == 1
    record = only_record()
    assert record["error"]["type"] == "ProbeError"
    assert "offset 4096 is outside" in record["error"]["message"]
    assert [e["event"] for e in record["pending_events"]] == ["save"]


def test_a_crash_in_the_first_turn_keeps_the_server_start_event() -> None:
    write_steps(("c", ['{ do = "complete", text = "__crash__" }']))
    assert run() == 1
    record = only_record()
    (event,) = record["pending_events"]
    assert event == {
        "event": "server_start",
        "pid": event["pid"],
        "server_log": record["server_log"],
    }
    assert f"pid={event['pid']}" in (OUT / record["server_log"]).read_text()


@pytest.mark.parametrize(
    ("steps", "expected"),
    [
        ([C], [0]),
        ([C, C, C], [0, 4, 8]),
        ([C, RESTART, C], [0, 0]),
        ([C, ERASE, C], [0, 0]),
        ([C, SAVE, ERASE, RESTORE, C], [0, 4]),
        ([C, SAVE, RESTART, RESTORE, C], [0, 4]),
        ([C, SAVE, RESTORE, ERASE, C], [0, 0]),
        ([C, C, SAVE, C, RESTORE, C], [0, 4, 8, 8]),
    ],
)
def test_cache_n_expected_and_the_fake_agree(steps: list[str], expected: list[int]) -> None:
    write_steps(("c", steps))
    assert run() == 0
    turns = only_record()["turns"]
    assert [t["cache_n_expected"] for t in turns] == expected
    assert [t["cache_n"] for t in turns] == expected


@pytest.mark.parametrize(
    ("slot", "prompt", "expected"),
    [
        ((), (1, 2), 0),
        ((1, 2, 3), (1, 2, 3, 4), 3),
        ((1, 2, 3), (1, 2, 9, 4), 2),
        ((1, 2, 3), (1, 2, 3), 2),
        ((1, 2, 3), (1, 2), 1),
        ((5,), (1, 2), 0),
    ],
)
def test_expected_cache_n_is_the_common_prefix_less_one_if_it_is_the_whole_prompt(
    slot: tuple[int, ...], prompt: tuple[int, ...], expected: int
) -> None:
    assert expected_cache_n(slot, prompt) == expected


def reply(text: str, scripted: str) -> str:
    return f'{{ do = "complete", text = "{text}", reply = "{scripted}" }}'


def test_a_scripted_reply_replaces_the_generated_tokens_in_the_next_prompt() -> None:
    # Turn 0 generates [100, 101]; its scripted reply [7, 8] is sent instead.
    write_steps(("c", [reply("x", "__ids:7,8__"), reply("y", "__ids:9__"), C]))
    assert run() == 0
    turns = only_record()["turns"]
    assert [t["prompt_token_ids"] for t in turns] == [
        [1, 2, 3],
        [1, 2, 3, 7, 8, 2, 3],
        [1, 2, 3, 7, 8, 2, 3, 9, 2, 3],
    ]
    assert [t["reply_text"] for t in turns] == [None, "__ids:7,8__", "__ids:9__"]
    # The slot holds the prompt and the first generated token: [1, 2, 3, 100], then
    # [1, 2, 3, 7, 8, 2, 3, 100].
    assert [t["cache_n_expected"] for t in turns] == [0, 3, 7]
    assert [t["cache_n"] for t in turns] == [0, 3, 7]


@pytest.mark.parametrize(
    ("steps", "expected"),
    [
        # A reply equal to the generated tokens gives the same prompt as no reply.
        ([reply("x", "__ids:100,101__"), C], [0, 4]),
        ([reply("x", "__ids:100,7__"), C], [0, 4]),
        ([reply("x", "__ids:7__"), C], [0, 3]),
        # The new prompt is all in the slot, so the engine decodes its last token again.
        ([reply("x", "__ids:100__"), '{ do = "complete", text = "__ids:__" }'], [0, 3]),
        ([reply("x", "__ids:7__"), SAVE, ERASE, RESTORE, C], [0, 3]),
        ([reply("x", "__ids:100,7__"), SAVE, RESTART, RESTORE, C], [0, 4]),
        ([reply("x", "__ids:7__"), ERASE, C], [0, 0]),
    ],
)
def test_cache_n_expected_with_a_scripted_reply(steps: list[str], expected: list[int]) -> None:
    write_steps(("c", steps))
    assert run() == 0
    turns = only_record()["turns"]
    assert [t["cache_n_expected"] for t in turns] == expected
    assert [t["cache_n"] for t in turns] == expected


def test_a_replay_sends_the_prompt_with_the_scripted_reply() -> None:
    write_steps(("c", [reply("x", "__ids:7__"), C]))
    assert run() == 0
    stateful, replay = records()
    assert replay["turns"][0]["prompt_token_ids"] == stateful["turns"][1]["prompt_token_ids"]
    assert replay["turns"][0]["prompt_token_ids"] == [1, 2, 3, 7, 2, 3]


def test_a_refused_restore_expects_an_empty_cache() -> None:
    write_steps(("x__bad_magic__", [C, SAVE, RESTORE, C]))
    run()
    assert [t["cache_n_expected"] for t in only_record()["turns"]] == [0, 0]


def test_without_the_prompt_cache_nothing_is_expected_from_it() -> None:
    write_steps(("c", [C, C, SAVE, ERASE, RESTORE, C]), cache_prompt=False)
    run()
    turns = only_record()["turns"]
    assert [t["cache_n_expected"] for t in turns] == [0, 0, 0]
    assert [t["cache_n"] for t in turns] == [0, 0, 0]


def test_each_turn_says_whether_it_is_replayed_and_what_it_expects() -> None:
    write_steps(
        ("c", [C, '{ do = "complete", text = "y", expect = ["prompt_cache"] }', RESTART, C])
    )
    run()
    turns = only_record()["turns"]
    assert [t["replayed"] for t in turns] == [False, True, False]
    assert [t["expected"] for t in turns] == [[], ["prompt_cache"], []]


REPLAYED_FIELDS = (
    "config_id",
    "case_id",
    "repeat",
    "seed",
    "engine",
    "model",
    "machine_fingerprint",
)


def test_each_replayed_turn_gets_a_replay_record_after_its_stateful_record() -> None:
    write_steps(("c", [C, SAVE, ERASE, RESTORE, C, C]))
    assert run() == 0
    stateful, *replays = records()
    assert stateful["kind"] == "stateful"
    assert stateful["replays"] == [f"{stateful['key']}:replay-1", f"{stateful['key']}:replay-2"]
    assert [r["key"] for r in replays] == stateful["replays"]
    for replay, index in zip(replays, (1, 2), strict=True):
        source = stateful["turns"][index]
        assert (replay["kind"], replay["status"], replay["error"]) == ("replay", "ok", None)
        assert replay["replay_of"] == {"key": stateful["key"], "turn_index": index}
        (turn,) = replay["turns"]
        assert turn["index"] == index
        assert turn["prompt_token_ids"] == source["prompt_token_ids"]
        assert turn["request"] == {**source["request"], "cache_prompt": False}
        assert turn["cache_n"] == 0
        assert "--no-cache-prompt" in replay["server_args"]
        assert "--cache-prompt" in stateful["server_args"]
        stem = f"{stateful['config_id']}.c.0.replay-{index}"
        assert replay["server_log"] == f"logs/{stem}.log"
        assert turn["state_events"][0]["server_log"] == replay["server_log"]
        assert "pending_events" not in replay
        for field in REPLAYED_FIELDS:
            assert replay[field] == stateful[field]


def test_every_replay_has_its_own_process() -> None:
    write_steps(("c", [C, C, C]))
    run()
    pids = [
        event["pid"]
        for record in records()
        for turn in record["turns"]
        for event in turn["state_events"]
        if event["event"] == "server_start"
    ]
    assert len(pids) == len(set(pids)) == 3
    assert not any(is_running(pid) for pid in pids)


def test_a_replay_of_a_turn_that_never_completed_is_skipped() -> None:
    write_steps(("c", [C, '{ do = "complete", text = "__crash__" }']))
    assert run() == 1
    stateful, replay = records()
    assert stateful["status"] == "error"
    assert (replay["kind"], replay["status"]) == ("replay", "skipped")
    assert replay["reason"] == f"turn 1 of {stateful['key']} did not complete"
    assert (replay["turns"], replay["error"]) == ([], None)


def test_resume_between_a_stateful_record_and_its_replays(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_steps(("c", [C, C, C]))
    real = RunStore.append

    def append_one_then_interrupt(store: RunStore, record: Any) -> None:
        if len(records()) == 1:
            raise KeyboardInterrupt
        real(store, record)

    with monkeypatch.context() as patch:
        patch.setattr(RunStore, "append", append_one_then_interrupt)
        assert run() == 130
    (before,) = records()
    assert run() == 0
    stateful, *replays = records()
    assert stateful == before
    assert [r["turns"][0]["prompt_token_ids"] for r in replays] == [
        t["prompt_token_ids"] for t in stateful["turns"][1:]
    ]


def test_a_t1_case_has_no_replays() -> None:
    run()
    assert {(r["kind"], tuple(r["replays"])) for r in records()} == {("stateful", ())}


# The fake tokenizes this text with a marker token that makes it shift during generation.
SHIFT = '{ do = "complete", text = "__shift__", expect = ["context_shift"] }'
REAL_SHIFT = {"n_keep": 1, "n_left": 254, "n_discard": 127}


def test_a_shift_is_found_in_the_log_and_in_the_replay() -> None:
    write_steps(("c", [C, SHIFT]), context_shift=True)
    assert run() == 0
    stateful, replay = records()
    turn = stateful["turns"][1]
    assert turn["truncated"] is True
    assert turn["context_shifts"] == [REAL_SHIFT]
    assert "context_shift" in turn["exercised"]
    assert turn["not_exercised"] is False
    assert stateful["turns"][0]["context_shifts"] == []
    assert replay["turns"][0]["context_shifts"] == [REAL_SHIFT]
    assert "exercised" not in replay["turns"][0]


def test_a_turn_after_a_context_shift_is_a_probe_error() -> None:
    write_steps(("c", [C, SHIFT, C]), context_shift=True)
    assert run() == 1
    record = only_record()
    assert record["error"]["type"] == "ProbeError"
    assert "turn 2 follows a context shift in turn 1" in record["error"]["message"]
    assert len(record["turns"]) == 2


@pytest.mark.parametrize(
    ("case_id", "steps", "cache_prompt", "exercised", "flag"),
    [
        ("c", [C, '{ do = "complete", text = "y", expect = ["prompt_cache"] }'], True,
         ["prompt_cache"], False),
        ("c", [C, '{ do = "complete", text = "y", expect = ["prompt_cache"] }'], False, [], True),
        ("c", [C, SAVE, ERASE, RESTORE, '{ do = "complete", text = "y", expect = ["restore"] }'],
         True, ["prompt_cache", "restore"], False),
        ("x__bad_magic__", [C, SAVE, ERASE, RESTORE, C], True, ["restore_rejected"], False),
        ("c", [C, ERASE, C], True, [], True),
    ],
)  # fmt: skip
def test_each_replayed_turn_records_what_it_exercised(
    case_id: str, steps: list[str], cache_prompt: bool, exercised: list[str], flag: bool
) -> None:
    write_steps((case_id, steps), cache_prompt=cache_prompt)
    assert run() == 0
    last = only_record()["turns"][-1]
    assert (last["exercised"], last["not_exercised"]) == (exercised, flag)


def test_log_lines_of_a_killed_attempt_are_not_counted() -> None:
    write_steps(("c", [C, C]))
    config_id = load_config_id()
    (OUT / "logs").mkdir(parents=True)
    killed = "id  0 | task 3 | new prompt, n_ctx_slot = 512, n_keep = 0, task.n_tokens = 99\n"
    (OUT / "logs" / f"{config_id}.c.0.log").write_text(killed)
    assert run() == 0
    assert [t["context_shifts"] for t in only_record()["turns"]] == [[], []]


def load_config_id() -> str:
    return load_experiment(Path("config.toml"), Path("scripts/models.tsv")).configs[0].id


def test_records_are_schema_2() -> None:
    run()
    assert {r["schema"] for r in records()} == {2}


def test_a_two_turn_case_is_one_record() -> None:
    write_config(("chat", ["first", "second"]))
    assert run() == 0
    assert [r["kind"] for r in records()] == ["stateful", "replay"] * 2
    turns = records()[0]["turns"]
    assert [t["prompt_text"] for t in turns] == ["first", "second"]
    assert [t["index"] for t in turns] == [0, 1]
    assert turns[1]["state_events"] == []


def test_a_crash_becomes_an_error_record_and_the_other_cases_still_run() -> None:
    write_config(("bad", ["__crash__"]), ("good", ["fine"]))
    assert run() == 1
    assert [r["status"] for r in records()] == ["error", "error", "ok", "ok"]
    error = records()[0]["error"]
    assert (error["type"], error["exit_code"], error["turn_index"]) == ("EngineCrashed", 134, 0)
    assert "__crash__" in error["log_tail"]


def test_turns_completed_before_a_failure_are_kept() -> None:
    write_config(("half", ["fine", "__crash__"]))
    assert run() == 1
    record = records()[0]
    assert [t["prompt_text"] for t in record["turns"]] == ["fine"]
    assert record["error"]["turn_index"] == 1


def test_a_failed_case_is_not_retried_on_resume() -> None:
    write_config(("bad", ["__crash__"]))
    assert run() == 1
    before = (OUT / "records.jsonl").read_bytes()
    assert run() == 1
    assert (OUT / "records.jsonl").read_bytes() == before


def test_a_server_that_exits_on_start_is_an_error_record(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FAKE_MODE", "exit_on_start")
    assert run() == 1
    error = records()[0]["error"]
    assert (error["type"], error["exit_code"], error["turn_index"]) == ("EngineExited", 3, None)


def test_a_malformed_reply_is_saved_and_its_path_is_in_the_error_record() -> None:
    write_config(("garbled", ["__malformed__"]))
    assert run() == 1
    error = records()[0]["error"]
    assert error["type"] == "MalformedResponse"
    assert (OUT / error["response_body"]).read_bytes() == b'{"tokens": [1,'


def test_resume_after_an_interruption_between_records(monkeypatch: pytest.MonkeyPatch) -> None:
    real = RunStore.append

    def append_two_then_interrupt(store: RunStore, record: Any) -> None:
        if len(records()) == 2:
            raise KeyboardInterrupt
        real(store, record)

    with monkeypatch.context() as patch:
        patch.setattr(RunStore, "append", append_two_then_interrupt)
        assert run() == 130
    assert len(records()) == 2
    assert run() == 0
    assert [r["seq"] for r in records()] == [0, 1, 2, 3]
    assert len({r["key"] for r in records()}) == 4


def test_resume_with_changed_sbv_source_exits_2(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run() == 0
    monkeypatch.setattr("sbv.store.source_digest", lambda: "d" * 64)
    assert run() == 2
    assert "refusing to resume: sbv_source_sha256" in capsys.readouterr().err


def test_a_second_run_on_a_locked_directory_exits_2_and_writes_nothing(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # flock belongs to the open file, so holding it here blocks main() like another process.
    with run_lock(OUT):
        assert run() == 2
    assert "runs/x is in use by another sbv process" in capsys.readouterr().err
    assert [path.name for path in OUT.iterdir()] == ["run.lock"]


@pytest.mark.parametrize("missing", ["engines", "models"])
def test_a_missing_engine_or_model_exits_2_before_anything_is_created(
    missing: str, capsys: pytest.CaptureFixture[str]
) -> None:
    shutil.rmtree(missing)
    assert run() == 2
    assert "not found" in capsys.readouterr().err
    assert not OUT.exists()


def test_an_invalid_config_exits_2(capsys: pytest.CaptureFixture[str]) -> None:
    Path("config.toml").write_text(SETTINGS)
    assert run() == 2
    assert "cases" in capsys.readouterr().err


def test_a_config_file_that_does_not_exist_exits_2(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["run", "nope.toml"]) == 2
    assert "nope.toml" in capsys.readouterr().err


def test_out_defaults_to_runs_and_the_config_name() -> None:
    assert main(["run", "config.toml"]) == 0
    assert Path("runs/config/records.jsonl").is_file()


def test_dry_run_prints_one_command_per_config_and_starts_nothing(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    text = Path("config.toml").read_text().replace('"off"\npar', '["off", "on"]\npar')
    Path("config.toml").write_text(text)

    def no_processes(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("--dry-run started a process")

    monkeypatch.setattr(subprocess, "Popen", no_processes)
    assert main(["run", "config.toml", "--out", str(OUT), "--dry-run"]) == 0
    commands = [line for line in capsys.readouterr().out.splitlines() if not line.startswith("#")]
    assert len(commands) == 2
    for command, flash in zip(commands, ["off", "on"], strict=True):
        assert command.startswith(
            f"engines/{COMMIT[:12]}/cpu/bin/llama-server --model models/tiny.gguf "
            f"--host 127.0.0.1 --port PORT --flash-attn {flash} "
        )
        assert "--slot-save-path runs/x/slots --log-verbosity 4" in command
    assert not OUT.exists()


def start_sbv() -> "subprocess.Popen[bytes]":
    script = "import sys; from sbv.cli import main; sys.exit(main(sys.argv[1:]))"
    command = [sys.executable, "-c", script, "run", "config.toml", "--out", str(OUT)]
    return subprocess.Popen(command, env=os.environ)


def wait_for(condition: Callable[[], object]) -> None:
    deadline = time.monotonic() + 30
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.05)


def test_sigkill_then_restart_gives_one_complete_record_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FAKE_MODE", "health_delay")
    process = start_sbv()
    try:
        wait_for(records)
    finally:
        process.kill()
        process.wait()
    assert len(records()) < 4
    wait_for(lambda: not any(is_running(pid) for pid in server_pids()))
    assert run() == 0
    assert [r["seq"] for r in records()] == [0, 1, 2, 3]


def test_sigint_exits_130_and_leaves_no_server(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_MODE", "hang")
    process = start_sbv()
    try:

        def request_in_flight() -> bool:
            logs = (OUT / "logs").glob("*.log")
            return any("request /tokenize" in path.read_text() for path in logs)

        wait_for(request_in_flight)
        process.send_signal(signal.SIGINT)
        assert process.wait(timeout=30) == 130
    finally:
        process.kill()
        process.wait()
    assert server_pids()
    assert not any(is_running(pid) for pid in server_pids())
    assert records() == []
