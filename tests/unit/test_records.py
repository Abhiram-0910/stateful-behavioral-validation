"""Turning what happened in a case into the JSON stored for it."""

import json
from pathlib import Path

from sbv.client import EngineCrashed, MalformedResponse, RequestTimeout, parse_completion
from sbv.records import error_record, turn_record
from sbv.server import EngineExited

STEM = "3f9c0a1be27d4c55.capital.0"


def malformed(body: bytes) -> MalformedResponse:
    error = MalformedResponse("field 'tokens' is missing")
    error.body = body
    return error


def test_malformed_reply_is_saved_in_logs_and_its_path_recorded(tmp_path: Path) -> None:
    raw = b'{"content": "\xff", "tokens": [100,'
    record = error_record(malformed(raw), tmp_path, STEM, turn_index=0, log_tail="tail")
    assert record == {
        "type": "MalformedResponse",
        "message": "field 'tokens' is missing",
        "turn_index": 0,
        "exit_code": None,
        "log_tail": "tail",
        "response_body": f"logs/{STEM}.reply-0.body",
    }
    assert (tmp_path / record["response_body"]).read_bytes() == raw


def test_a_body_left_by_an_interrupted_attempt_is_not_overwritten(tmp_path: Path) -> None:
    error_record(malformed(b"first"), tmp_path, STEM, turn_index=0, log_tail="")
    record = error_record(malformed(b"second"), tmp_path, STEM, turn_index=0, log_tail="")
    assert record["response_body"] == f"logs/{STEM}.reply-1.body"
    assert (tmp_path / f"logs/{STEM}.reply-0.body").read_bytes() == b"first"


def test_an_empty_body_is_still_saved(tmp_path: Path) -> None:
    record = error_record(malformed(b""), tmp_path, STEM, turn_index=0, log_tail="")
    assert (tmp_path / record["response_body"]).read_bytes() == b""


def test_a_crash_records_the_exit_code_and_no_body(tmp_path: Path) -> None:
    record = error_record(
        EngineCrashed("/completion", 134), tmp_path, STEM, turn_index=1, log_tail=""
    )
    assert (record["type"], record["exit_code"], record["turn_index"]) == ("EngineCrashed", 134, 1)
    assert record["response_body"] is None


def test_a_startup_failure_has_no_turn(tmp_path: Path) -> None:
    record = error_record(EngineExited(3, "boom"), tmp_path, STEM, turn_index=None, log_tail="boom")
    assert (record["type"], record["exit_code"], record["turn_index"]) == ("EngineExited", 3, None)


def test_a_timeout_has_no_exit_code(tmp_path: Path) -> None:
    record = error_record(RequestTimeout("too slow"), tmp_path, STEM, turn_index=0, log_tail="")
    assert (record["type"], record["exit_code"]) == ("RequestTimeout", None)


def test_turn_record_holds_the_request_context_and_everything_from_the_reply() -> None:
    entry = {
        "id": 7,
        "bytes": [97],
        "logprob": None,
        "top_logprobs": [{"id": 7, "logprob": None}],
    }
    completion = parse_completion(
        {
            "content": "a",
            "tokens": [7],
            "completion_probabilities": [entry],
            "stop_type": "limit",
            "truncated": True,
            "tokens_evaluated": 3,
            "tokens_cached": 0,
            "timings": {"cache_n": 2, "prompt_n": 1},
        }
    )
    context = {"index": 0, "prompt_text": "hi", "prompt_token_ids": [1, 2, 3]}
    assert json.loads(json.dumps(turn_record(completion, context), allow_nan=False)) == {
        **context,
        "generated_token_ids": [7],
        "generated_text": "a",
        "logprobs": [None],
        "top_logprobs": [[{"id": 7, "logprob": None}]],
        "alignment": "exact",
        "null_indexes": [],
        "ambiguous_indexes": [],
        "non_finite_indexes": [0],
        "stop_type": "limit",
        "truncated": True,
        "tokens_evaluated": 3,
        "tokens_cached": 0,
        "cache_n": 2,
        "prompt_n": 1,
    }
