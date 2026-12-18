"""HTTP client for llama-server, against the fake server."""

import json
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

from sbv.client import (
    Client,
    EngineCrashed,
    MalformedResponse,
    RequestFailed,
    RequestTimeout,
    completion_request,
    parse_completion,
)
from sbv.config import RunSettings, ServerSettings
from sbv.server import Server

FAKE = Path(__file__).resolve().parents[1] / "fake_llama_server.py"
REQUEST: dict[str, Any] = {"n_predict": 2, "temperature": 0}
Connect = Callable[..., Any]


@pytest.fixture
def connect(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Connect:
    @contextmanager
    def _connect(mode: str = "ok", timeout_s: float = 5) -> Iterator[Client]:
        monkeypatch.setenv("FAKE_MODE", mode)
        argv = lambda port: [  # noqa: E731
            *(sys.executable, str(FAKE), "--port", str(port)),
            *("--slot-save-path", str(tmp_path)),
        ]
        with Server(argv, tmp_path / "server.log", 10, 1) as server:
            yield Client(server.port, timeout_s, server.exit_code)

    return _connect


def requests_seen(tmp_path: Path) -> list[tuple[str, Any]]:
    lines = (tmp_path / "server.log").read_text().splitlines()
    seen = [line.removeprefix("request ") for line in lines if line.startswith("request ")]
    return [(path, json.loads(body)) for path, _, body in (s.partition(" ") for s in seen)]


def test_tokenize_sends_both_options_explicitly(connect: Connect, tmp_path: Path) -> None:
    with connect() as client:
        tokens = client.tokenize("hello", add_special=True, parse_special=False)
    assert tokens == (1, 2, 3)
    body = {"content": "hello", "add_special": True, "parse_special": False}
    assert requests_seen(tmp_path) == [("/tokenize", body)]


def test_completion_sends_token_ids_and_the_request_fields(
    connect: Connect, tmp_path: Path
) -> None:
    with connect() as client:
        result = client.completion((1, 2, 3), REQUEST)
    assert result.generated_token_ids == (100, 101)
    assert result.generated_text == "ab"
    assert result.alignment == "exact"
    assert requests_seen(tmp_path) == [("/completion", {"prompt": [1, 2, 3], **REQUEST})]


def test_completion_request_has_every_required_field() -> None:
    run = RunSettings(42, 64, 10, 2, True, False, 180, 300, 10)
    server = ServerSettings(
        "off", 1, "off", False, 0, False, False, False, 0, 8192,
        False, 0, 2048, 0, "none", 8, 2048, 512, "f16", "f16",
    )  # fmt: skip
    assert completion_request(run, server) == {
        "n_predict": 64,
        "temperature": 0,
        "samplers": ["temperature"],
        "seed": 42,
        "n_probs": 10,
        "cache_prompt": False,
        "id_slot": 0,
        "return_tokens": True,
        # Explicit, because their defaults come from the server's own parameters.
        "n_keep": 0,
        "n_discard": 0,
    }


def test_hang_is_a_request_timeout(connect: Connect) -> None:
    with connect("hang", timeout_s=0.5) as client, pytest.raises(RequestTimeout, match=r"0\.5"):
        client.completion((1,), REQUEST)


def test_crash_during_a_request_reports_the_exit_code(connect: Connect) -> None:
    with connect("crash_mid_request") as client, pytest.raises(EngineCrashed) as info:
        client.completion((1,), REQUEST)
    assert info.value.exit_code == 134


def test_dropped_connection_from_a_live_server_is_not_a_crash(connect: Connect) -> None:
    with connect("drop_connection") as client, pytest.raises(RequestFailed):
        client.completion((1,), REQUEST)


def test_http_error_carries_status_and_body(connect: Connect) -> None:
    with (
        connect("http_error") as client,
        pytest.raises(RequestFailed, match=r"400.*too long") as info,
    ):
        client.completion((1,), REQUEST)
    assert info.value.status == 400
    assert info.value.body == b'{"error":{"message":"prompt is too long"}}'


def test_a_dropped_connection_has_no_status_or_body(connect: Connect) -> None:
    with connect("drop_connection") as client, pytest.raises(RequestFailed) as info:
        client.completion((1,), REQUEST)
    assert (info.value.status, info.value.body) == (None, b"")


def test_completion_reads_cache_n_and_prompt_n_from_timings(connect: Connect) -> None:
    with connect() as client:
        result = client.completion((1, 2, 3), REQUEST)
    assert (result.cache_n, result.prompt_n) == (0, 3)


def reply(**changes: Any) -> dict[str, Any]:
    top = [{"id": 100, "logprob": -0.5}]
    base: dict[str, Any] = {
        "content": "a",
        "tokens": [100],
        "completion_probabilities": [
            {"id": 100, "bytes": [97], "logprob": -0.5, "top_logprobs": top}
        ],
        "stop_type": "limit",
        "truncated": False,
        "tokens_evaluated": 3,
        "tokens_cached": 3,
        "timings": {"cache_n": 2, "prompt_n": 1, "prompt_ms": 0.25},
    }
    return {key: value for key, value in {**base, **changes}.items() if value is not None}


def test_timings_are_parsed() -> None:
    result = parse_completion(reply())
    assert (result.cache_n, result.prompt_n) == (2, 1)


@pytest.mark.parametrize(
    ("timings", "message"),
    [
        (None, "timings"),
        ([2, 1], "timings"),
        ({"prompt_n": 1}, "cache_n"),
        ({"cache_n": 2}, "prompt_n"),
        ({"cache_n": "2", "prompt_n": 1}, "cache_n"),
        ({"cache_n": 2, "prompt_n": True}, "prompt_n"),
    ],
)
def test_missing_or_bad_timings_are_malformed(timings: Any, message: str) -> None:
    with pytest.raises(MalformedResponse, match=message):
        parse_completion(reply(timings=timings))


@pytest.mark.parametrize("mode", ["malformed_json", "missing_probs"])
def test_unusable_reply_is_malformed(connect: Connect, mode: str) -> None:
    with connect(mode) as client, pytest.raises(MalformedResponse):
        client.completion((1,), REQUEST)


def test_tokenize_reply_without_integer_tokens_is_malformed(connect: Connect) -> None:
    with connect("bad_tokens") as client, pytest.raises(MalformedResponse, match="tokens"):
        client.tokenize("hello", add_special=True, parse_special=False)


def test_slot_save_returns_both_counts(connect: Connect, tmp_path: Path) -> None:
    with connect() as client:
        client.completion((1, 2, 3), REQUEST)
        assert client.save_slot("a.slot") == {"n_saved": 4, "n_written": 4 + 16}
    assert requests_seen(tmp_path)[-1] == ("/slots/0?action=save", {"filename": "a.slot"})
    assert (tmp_path / "a.slot").read_bytes().startswith(b"ggsq")


def test_slot_restore_returns_both_counts(connect: Connect, tmp_path: Path) -> None:
    with connect() as client:
        client.completion((1, 2, 3), REQUEST)
        client.save_slot("a.slot")
        assert client.restore_slot("a.slot") == {"n_restored": 4, "n_read": 4 + 16}
    assert requests_seen(tmp_path)[-1] == ("/slots/0?action=restore", {"filename": "a.slot"})


def test_slot_erase(connect: Connect, tmp_path: Path) -> None:
    with connect() as client:
        client.completion((1, 2, 3), REQUEST)
        assert client.erase_slot() == {"n_erased": 4}
    assert requests_seen(tmp_path)[-1] == ("/slots/0?action=erase", {})


def test_a_refused_restore_keeps_the_engine_error_body(connect: Connect) -> None:
    with connect() as client, pytest.raises(RequestFailed) as info:
        client.restore_slot("missing.slot")
    assert info.value.status == 400
    assert json.loads(info.value.body)["error"]["message"].startswith("Unable to restore slot: ")


@pytest.mark.parametrize(
    ("mode", "body"),
    [
        ("malformed_json", b'{"content": "ab", "tokens": [100,'),
        (
            "missing_probs",
            b'{"content": "ab", "tokens": [100, 101], "stop_type": "limit", '
            b'"truncated": false, "tokens_evaluated": 3, "tokens_cached": 0, '
            b'"timings": {"cache_n": 0, "prompt_n": 3}}',
        ),
    ],
)
def test_malformed_completion_carries_the_raw_body(
    connect: Connect, mode: str, body: bytes
) -> None:
    with connect(mode) as client, pytest.raises(MalformedResponse) as info:
        client.completion((1,), REQUEST)
    assert info.value.body == body


def test_malformed_tokenize_reply_carries_the_raw_body(connect: Connect) -> None:
    with connect("bad_tokens") as client, pytest.raises(MalformedResponse) as info:
        client.tokenize("hello", add_special=True, parse_special=False)
    assert info.value.body == b'{"tokens": ["one"]}'
