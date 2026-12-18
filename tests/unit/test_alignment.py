"""Attaching llama-server's probability entries to the tokens they belong to."""

from typing import Any

import pytest

from sbv.client import Completion, MalformedResponse, parse_completion, validate_utf8

E3, A, B, C, F0 = 230, 100, 101, 102, 243


def entry(token: int, raw: bytes, logprob: float = -0.5) -> dict[str, Any]:
    return {
        "id": token,
        "token": raw.decode(errors="ignore"),
        "bytes": list(raw),
        "logprob": logprob,
        "top_logprobs": [{"id": token, "token": "", "bytes": [], "logprob": logprob}],
    }


def reply(tokens: list[int], entries: list[dict[str, Any]] | None, content: str) -> dict[str, Any]:
    body = {
        "content": content,
        "tokens": tokens,
        "stop_type": "limit",
        "truncated": False,
        "tokens_evaluated": 6,
        "tokens_cached": 0,
        "timings": {"cache_n": 0, "prompt_n": 6},
    }
    if entries is not None:
        body["completion_probabilities"] = entries
    return body


def parse(tokens: list[int], entries: list[dict[str, Any]] | None, content: str) -> Completion:
    return parse_completion(reply(tokens, entries, content))


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (b"", 0),
        (b"abc", 3),
        (b"\xe3", 0),
        (b"\xe3\x81", 0),
        (b"\xe3\x81\xae", 3),
        (b"a\xc3", 1),
        (b"\xc3\xa9", 2),
        (b"\xf0\x9f\x98", 0),
        (b"\xf0\x9f\x98\x80", 4),
        (b"\x81", 1),
        (b"\xff", 1),
        # Continuation bytes are never checked: only a lead byte too close to the end counts.
        (b"\xe3a", 0),
        (b"\xe3ab", 3),
        (b"\xf0ab", 0),
        (b"\xf0abc", 4),
    ],
)
def test_validate_utf8_matches_llama_cpp(raw: bytes, expected: int) -> None:
    assert validate_utf8(raw) == expected


def test_one_entry_per_token_is_exact() -> None:
    result = parse([A, B], [entry(A, b"a", -0.1), entry(B, b"b", -0.2)], "ab")
    assert result.alignment == "exact"
    assert result.logprobs == (-0.1, -0.2)
    assert result.null_indexes == result.ambiguous_indexes == ()


def test_reply_fields_are_carried_over() -> None:
    result = parse([A], [entry(A, b"a", -0.1)], "a")
    assert result.generated_token_ids == (A,)
    assert result.generated_text == "a"
    assert result.top_logprobs == (({"id": A, "logprob": -0.1},),)
    assert (result.stop_type, result.tokens_evaluated, result.tokens_cached) == ("limit", 6, 0)


def test_character_split_over_three_tokens() -> None:
    result = parse([E3, 132, 177], [entry(177, b"\xe3\x81\xae", -0.3)], "の")
    assert result.alignment == "utf8_gaps"
    assert result.logprobs == (None, None, -0.3)
    assert result.top_logprobs[:2] == (None, None)
    assert result.null_indexes == (0, 1)


def test_entry_whose_bytes_are_not_valid_utf8() -> None:
    """Reproduced with llama.cpp's validate_utf8: E3 61 62 is emitted as one entry."""
    result = parse([E3, A, B], [entry(B, b"\xe3\x61\x62", -0.4)], "�ab")
    assert result.alignment == "utf8_gaps"
    assert result.logprobs == (None, None, -0.4)
    assert result.null_indexes == (0, 1)


def test_missing_key_when_every_token_was_skipped() -> None:
    """Reproduced on v1.1.1: n_predict 1 with a logit bias onto <0xE3>."""
    result = parse([230], None, "�")
    assert result.alignment == "utf8_gaps"
    assert result.generated_token_ids == (230,)
    assert result.logprobs == (None,)
    assert result.top_logprobs == (None,)
    assert result.null_indexes == (0,)


def test_missing_key_without_a_replacement_character_is_malformed() -> None:
    with pytest.raises(MalformedResponse):
        parse([3681], None, " Paris")


def test_skip_containing_an_empty_text_token() -> None:
    # Three skipped tokens and only three bytes: one of them had no text at all.
    result = parse([E3, 2, A, B], [entry(B, b"\xe3ab")], "�ab")
    assert result.alignment == "utf8_gaps"
    assert result.null_indexes == (0, 1, 2)


def test_four_byte_lead_followed_by_ascii() -> None:
    result = parse([F0, A, B, C], [entry(C, b"\xf0abc")], "�abc")
    assert result.null_indexes == (0, 1, 2)


def test_skip_before_a_later_entry() -> None:
    entries = [entry(A, b"a", -0.1), entry(177, b"\xe3\x81\xae", -0.2), entry(B, b"b", -0.3)]
    result = parse([A, E3, 132, 177, B], entries, "aのb")
    assert result.logprobs == (-0.1, None, None, -0.2, -0.3)


def test_skip_whose_bytes_were_never_incomplete_is_malformed() -> None:
    with pytest.raises(MalformedResponse):
        parse([A, B], [entry(B, b"b")], "ab")


def test_skip_whose_bytes_are_still_incomplete_is_malformed() -> None:
    with pytest.raises(MalformedResponse):
        parse([E3, 132], [entry(132, b"\xe3\x81")], "�")


def test_trailing_partial_character() -> None:
    result = parse([A, E3], [entry(A, b"a", -0.1)], "a�")
    assert result.alignment == "utf8_gaps"
    assert result.logprobs == (-0.1, None)
    assert result.null_indexes == (1,)


def test_trailing_tokens_without_a_replacement_character_are_malformed() -> None:
    with pytest.raises(MalformedResponse):
        parse([A, B], [entry(A, b"a")], "ab")


def test_completing_token_that_shares_an_id_with_a_skipped_one() -> None:
    # A first-match walk would give the entry to index 1. That would leave index 2 as a
    # trailing token, which is impossible without U+FFFD, so only index 2 fits.
    result = parse([E3, 132, 132], [entry(132, b"\xe3\x81\x81", -0.6)], "ぁ")
    assert result.alignment == "utf8_gaps"
    assert result.logprobs == (None, None, -0.6)


def test_two_possible_owners_are_ambiguous() -> None:
    # With a trailing partial character as well, the entry fits index 1 or index 2.
    result = parse([E3, 132, 132, E3], [entry(132, b"\xe3\x81\x81")], "ぁ�")
    assert result.alignment == "ambiguous"
    assert result.logprobs == (None, None, None, None)
    assert result.null_indexes == (0, 1, 2, 3)
    assert result.ambiguous_indexes == (1, 2)


def test_ambiguity_does_not_spread_to_tokens_that_are_certain() -> None:
    entries = [entry(A, b"a", -0.1), entry(132, b"\xe3\x81\x81")]
    result = parse([A, E3, 132, 132, E3], entries, "aぁ�")
    assert result.logprobs[0] == -0.1
    assert result.ambiguous_indexes == (2, 3)


@pytest.mark.parametrize("content", ["a", "a�"], ids=["clean", "with-replacement"])
def test_entry_id_that_matches_no_token_is_malformed(content: str) -> None:
    with pytest.raises(MalformedResponse):
        parse([A], [entry(999, b"a")], content)


def test_more_entries_than_tokens_is_malformed() -> None:
    with pytest.raises(MalformedResponse):
        parse([A], [entry(A, b"a"), entry(B, b"b")], "ab")


def test_entries_out_of_order_are_malformed() -> None:
    with pytest.raises(MalformedResponse):
        parse([A, B], [entry(B, b"b"), entry(A, b"a")], "ab")


@pytest.mark.parametrize(
    "field", ["content", "tokens", "stop_type", "truncated", "tokens_evaluated", "tokens_cached"]
)
def test_missing_reply_field_is_named(field: str) -> None:
    body = reply([A], [entry(A, b"a")], "a")
    del body[field]
    with pytest.raises(MalformedResponse, match=field):
        parse_completion(body)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("id", "100"),
        ("bytes", "a"),
        ("bytes", [256]),
        ("logprob", "-0.5"),
        ("logprob", True),
        ("top_logprobs", None),
        ("top_logprobs", [{"id": A}]),
        ("top_logprobs", [{"id": A, "logprob": "-0.5"}]),
        ("top_logprobs", [{"id": A, "logprob": False}]),
    ],
)
def test_bad_entry_field_is_malformed(field: str, value: Any) -> None:
    with pytest.raises(MalformedResponse, match=field):
        parse([A], [{**entry(A, b"a"), field: value}], "a")


def test_absent_logprob_is_malformed() -> None:
    raw = entry(A, b"a")
    del raw["logprob"]
    with pytest.raises(MalformedResponse, match="logprob"):
        parse([A], [raw], "a")


def test_finite_logprobs_have_no_non_finite_indexes() -> None:
    assert parse([A], [entry(A, b"a", -0.1)], "a").non_finite_indexes == ()


def test_null_logprob_is_nan_in_the_engine_and_the_turn_completes() -> None:
    nan = {**entry(B, b"b"), "logprob": None}
    result = parse([A, B], [entry(A, b"a", -0.1), nan], "ab")
    assert result.alignment == "exact"
    assert result.logprobs == (-0.1, None)
    assert result.null_indexes == ()
    assert result.non_finite_indexes == (1,)


def test_null_logprob_of_a_top_candidate_is_kept_as_null() -> None:
    top = [{"id": A, "logprob": -0.1}, {"id": B, "logprob": None}]
    result = parse([A], [{**entry(A, b"a", -0.1), "top_logprobs": top}], "a")
    assert result.logprobs == (-0.1,)
    assert result.top_logprobs == (({"id": A, "logprob": -0.1}, {"id": B, "logprob": None}),)
    assert result.non_finite_indexes == (0,)


def test_non_finite_entry_with_two_possible_owners_marks_both() -> None:
    nan = {**entry(132, b"\xe3\x81\x81"), "logprob": None}
    result = parse([E3, 132, 132, E3], [nan], "ぁ�")
    assert result.ambiguous_indexes == (1, 2)
    assert result.non_finite_indexes == (1, 2)


@pytest.mark.parametrize("body", [[], "text", None])
def test_reply_that_is_not_an_object_is_malformed(body: object) -> None:
    with pytest.raises(MalformedResponse):
        parse_completion(body)


@pytest.mark.parametrize("truncated", [False, True])
def test_truncated_is_carried_over(truncated: bool) -> None:
    body = {**reply([A], [entry(A, b"a")], "a"), "truncated": truncated}
    assert parse_completion(body).truncated is truncated


@pytest.mark.parametrize("value", [None, 0, "false"])
def test_truncated_that_is_not_a_boolean_is_malformed(value: object) -> None:
    with pytest.raises(MalformedResponse, match="truncated"):
        parse_completion({**reply([A], [entry(A, b"a")], "a"), "truncated": value})
