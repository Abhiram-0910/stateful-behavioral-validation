"""HTTP client for llama-server, including token and probability alignment."""

import http.client
import json
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, TypeVar

from sbv.config import RunSettings, ServerSettings

_T = TypeVar("_T")

# A connection can drop a moment before the dying process becomes reapable.
_CRASH_GRACE_S = 2.0
# Proxy variables must not route requests for the local server elsewhere.
_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class ClientError(RuntimeError):
    """A request to llama-server did not produce a usable reply."""


class RequestTimeout(ClientError):
    """llama-server did not answer within the request timeout."""


class RequestFailed(ClientError):
    """llama-server is running but refused the request or dropped the connection."""

    def __init__(self, message: str, status: int | None = None, body: bytes = b"") -> None:
        super().__init__(message)
        # The HTTP status and reply body, so a caller can tell one refusal from another.
        self.status = status
        self.body = body


class MalformedResponse(ClientError):
    """llama-server answered with something that is not a valid reply."""

    # The reply exactly as received. It is the evidence, and the message only excerpts it.
    body: bytes = b""


class EngineCrashed(ClientError):
    """llama-server exited while a request was in flight."""

    def __init__(self, path: str, exit_code: int) -> None:
        super().__init__(f"llama-server exited with code {exit_code} during {path}")
        self.exit_code = exit_code


@dataclass(frozen=True)
class Completion:
    generated_token_ids: tuple[int, ...]
    generated_text: str
    logprobs: tuple[float | None, ...]
    top_logprobs: tuple[tuple[dict[str, Any], ...] | None, ...]
    alignment: str
    null_indexes: tuple[int, ...]
    ambiguous_indexes: tuple[int, ...]
    non_finite_indexes: tuple[int, ...]
    stop_type: str
    truncated: bool
    tokens_evaluated: int
    tokens_cached: int
    # timings.cache_n: prompt tokens taken from the slot's KV instead of being decoded.
    cache_n: int
    # timings.prompt_n: prompt tokens decoded for this request.
    prompt_n: int


def validate_utf8(text: bytes) -> int:
    """Port of `validate_utf8` from llama.cpp v1.1.1, tools/server/server-common.cpp:1121.

    Returns the length of `text`, or less if a lead byte near the end lacks room for its
    character. It does not check continuation bytes, and must not: the server uses it to
    decide which tokens get a probability entry, so this has to make the same decisions.
    """
    for i in range(1, min(4, len(text)) + 1):
        byte = text[-i]
        for mask, lead, width in ((0xE0, 0xC0, 2), (0xF0, 0xE0, 3), (0xF8, 0xF0, 4)):
            if byte & mask == lead and i < width:
                return len(text) - i
    return len(text)


def _complete(text: bytes) -> bool:
    return validate_utf8(text) == len(text)


def _may_follow_skipped_tokens(text: bytes) -> bool:
    """Whether the server could have emitted `text` as one entry covering several tokens."""
    return _complete(text) and any(not _complete(text[:end]) for end in range(1, len(text)))


@dataclass(frozen=True)
class _Entry:
    token: int
    text: bytes
    logprob: float | None
    top_logprobs: tuple[dict[str, Any], ...]

    @property
    def non_finite(self) -> bool:
        return self.logprob is None or any(c["logprob"] is None for c in self.top_logprobs)


def _field(table: Mapping[str, Any], key: str, kind: type | tuple[type, ...]) -> Any:
    value = table.get(key)
    if not isinstance(value, kind) or isinstance(value, bool):
        raise MalformedResponse(f"field {key!r} is missing or has the wrong type: {value!r}")
    return value


def _flag(table: Mapping[str, Any], key: str) -> bool:
    value = table.get(key)
    if type(value) is not bool:
        raise MalformedResponse(f"field {key!r} is missing or has the wrong type: {value!r}")
    return value


def _token_ids(table: Mapping[str, Any]) -> tuple[int, ...]:
    tokens = _field(table, "tokens", list)
    if not all(type(token) is int for token in tokens):
        raise MalformedResponse(f"field 'tokens' is not a list of integers: {tokens!r}")
    return tuple(tokens)


def _logprob(table: Mapping[str, Any]) -> float | None:
    # A NaN in the engine arrives as null, because its JSON library writes it that way.
    if "logprob" in table and table["logprob"] is None:
        return None
    return float(_field(table, "logprob", (int, float)))


def _candidate(raw: object) -> dict[str, Any]:
    try:
        if not isinstance(raw, dict):
            raise MalformedResponse("not an object")
        return {"id": _field(raw, "id", int), "logprob": _logprob(raw)}
    except MalformedResponse as error:
        message = f"field 'top_logprobs' has a bad candidate {raw!r}: {error}"
        raise MalformedResponse(message) from error


def _entry(raw: object) -> _Entry:
    if not isinstance(raw, dict):
        raise MalformedResponse(f"probability entry is not an object: {raw!r}")
    values = _field(raw, "bytes", list)
    if not all(type(value) is int and 0 <= value <= 255 for value in values):
        raise MalformedResponse(f"field 'bytes' is not a list of bytes: {values!r}")
    top = tuple(_candidate(candidate) for candidate in _field(raw, "top_logprobs", list))
    return _Entry(_field(raw, "id", int), bytes(values), _logprob(raw), top)


def _positions(
    tokens: Sequence[int], entries: Sequence[_Entry], may_trail: bool
) -> list[list[int]]:
    """For each entry, the token indexes it occupies in at least one valid assignment.

    An assignment keeps the order of both lists and matches ids. Tokens without an entry
    are allowed before an entry that may follow skipped tokens, and after the last entry
    if `may_trail`.
    """
    may_skip = [_may_follow_skipped_tokens(entry.text) for entry in entries]
    matching = [[i for i, t in enumerate(tokens) if t == entry.token] for entry in entries]
    valid: list[list[int]] = []
    for j, candidates in enumerate(matching):
        before = valid[-1] if valid else [-1]
        reachable = set(before)
        valid.append(
            [
                i
                for i in candidates
                if i - 1 in reachable or (may_skip[j] and before and before[0] < i - 1)
            ]
        )
    after = [len(tokens)]
    for j in reversed(range(len(entries))):
        reachable = set(after)
        if j == len(entries) - 1:
            valid[j] = [i for i in valid[j] if i == len(tokens) - 1 or may_trail]
        else:
            valid[j] = [
                i
                for i in valid[j]
                if i + 1 in reachable or (may_skip[j + 1] and after and after[-1] > i + 1)
            ]
        after = valid[j]
    return valid


def _without_entry(
    n_tokens: int, entries: Sequence[_Entry], valid: Sequence[list[int]], may_trail: bool
) -> set[int]:
    """Token indexes that have no entry in at least one valid assignment."""
    if not entries:
        return set(range(n_tokens))
    free = set(range(valid[-1][0] + 1, n_tokens)) if may_trail else set()
    earliest = -1
    for entry, positions in zip(entries, valid, strict=True):
        if _may_follow_skipped_tokens(entry.text):
            free |= set(range(earliest + 1, positions[-1]))
        earliest = positions[0]
    return free


def _align(
    tokens: Sequence[int], entries: Sequence[_Entry], content: str
) -> tuple[list[_Entry | None], list[int], list[int]]:
    """The entry for each token, or None; the indexes where the owner is ambiguous; and the
    indexes that may own an entry with a non-finite logprob."""
    # Tokens left without any entry at the end mean the text ended inside a character,
    # which the server's JSON encoder always turns into U+FFFD.
    may_trail = "�" in content
    valid = _positions(tokens, entries, may_trail)
    if not all(valid) or (not entries and not may_trail):
        ids = [entry.token for entry in entries]
        raise MalformedResponse(f"probability entries {ids} cannot belong to tokens {tokens}")
    owners: dict[int, list[_Entry]] = {}
    for entry, positions in zip(entries, valid, strict=True):
        for index in positions:
            owners.setdefault(index, []).append(entry)
    free = _without_entry(len(tokens), entries, valid, may_trail)
    assigned: list[_Entry | None] = [None] * len(tokens)
    ambiguous = []
    for index, candidates in owners.items():
        if len(candidates) == 1 and index not in free:
            assigned[index] = candidates[0]
        else:
            ambiguous.append(index)
    non_finite = [i for i, candidates in owners.items() if any(e.non_finite for e in candidates)]
    return assigned, sorted(ambiguous), sorted(non_finite)


def parse_completion(reply: object) -> Completion:
    if not isinstance(reply, dict):
        raise MalformedResponse(f"completion reply is not an object: {reply!r}")
    tokens = _token_ids(reply)
    content: str = _field(reply, "content", str)
    # The server omits the key when no token at all completed a character.
    raw_entries = (
        _field(reply, "completion_probabilities", list)
        if ("completion_probabilities" in reply)
        else []
    )
    entries = [_entry(raw) for raw in raw_entries]
    assigned, ambiguous, non_finite = _align(tokens, entries, content)
    timings = _field(reply, "timings", dict)
    nulls = tuple(i for i, entry in enumerate(assigned) if entry is None)
    alignment = "ambiguous" if ambiguous else "utf8_gaps" if nulls else "exact"
    return Completion(
        generated_token_ids=tokens,
        generated_text=content,
        logprobs=tuple(entry.logprob if entry else None for entry in assigned),
        top_logprobs=tuple(entry.top_logprobs if entry else None for entry in assigned),
        alignment=alignment,
        null_indexes=nulls,
        ambiguous_indexes=tuple(ambiguous),
        non_finite_indexes=tuple(non_finite),
        stop_type=_field(reply, "stop_type", str),
        truncated=_flag(reply, "truncated"),
        tokens_evaluated=_field(reply, "tokens_evaluated", int),
        tokens_cached=_field(reply, "tokens_cached", int),
        cache_n=_field(timings, "cache_n", int),
        prompt_n=_field(timings, "prompt_n", int),
    )


def _parse_tokenize(reply: object) -> tuple[int, ...]:
    if not isinstance(reply, dict):
        raise MalformedResponse(f"tokenize reply is not an object: {reply!r}")
    return _token_ids(reply)


def completion_request(run: RunSettings, server: ServerSettings) -> dict[str, Any]:
    """Request fields for greedy decoding. With n_probs set, temperature 0 is what makes it so."""
    return {
        "n_predict": run.n_predict,
        "temperature": 0,
        "samplers": ["temperature"],
        "seed": run.seed,
        "n_probs": run.n_probs,
        "cache_prompt": server.cache_prompt,
        "id_slot": 0,
        "return_tokens": True,
        # Their defaults come from the server's own parameters (common/common.h:482).
        "n_keep": 0,
        "n_discard": 0,
    }


class Client:
    def __init__(self, port: int, timeout_s: float, exit_code: Callable[[], int | None]) -> None:
        self._base = f"http://127.0.0.1:{port}"
        self._timeout_s = timeout_s
        self._exit_code = exit_code

    def tokenize(self, text: str, *, add_special: bool, parse_special: bool) -> tuple[int, ...]:
        body = {"content": text, "add_special": add_special, "parse_special": parse_special}
        return self._request("/tokenize", body, _parse_tokenize)

    def completion(self, prompt_token_ids: Sequence[int], request: Mapping[str, Any]) -> Completion:
        body = {"prompt": list(prompt_token_ids), **request}
        return self._request("/completion", body, parse_completion)

    def save_slot(self, filename: str) -> dict[str, int]:
        """`n_saved` tokens and `n_written` bytes."""
        return self._slot("save", {"filename": filename}, ("n_saved", "n_written"))

    def restore_slot(self, filename: str) -> dict[str, int]:
        """`n_restored` tokens and `n_read` bytes."""
        return self._slot("restore", {"filename": filename}, ("n_restored", "n_read"))

    def erase_slot(self) -> dict[str, int]:
        return self._slot("erase", {}, ("n_erased",))

    def _slot(self, action: str, body: Mapping[str, str], keys: Sequence[str]) -> dict[str, int]:
        def parse(reply: object) -> dict[str, int]:
            if not isinstance(reply, dict):
                raise MalformedResponse(f"slot {action} reply is not an object: {reply!r}")
            return {key: _field(reply, key, int) for key in keys}

        return self._request(f"/slots/0?action={action}", body, parse)

    def _request(self, path: str, body: Mapping[str, Any], parse: Callable[[object], _T]) -> _T:
        raw = self._post(path, body)
        try:
            try:
                reply: object = json.loads(raw)
            except ValueError as error:
                raise MalformedResponse(f"{path} returned invalid JSON: {raw[:200]!r}") from error
            return parse(reply)
        except MalformedResponse as error:
            error.body = raw
            raise

    def _post(self, path: str, body: Mapping[str, Any]) -> bytes:
        request = urllib.request.Request(
            self._base + path, json.dumps(body).encode(), {"Content-Type": "application/json"}
        )
        try:
            with _opener.open(request, timeout=self._timeout_s) as response:
                raw: bytes = response.read()
        except urllib.error.HTTPError as error:
            refusal = error.read()
            message = f"{path} returned HTTP {error.code}: {refusal.decode(errors='replace')}"
            raise RequestFailed(message, error.code, refusal) from error
        except (urllib.error.URLError, http.client.HTTPException, OSError) as error:
            reason = error.reason if isinstance(error, urllib.error.URLError) else error
            if isinstance(reason, TimeoutError):
                message = f"{path} got no reply within {self._timeout_s} s"
                raise RequestTimeout(message) from error
            raise self._connection_error(path, error) from error
        return raw

    def _connection_error(self, path: str, error: Exception) -> ClientError:
        deadline = time.monotonic() + _CRASH_GRACE_S
        while (code := self._exit_code()) is None and time.monotonic() < deadline:
            time.sleep(0.05)
        if code is not None:
            return EngineCrashed(path, code)
        return RequestFailed(f"{path} failed while llama-server was running: {error!r}")
