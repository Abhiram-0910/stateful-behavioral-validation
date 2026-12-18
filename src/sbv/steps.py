"""One case's steps against llama-server: turns that continue by token ids, slot actions and
restarts. Each event is recorded on the turn after it, or in the error record."""

import contextlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sbv.cases import Case, Complete, Corrupt, replayed_turns
from sbv.client import Client, ClientError, RequestFailed, completion_request
from sbv.config import RunSettings, ServerSettings
from sbv.errors import ProbeError
from sbv.evidence import context_shifts, exercised
from sbv.hashing import sha256_file
from sbv.records import error_record, turn_record
from sbv.server import Server, ServerError
from sbv.slotfile import corrupt

# The engine's answer to a slot file it will not load (server-context.cpp:3318).
_REFUSED_RESTORE = "Unable to restore slot: "


@dataclass(frozen=True)
class CaseSetup:
    run: RunSettings
    server: ServerSettings
    out: Path
    stem: str
    # A not yet started server that logs to the given path.
    new_server: Callable[[Path], Server]


@dataclass(frozen=True)
class CaseResult:
    turns: list[dict[str, Any]]
    # The first process, whose arguments and environment the record keeps.
    first_server: Server
    error: dict[str, Any] | None
    # State events after the last completed turn. Only an error leaves any.
    pending_events: list[dict[str, Any]]


@dataclass
class _State:
    setup: CaseSetup
    servers: contextlib.ExitStack
    server: Server
    replayed: tuple[int, ...]
    turns: list[dict[str, Any]] = field(default_factory=list)
    # Every process started, and for each turn the position of the process that served it.
    processes: list[Server] = field(default_factory=list)
    turn_process: list[int] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)
    turn_index: int | None = None
    restarts: int = 0
    # The last turn's prompt, its prompt and generated ids, and its scripted reply.
    prompt: tuple[int, ...] = ()
    history: tuple[int, ...] = ()
    reply: str | None = None
    # The tokens slot 0 holds, and those it held at the last save.
    slot: tuple[int, ...] = ()
    saved: tuple[int, ...] = ()

    @property
    def client(self) -> Client:
        timeout = self.setup.run.request_timeout_s
        return Client(self.server.port, timeout, self.server.exit_code)

    @property
    def slot_file(self) -> str:
        return f"{self.setup.stem}.slot"


def _start(state: _State, server: Server, log: str) -> None:
    # Set before starting, so that a startup failure reads this process's log.
    state.server = server
    state.processes.append(server)
    state.servers.enter_context(server)
    state.events.append({"event": "server_start", "pid": server.pid, "server_log": log})


def expected_cache_n(slot: Sequence[int], prompt: Sequence[int]) -> int:
    """The `timings.cache_n` the engine reports: the prefix it shares with the slot, less one
    when that is the whole prompt, since one token must be decoded (server-context.cpp:4106,
    4292)."""
    common = 0
    while common < min(len(slot), len(prompt)) and slot[common] == prompt[common]:
        common += 1
    return common - 1 if common == len(prompt) and common > 0 else common


def _complete(state: _State, step: Complete) -> None:
    run, server = state.setup.run, state.setup.server
    index = state.turn_index = len(state.turns)
    # After a shift the conversation no longer fits in n_ctx, and nothing state-free could
    # replay what follows it (T3 plan, section 2).
    if state.turns and server.context_shift and state.turns[-1]["truncated"]:
        raise ProbeError(f"turn {index} follows a context shift in turn {index - 1}")
    # BOS only at the start of the conversation, never in the middle of it.
    options = {"add_special": run.add_special and index == 0, "parse_special": run.parse_special}
    client = state.client
    start = state.history
    if state.reply is not None:
        # The scripted reply stands in for the generated tokens, which are never re-tokenized.
        reply_options = {"add_special": False, "parse_special": run.parse_special}
        start = (*state.prompt, *client.tokenize(state.reply, **reply_options))
    prompt = (*start, *client.tokenize(step.text, **options))
    n_predict = run.n_predict if step.n_predict is None else step.n_predict
    request = {**completion_request(run, server), "n_predict": n_predict}
    completion = client.completion(prompt, request)
    sent = {
        "prompt_text": step.text,
        # The scripted reply to the previous turn, sent before prompt_text.
        "reply_text": state.reply,
        "tokenize": options,
        "prompt_token_ids": prompt,
    }
    _add_turn(
        state,
        {
            "index": index,
            **turn_record(completion, {**sent, "request": request}),
            "cache_n_expected": expected_cache_n(state.slot, prompt) if server.cache_prompt else 0,
            "expected": list(step.expect),
            "replayed": index in state.replayed,
        },
    )
    state.prompt, state.reply = prompt, step.reply
    state.history = (*prompt, *completion.generated_token_ids)
    # The last generated token is sampled but never decoded, so the slot lacks it.
    state.slot = state.history[:-1]


def _add_turn(state: _State, turn: dict[str, Any]) -> None:
    state.turns.append({**turn, "state_events": state.events})
    state.turn_process.append(len(state.processes) - 1)
    state.events = []


def _add_evidence(state: _State, stateful: bool) -> None:
    for number, server in enumerate(state.processes):
        turns = [t for t, p in zip(state.turns, state.turn_process, strict=True) if p == number]
        lengths = [len(turn["prompt_token_ids"]) for turn in turns]
        for turn, shifts in zip(turns, context_shifts(server.log_text(), lengths), strict=True):
            turn["context_shifts"] = shifts
            if stateful:
                turn.update(exercised(turn, state.setup.server))


def _save(state: _State) -> None:
    counts = state.client.save_slot(state.slot_file)
    digest = sha256_file(state.setup.out / "slots" / state.slot_file)
    state.events.append({"event": "save", "filename": state.slot_file, **counts, "sha256": digest})
    state.saved = state.slot


def _erase(state: _State) -> None:
    state.events.append({"event": "erase", **state.client.erase_slot()})
    state.slot = ()


def _restart(state: _State) -> None:
    state.events.append({"event": "restart", "old_pid": state.server.pid})
    state.server.stop()
    state.restarts += 1
    log = f"logs/{state.setup.stem}.restart-{state.restarts}.log"
    _start(state, state.setup.new_server(state.setup.out / log), log)
    state.slot = ()


def _refusal(error: ClientError) -> str | None:
    """The engine's message when it refused the slot file, otherwise None."""
    if not isinstance(error, RequestFailed) or error.status != 400:
        return None
    try:
        message = json.loads(error.body)["error"]["message"]
    except (ValueError, KeyError, TypeError):
        return None
    return message if isinstance(message, str) and message.startswith(_REFUSED_RESTORE) else None


def _restore(state: _State) -> None:
    try:
        counts = state.client.restore_slot(state.slot_file)
    except ClientError as error:
        message = _refusal(error)
        if message is None:
            # The attempt is evidence even though it has no outcome.
            state.events.append({"event": "restore", "accepted": None})
            raise
        # A refusal is a result, and the engine has cleared the slot (sc:3317).
        event = {"event": "restore", "accepted": False, "http_status": 400, "message": message}
        state.events.append(event)
        state.slot = ()
        return
    state.events.append({"event": "restore", "accepted": True, **counts})
    state.slot = state.saved


_ACTIONS: dict[str, Callable[[_State], None]] = {
    "save": _save,
    "erase": _erase,
    "restart": _restart,
    "restore": _restore,
}


def _execute(
    setup: CaseSetup, replayed: tuple[int, ...], body: Callable[[_State], None], stateful: bool
) -> CaseResult:
    """Start the first server, run `body`, add the evidence from the logs, and turn any
    failure into an error record."""
    log = f"logs/{setup.stem}.log"
    failure: ClientError | ServerError | ProbeError | None = None
    with contextlib.ExitStack() as servers:
        state = _State(setup, servers, setup.new_server(setup.out / log), replayed)
        first = state.server
        try:
            _start(state, first, log)
            body(state)
        except (ServerError, ClientError, ProbeError) as error:
            failure = error
    if failure is None:
        # The logs are complete only now that every process has stopped.
        try:
            _add_evidence(state, stateful)
        except ProbeError as error:
            failure = error
    if failure is None:
        return CaseResult(state.turns, first, None, [])
    # Read after the processes have stopped: the engine writes its log from another thread.
    tail = state.server.log_tail(state.server.log_offset)
    stored = error_record(
        failure, setup.out, setup.stem, turn_index=state.turn_index, log_tail=tail
    )
    return CaseResult(state.turns, first, stored, state.events)


def run_case(case: Case, setup: CaseSetup) -> CaseResult:
    def steps(state: _State) -> None:
        for step in case.steps:
            if isinstance(step, Complete):
                _complete(state, step)
            elif isinstance(step, Corrupt):
                path = setup.out / "slots" / state.slot_file
                state.events.append(corrupt(path, step.offset, step.xor))
            else:
                _ACTIONS[step.do](state)

    return _execute(setup, replayed_turns(case), steps, stateful=True)


def run_replay(turn: Mapping[str, Any], setup: CaseSetup) -> CaseResult:
    """`turn` of a stateful record sent again as it was sent, to a fresh process, without the
    prompt cache. `setup.server` must have the prompt cache off as well."""

    def replay(state: _State) -> None:
        state.turn_index = turn["index"]
        sent = {"prompt_token_ids": turn["prompt_token_ids"]}
        request = {**turn["request"], "cache_prompt": False}
        completion = state.client.completion(turn["prompt_token_ids"], request)
        record = turn_record(completion, {**sent, "request": request})
        _add_turn(state, {"index": turn["index"], **record})

    return _execute(setup, (), replay, stateful=False)
