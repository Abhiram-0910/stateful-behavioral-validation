"""The JSON stored for what happened in a case."""

import dataclasses
import itertools
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from sbv.client import ClientError, Completion, MalformedResponse
from sbv.errors import ProbeError
from sbv.server import ServerError


def turn_record(completion: Completion, context: Mapping[str, Any]) -> dict[str, Any]:
    """One completed turn: what was sent (`context`) and every field kept from the reply."""
    return {**context, **dataclasses.asdict(completion)}


def _save_body(run_dir: Path, stem: str, body: bytes) -> str:
    (run_dir / "logs").mkdir(parents=True, exist_ok=True)
    for number in itertools.count():
        relative = f"logs/{stem}.reply-{number}.body"
        # Exclusive: an attempt that was killed before its record was written left evidence.
        try:
            with (run_dir / relative).open("xb") as file:
                file.write(body)
        except FileExistsError:
            continue
        return relative
    raise AssertionError("unreachable")


def error_record(
    error: ClientError | ServerError | ProbeError,
    run_dir: Path,
    stem: str,
    *,
    turn_index: int | None,
    log_tail: str,
) -> dict[str, Any]:
    body_path = None
    if isinstance(error, MalformedResponse):
        body_path = _save_body(run_dir, stem, error.body)
    return {
        "type": type(error).__name__,
        "message": str(error),
        "turn_index": turn_index,
        "exit_code": getattr(error, "exit_code", None),
        "log_tail": log_tail,
        "response_body": body_path,
    }
