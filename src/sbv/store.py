"""Append-only run directory: a manifest written once and digest-checked JSONL records."""

import contextlib
import fcntl
import json
import logging
import os
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from sbv import __version__
from sbv.cases import Case, replayed_turns
from sbv.config import Experiment
from sbv.hashing import canonical_digest
from sbv.provenance import (
    Engine,
    build_facts,
    child_env,
    git_state,
    machine_facts,
    machine_fingerprint,
    source_digest,
)

logger = logging.getLogger(__name__)

SCHEMA = 2
# What must be unchanged for new records to belong with the existing ones.
_RESUME_FIELDS = {
    "config_digest": ("config_digest",),
    "plan": ("plan",),
    "binary_sha256": ("build", "build_info", "binary_sha256"),
    "model.sha256": ("model", "sha256"),
    "machine_fingerprint": ("machine_fingerprint",),
    "sbv_source_sha256": ("sbv_source_sha256",),
    "sbv_git_commit": ("sbv_git_commit",),
    "sbv_git_dirty": ("sbv_git_dirty",),
}


class StoreError(RuntimeError):
    """The run directory is inconsistent, or does not belong to this run."""


class RunLocked(StoreError):
    """Another sbv process is writing to the run directory."""


@contextlib.contextmanager
def run_lock(directory: Path) -> Iterator[None]:
    """Hold `directory` for one run. Take it before opening the store.

    The kernel drops a flock when its process ends, so a killed run leaves nothing to clear.
    """
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "run.lock").open("a") as file:
        try:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RunLocked(
                f"{directory} is in use by another sbv process. Wait for it to finish, "
                "or pass a different --out."
            ) from error
        yield


def replay_keys(key: str, case: Case) -> tuple[str, ...]:
    """The replay record keys that follow the stateful record `key` of `case`."""
    return tuple(f"{key}:replay-{turn}" for turn in replayed_turns(case))


def work_plan(experiment: Experiment) -> tuple[str, ...]:
    """Record keys in execution order: by configuration, then case, then repeat. Each stateful
    key is followed by its replay keys, which need the stateful record."""
    keys: list[str] = []
    for config in experiment.configs:
        for case in experiment.cases:
            for repeat in range(experiment.run.repeats):
                key = f"{config.id}:{case.id}:{repeat}"
                keys += [key, *replay_keys(key, case)]
    return tuple(keys)


def build_manifest(experiment: Experiment, engine: Engine, checkout: Path) -> dict[str, Any]:
    """Everything recorded once per run. `checkout` is the sbv source directory."""
    machine = machine_facts()
    commit, dirty = git_state(checkout)
    model = experiment.model
    return {
        "schema": SCHEMA,
        "sbv_version": __version__,
        "sbv_git_commit": commit,
        "sbv_git_dirty": dirty,
        "sbv_source_sha256": source_digest(),
        "config_toml": experiment.text,
        "config_digest": experiment.digest,
        "plan": list(work_plan(experiment)),
        "machine": machine,
        "machine_fingerprint": machine_fingerprint(machine),
        "build": build_facts(engine),
        "model": {"name": model.name, "quant": model.quant, "sha256": model.sha256},
        "stripped_env": child_env(os.environ)[1],
    }


def _sync_directory(directory: Path) -> None:
    descriptor = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _write_synced(path: Path, data: bytes, mode: str) -> None:
    with path.open(mode) as file:
        file.write(data)
        file.flush()
        os.fsync(file.fileno())


def _lookup(manifest: Mapping[str, Any], field: str, path: Path) -> Any:
    value: Any = manifest
    for key in _RESUME_FIELDS[field]:
        if not isinstance(value, Mapping) or key not in value:
            raise StoreError(f"manifest {path} has no {field}")
        value = value[key]
    return value


def _check_manifest(path: Path, current: Mapping[str, Any]) -> None:
    try:
        stored = json.loads(path.read_text())
    except ValueError as error:
        raise StoreError(f"cannot read manifest {path}: {error}") from error
    if not isinstance(stored, dict):
        raise StoreError(f"manifest {path} is not a JSON object")
    for field in _RESUME_FIELDS:
        before, now = _lookup(stored, field, path), _lookup(current, field, path)
        if before != now:
            raise StoreError(f"refusing to resume: {field} was {before}, is now {now}")


def _create_manifest(path: Path, manifest: Mapping[str, Any]) -> None:
    text = json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    # Rename into place, so a kill cannot leave a half-written manifest behind.
    partial = path.with_name(path.name + ".part")
    _write_synced(partial, text.encode(), "wb")
    partial.rename(path)
    _sync_directory(path.parent)


def _parse(line: bytes) -> dict[str, Any] | str:
    """The record on `line`, or a description of what is wrong with the line."""
    if not line.endswith(b"\n"):
        return "no trailing newline"
    try:
        record = json.loads(line)
    except ValueError as error:
        return f"invalid JSON: {error}"
    if not isinstance(record, dict):
        return "not a JSON object"
    body = {key: value for key, value in record.items() if key != "digest"}
    if record.get("digest") != canonical_digest(body):
        return "digest does not match the record"
    return record


def _check_position(where: str, record: Mapping[str, Any], index: int, plan: Sequence[str]) -> None:
    key = record.get("key")
    if key in plan[:index]:
        raise StoreError(f"{where}: duplicate record for {key}")
    if index >= len(plan):
        raise StoreError(f"{where}: record for {key} is beyond the {len(plan)} planned records")
    if key != plan[index]:
        raise StoreError(f"{where}: expected the record for {plan[index]}, found {key}")
    if record.get("seq") != index:
        raise StoreError(f"{where}: expected seq {index}, found seq {record.get('seq')}")


def _scan(path: Path, plan: Sequence[str]) -> tuple[list[dict[str, Any]], bytes]:
    """The good records, and the torn last line (empty if there is none).

    Reads only. Anything wrong other than a torn last line raises.
    """
    if not path.exists():
        return [], b""
    with path.open("rb") as file:
        lines = file.readlines()
    records: list[dict[str, Any]] = []
    for index, line in enumerate(lines):
        where = f"{path} line {index + 1}"
        record = _parse(line)
        if isinstance(record, str):
            if index == len(lines) - 1:
                return records, line
            raise StoreError(f"{where}: {record}")
        _check_position(where, record, index, plan)
        records.append(record)
    return records, b""


def read_run(directory: Path) -> tuple[dict[str, Any], list[dict[str, Any]], bytes]:
    """The manifest, the verified records and any torn last line. Changes nothing on disk."""
    path = directory / "manifest.json"
    try:
        manifest = json.loads(path.read_text())
    except (OSError, ValueError) as error:
        raise StoreError(f"cannot read manifest {path}: {error}") from error
    if not isinstance(manifest, dict) or not isinstance(manifest.get("plan"), list):
        raise StoreError(f"manifest {path} has no plan")
    records, torn = _scan(directory / "records.jsonl", manifest["plan"])
    return manifest, records, torn


def _quarantine(path: Path, torn: bytes) -> Path:
    number = 0
    while (target := path.with_name(f"{path.name}.torn-{number}")).exists():
        number += 1
    # The evidence is on disk before the original is shortened.
    _write_synced(target, torn, "xb")
    _sync_directory(path.parent)
    with path.open("r+b") as file:
        file.truncate(path.stat().st_size - len(torn))
        os.fsync(file.fileno())
    logger.warning("moved a torn last record from %s to %s", path, target)
    return target


class RunStore:
    def __init__(
        self, records: Path, plan: Sequence[str], done: int, quarantined: Path | None
    ) -> None:
        self._records = records
        self._plan = tuple(plan)
        self._done = done
        self.quarantined = quarantined

    @classmethod
    def open(cls, directory: Path, manifest: Mapping[str, Any]) -> "RunStore":
        """Create the run directory, or resume it if it holds a matching manifest.

        Nothing on disk is changed unless the manifest matches and every record before
        the last line is intact.
        """
        manifest_path = directory / "manifest.json"
        records = directory / "records.jsonl"
        if manifest_path.exists():
            _check_manifest(manifest_path, manifest)
        elif records.exists():
            raise StoreError(f"{records} exists but there is no manifest.json beside it")
        else:
            directory.mkdir(parents=True, exist_ok=True)
            _create_manifest(manifest_path, manifest)
        plan: list[str] = manifest["plan"]
        done, torn = _scan(records, plan)
        quarantined = _quarantine(records, torn) if torn else None
        return cls(records, plan, len(done), quarantined)

    @property
    def remaining(self) -> tuple[str, ...]:
        return self._plan[self._done :]

    def append(self, record: Mapping[str, Any]) -> None:
        if not self.remaining:
            raise StoreError(f"{self._records}: the run is already complete")
        if record.get("key") != self.remaining[0]:
            raise StoreError(
                f"{self._records}: expected {self.remaining[0]} next, got {record.get('key')}"
            )
        body = {**record, "seq": self._done}
        # The digest is of the JSON as it will be read back, where tuples are lists.
        body = json.loads(json.dumps(body, allow_nan=False))
        line = json.dumps(
            {**body, "digest": canonical_digest(body)},
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        )
        created = not self._records.exists()
        _write_synced(self._records, line.encode() + b"\n", "ab")
        if created:
            _sync_directory(self._records.parent)
        self._done += 1
