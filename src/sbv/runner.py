"""Runs an experiment: fresh llama-server processes for every configuration, case and repeat."""

import dataclasses
import logging
import shlex
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sbv.config import Experiment, ServerSettings, load_experiment, server_argv
from sbv.provenance import Engine, find_engine, find_model
from sbv.server import Server
from sbv.steps import CaseResult, CaseSetup, run_case, run_replay
from sbv.store import (
    SCHEMA,
    RunStore,
    StoreError,
    build_manifest,
    read_run,
    replay_keys,
    run_lock,
)

logger = logging.getLogger(__name__)

# Relative to the working directory, so recorded paths never contain a home directory.
ENGINES = Path("engines")
MODELS = Path("models")
MODEL_MANIFEST = Path("scripts/models.tsv")
_CHECKOUT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class _Context:
    experiment: Experiment
    out: Path
    engine: Engine
    model_path: Path
    manifest: dict[str, Any]


def dry_run_commands(config_path: Path, out: Path) -> list[tuple[str, str]]:
    """Each configuration id with its server command. The port is chosen at start."""
    experiment = load_experiment(config_path, MODEL_MANIFEST)
    ref = experiment.engine
    binary = ENGINES / ref.commit[:12] / ref.backend / "bin" / "llama-server"
    model = MODELS / experiment.model.filename
    return [
        (
            config.id,
            shlex.join(
                server_argv(
                    config.server, binary=binary, model=model, port="PORT", slot_dir=out / "slots"
                )
            ),
        )
        for config in experiment.configs
    ]


def _provenance(context: _Context) -> dict[str, Any]:
    return {
        "seed": context.experiment.run.seed,
        "engine": {
            "commit": context.engine.ref.commit,
            "backend": context.engine.ref.backend,
            "binary_sha256": context.engine.binary_sha256,
            "devices": context.manifest["build"]["devices"],
        },
        "model": context.manifest["model"],
        "machine_fingerprint": context.manifest["machine_fingerprint"],
    }


def _setup(context: _Context, server: ServerSettings, stem: str) -> CaseSetup:
    run = context.experiment.run

    def argv_for_port(port: int) -> list[str]:
        return server_argv(
            server,
            binary=context.engine.binary,
            model=context.model_path,
            port=port,
            slot_dir=context.out / "slots",
        )

    def new_server(log: Path) -> Server:
        return Server(argv_for_port, log, run.startup_timeout_s, run.stop_timeout_s)

    return CaseSetup(run, server, context.out, stem, new_server)


def _outcome(result: CaseResult, log: str) -> dict[str, Any]:
    fields = {
        "status": "error" if result.error else "ok",
        "server_args": result.first_server.argv,
        "stripped_env": result.first_server.stripped_env,
        "server_log": log,
        "turns": result.turns,
        "error": result.error,
    }
    if result.error:
        fields["pending_events"] = result.pending_events
    return fields


def _stateful_record(context: _Context, key: str) -> dict[str, Any]:
    config_id, case_id, repeat = key.split(":")
    config = next(c for c in context.experiment.configs if c.id == config_id)
    case = next(c for c in context.experiment.cases if c.id == case_id)
    stem = f"{config_id}.{case_id}.{repeat}"
    result = run_case(case, _setup(context, config.server, stem))
    return {
        "schema": SCHEMA,
        "kind": "stateful",
        "key": key,
        "config_id": config_id,
        "case_id": case_id,
        "repeat": int(repeat),
        **_provenance(context),
        "replays": list(replay_keys(key, case)),
        **_outcome(result, f"logs/{stem}.log"),
    }


def _replay_record(
    context: _Context, key: str, stateful: Mapping[str, Any] | None
) -> dict[str, Any]:
    stateful_key, _, name = key.rpartition(":")
    turn_index = int(name.removeprefix("replay-"))
    # The plan puts every replay key right after its stateful key.
    if stateful is None or stateful["key"] != stateful_key:
        raise StoreError(f"{key}: the record before it is not {stateful_key}")
    config_id, case_id, repeat = stateful_key.split(":")
    record = {
        "schema": SCHEMA,
        "kind": "replay",
        "key": key,
        "replay_of": {"key": stateful_key, "turn_index": turn_index},
        "config_id": config_id,
        "case_id": case_id,
        "repeat": int(repeat),
        **_provenance(context),
    }
    turn = next((t for t in stateful["turns"] if t["index"] == turn_index), None)
    if turn is None:
        reason = f"turn {turn_index} of {stateful_key} did not complete"
        nothing_run = {"server_args": None, "stripped_env": None, "server_log": None}
        return {
            **record,
            "status": "skipped",
            "reason": reason,
            **nothing_run,
            "turns": [],
            "error": None,
        }
    config = next(c for c in context.experiment.configs if c.id == config_id)
    stem = f"{config_id}.{case_id}.{repeat}.replay-{turn_index}"
    server = dataclasses.replace(config.server, cache_prompt=False)
    result = run_replay(turn, _setup(context, server, stem))
    return {**record, **_outcome(result, f"logs/{stem}.log")}


def run_experiment(config_path: Path, out: Path) -> int:
    """Run or resume the experiment in `out`. Returns the number of error records in the run."""
    experiment = load_experiment(config_path, MODEL_MANIFEST)
    engine = find_engine(ENGINES, experiment.engine)
    model_path = find_model(MODELS, experiment.model)
    with run_lock(out):
        manifest = build_manifest(experiment, engine, _CHECKOUT)
        store = RunStore.open(out, manifest)
        (out / "slots").mkdir(exist_ok=True)
        context = _Context(experiment, out, engine, model_path, manifest)
        remaining = store.remaining
        # The record each replay key reads; on resume, the last stateful one stored.
        done = read_run(out)[1]
        stateful = next((r for r in reversed(done) if r.get("kind") == "stateful"), None)
        for number, key in enumerate(remaining, 1):
            if key.count(":") == 3:
                record = _replay_record(context, key, stateful)
            else:
                record = stateful = _stateful_record(context, key)
            store.append(record)
            logger.info("%d/%d %s %s", number, len(remaining), key, record["status"])
        _, records, _ = read_run(out)
    return sum(record["status"] == "error" for record in records)
