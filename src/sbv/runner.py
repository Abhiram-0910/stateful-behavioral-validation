"""Runs an experiment: fresh llama-server processes for every configuration, case and repeat."""

import functools
import logging
import shlex
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sbv.config import EngineConfig, Experiment, load_experiment, server_argv
from sbv.provenance import Engine, find_engine, find_model
from sbv.server import Server
from sbv.steps import CaseSetup, run_case
from sbv.store import SCHEMA, RunStore, build_manifest, read_run, run_lock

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


def _run_key(context: _Context, key: str) -> dict[str, Any]:
    config_id, case_id, repeat = key.split(":")
    experiment = context.experiment
    config = next(c for c in experiment.configs if c.id == config_id)
    case = next(c for c in experiment.cases if c.id == case_id)
    stem = f"{config_id}.{case_id}.{repeat}"
    argv_for_port = functools.partial(
        _argv, config, context.engine.binary, context.model_path, context.out / "slots"
    )
    run = experiment.run

    def new_server(log: Path) -> Server:
        return Server(argv_for_port, log, run.startup_timeout_s, run.stop_timeout_s)

    result = run_case(case, CaseSetup(run, config.server, context.out, stem, new_server))
    record = {
        "schema": SCHEMA,
        "key": key,
        "status": "error" if result.error else "ok",
        "config_id": config_id,
        "case_id": case_id,
        "repeat": int(repeat),
        "seed": run.seed,
        "engine": {
            "commit": context.engine.ref.commit,
            "backend": context.engine.ref.backend,
            "binary_sha256": context.engine.binary_sha256,
            "devices": context.manifest["build"]["devices"],
        },
        "model": context.manifest["model"],
        "machine_fingerprint": context.manifest["machine_fingerprint"],
        "server_args": result.first_server.argv,
        "stripped_env": result.first_server.stripped_env,
        "server_log": f"logs/{stem}.log",
        "turns": result.turns,
        "error": result.error,
    }
    if result.error:
        record["pending_events"] = result.pending_events
    return record


def _argv(config: EngineConfig, binary: Path, model: Path, slots: Path, port: int) -> list[str]:
    return server_argv(config.server, binary=binary, model=model, port=port, slot_dir=slots)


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
        for number, key in enumerate(remaining, 1):
            record = _run_key(context, key)
            store.append(record)
            logger.info("%d/%d %s %s", number, len(remaining), key, record["status"])
        _, records, _ = read_run(out)
    return sum(record["status"] == "error" for record in records)
