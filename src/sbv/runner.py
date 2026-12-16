"""Runs an experiment: a fresh llama-server for every configuration, case and repeat."""

import functools
import logging
import shlex
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sbv.cases import Case, Complete
from sbv.client import Client, ClientError, completion_request
from sbv.config import EngineConfig, Experiment, load_experiment, server_argv
from sbv.provenance import Engine, find_engine, find_model
from sbv.records import error_record, turn_record
from sbv.server import Server, ServerError
from sbv.store import RunStore, build_manifest, read_run, run_lock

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


def _run_turn(client: Client, context: _Context, config: EngineConfig, text: str) -> dict[str, Any]:
    run = context.experiment.run
    options = {"add_special": run.add_special, "parse_special": run.parse_special}
    prompt = client.tokenize(text, **options)
    request = completion_request(run, config.server)
    completion = client.completion(prompt, request)
    sent = {"prompt_text": text, "tokenize": options, "prompt_token_ids": prompt}
    return turn_record(completion, {**sent, "request": request})


def _run_turns(
    server: Server, context: _Context, config: EngineConfig, case: Case, stem: str
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """The completed turns, and the error record if the case did not finish."""
    run = context.experiment.run
    turns: list[dict[str, Any]] = []
    turn_index = None
    try:
        with server:
            client = Client(server.port, run.request_timeout_s, server.exit_code)
            events = [{"event": "server_start", "pid": server.pid}]
            texts = [step.text for step in case.steps if isinstance(step, Complete)]
            for turn_index, text in enumerate(texts):
                turn = _run_turn(client, context, config, text)
                turns.append({"index": turn_index, **turn, "state_events": events})
                events = []
    except (ServerError, ClientError) as failure:
        error = error_record(
            failure, context.out, stem, turn_index=turn_index, log_tail=server.log_tail()
        )
        return turns, error
    return turns, None


def _run_key(context: _Context, key: str) -> dict[str, Any]:
    config_id, case_id, repeat = key.split(":")
    experiment = context.experiment
    config = next(c for c in experiment.configs if c.id == config_id)
    case = next(c for c in experiment.cases if c.id == case_id)
    stem = f"{config_id}.{case_id}.{repeat}"
    log = f"logs/{stem}.log"
    argv_for_port = functools.partial(
        _argv, config, context.engine.binary, context.model_path, context.out / "slots"
    )
    server = Server(
        argv_for_port,
        context.out / log,
        experiment.run.startup_timeout_s,
        experiment.run.stop_timeout_s,
    )
    turns, error = _run_turns(server, context, config, case, stem)
    return {
        "schema": 1,
        "key": key,
        "status": "error" if error else "ok",
        "config_id": config_id,
        "case_id": case_id,
        "repeat": int(repeat),
        "seed": experiment.run.seed,
        "engine": {
            "commit": context.engine.ref.commit,
            "backend": context.engine.ref.backend,
            "binary_sha256": context.engine.binary_sha256,
            "devices": context.manifest["build"]["devices"],
        },
        "model": context.manifest["model"],
        "machine_fingerprint": context.manifest["machine_fingerprint"],
        "server_args": server.argv,
        "stripped_env": server.stripped_env,
        "server_log": log,
        "turns": turns,
        "error": error,
    }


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
