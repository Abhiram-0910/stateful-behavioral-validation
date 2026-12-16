"""Typed experiment configuration loaded from TOML, and the server argv it implies."""

import dataclasses
import itertools
import re
import tomllib
import typing
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sbv.hashing import canonical_digest


class ConfigError(ValueError):
    """The configuration file or the model manifest is invalid."""


@dataclass(frozen=True)
class RunSettings:
    seed: int
    n_predict: int
    n_probs: int
    repeats: int
    add_special: bool
    parse_special: bool
    startup_timeout_s: int | float
    request_timeout_s: int | float
    stop_timeout_s: int | float


@dataclass(frozen=True)
class EngineRef:
    commit: str
    backend: str


@dataclass(frozen=True)
class ModelRef:
    name: str
    quant: str
    filename: str
    sha256: str


@dataclass(frozen=True)
class ServerSettings:
    flash_attn: str
    parallel: int
    fit: str
    kv_unified: bool
    cache_ram: int
    cache_prompt: bool
    cache_idle_slots: bool
    context_shift: bool
    cache_reuse: int
    checkpoint_min_step: int
    swa_full: bool
    ctx_checkpoints: int
    ctx_size: int
    gpu_layers: int | str
    device: str
    threads: int
    batch_size: int
    ubatch_size: int
    cache_type_k: str
    cache_type_v: str


@dataclass(frozen=True)
class EngineConfig:
    """One point of the server matrix."""

    id: str
    server: ServerSettings


@dataclass(frozen=True)
class Case:
    id: str
    turns: tuple[str, ...]


@dataclass(frozen=True)
class Experiment:
    run: RunSettings
    engine: EngineRef
    model: ModelRef
    configs: tuple[EngineConfig, ...]
    cases: tuple[Case, ...]
    text: str
    digest: str


_CHOICES: dict[str, tuple[object, ...]] = {
    "engine.backend": ("cpu", "cuda", "vulkan"),
    "server.flash_attn": ("on", "off"),
    "server.fit": ("off",),
}
# For the server settings here, 0 or a negative value means "choose for me" to llama-server.
_AT_LEAST_ONE = {
    "run.n_predict",
    "run.n_probs",
    "run.repeats",
    "server.parallel",
    "server.threads",
    "server.ctx_size",
    "server.batch_size",
    "server.ubatch_size",
}
_POSITIVE = {"run.startup_timeout_s", "run.request_timeout_s", "run.stop_timeout_s"}


def _check_keys(where: str, table: Mapping[str, Any], expected: set[str]) -> None:
    prefix = f"{where}." if where else ""
    for kind, keys in (("missing", expected - table.keys()), ("unknown", table.keys() - expected)):
        if keys:
            names = ", ".join(prefix + key for key in sorted(keys))
            raise ConfigError(f"{kind} key: {names}")


def _check_value(where: str, value: object, hint: Any) -> None:
    allowed = typing.get_args(hint) or (hint,)
    # Exact types: bool is a subclass of int, and `threads = true` must not mean 1.
    if type(value) not in allowed:
        names = " or ".join(t.__name__ for t in allowed)
        raise ConfigError(f"{where}: expected {names}, got {value!r}")
    if where in _CHOICES and value not in _CHOICES[where]:
        raise ConfigError(f"{where}: expected one of {_CHOICES[where]}, got {value!r}")
    if where in _AT_LEAST_ONE and typing.cast(int, value) < 1:
        raise ConfigError(f"{where}: must be at least 1, got {value!r}")
    if where in _POSITIVE and typing.cast(float, value) <= 0:
        raise ConfigError(f"{where}: must be greater than 0, got {value!r}")
    if (
        where == "server.gpu_layers"
        and value != "all"
        and (isinstance(value, str) or typing.cast(int, value) < 0)
    ):
        raise ConfigError(f'{where}: expected an integer of 0 or more, or "all", got {value!r}')
    if where == "engine.commit" and not re.fullmatch(r"[0-9a-f]{40}", str(value)):
        raise ConfigError(f"{where}: expected a full 40-character commit hash, got {value!r}")


def _table(where: str, table: object, cls: Any) -> dict[str, Any]:
    if not isinstance(table, dict):
        raise ConfigError(f"{where}: expected a table, got {table!r}")
    hints = typing.get_type_hints(cls)
    _check_keys(where, table, set(hints))
    for key, value in table.items():
        _check_value(f"{where}.{key}", value, hints[key])
    return table


def _find_model(manifest: Path, table: object) -> ModelRef:
    if not isinstance(table, dict):
        raise ConfigError(f"model: expected a table, got {table!r}")
    _check_keys("model", table, {"name", "quant"})
    for line in manifest.read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        fields = line.split("\t")
        if len(fields) != 6:
            raise ConfigError(f"{manifest}: expected 6 tab-separated fields, got {line!r}")
        name, quant, _repo, _revision, filename, sha256 = fields
        if (name, quant) == (table["name"], table["quant"]):
            return ModelRef(name, quant, filename, sha256)
    raise ConfigError(f"model {table['name']!r} {table['quant']!r} is not listed in {manifest}")


def _expand_server(table: object) -> list[ServerSettings]:
    if not isinstance(table, dict):
        raise ConfigError(f"server: expected a table, got {table!r}")
    _check_keys("server", table, {f.name for f in dataclasses.fields(ServerSettings)})
    axes = {key: value if isinstance(value, list) else [value] for key, value in table.items()}
    for key, values in axes.items():
        if not values or len(set(map(repr, values))) != len(values):
            raise ConfigError(f"server.{key}: a matrix axis needs distinct values, got {values!r}")
    # Field order, not file order, so reordering keys cannot reorder the work plan.
    keys = [f.name for f in dataclasses.fields(ServerSettings)]
    points = []
    for combination in itertools.product(*(axes[key] for key in keys)):
        point = dict(zip(keys, combination, strict=True))
        server = ServerSettings(**_table("server", point, ServerSettings))
        if server.cache_idle_slots and server.cache_ram == 0:
            raise ConfigError("server.cache_idle_slots = true needs server.cache_ram other than 0")
        points.append(server)
    return points


def _case(table: object) -> Case:
    if not isinstance(table, dict):
        raise ConfigError(f"cases: expected a table, got {table!r}")
    _check_keys("cases", table, {"id", "turns"})
    case_id, turns = table["id"], table["turns"]
    # The id becomes part of a record key and of a log filename.
    if not isinstance(case_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", case_id):
        raise ConfigError(f"cases.id: use letters, digits, '_' and '-', got {case_id!r}")
    if not isinstance(turns, list) or not turns:
        raise ConfigError(f"case {case_id}: turns must be a non-empty list, got {turns!r}")
    for turn in turns:
        if not isinstance(turn, dict):
            raise ConfigError(f"case {case_id}: each turn must be a table, got {turn!r}")
        _check_keys(f"cases.{case_id}.turns", turn, {"text"})
        _check_value(f"cases.{case_id}.turns.text", turn["text"], str)
    return Case(case_id, tuple(turn["text"] for turn in turns))


def _cases(value: object) -> tuple[Case, ...]:
    if not isinstance(value, list) or not value:
        raise ConfigError(f"cases: expected at least one [[cases]] table, got {value!r}")
    cases = tuple(_case(table) for table in value)
    ids = [case.id for case in cases]
    for case_id in ids:
        if ids.count(case_id) > 1:
            raise ConfigError(f"duplicate case id: {case_id}")
    return cases


def _config_id(run: RunSettings, engine: EngineRef, model: ModelRef, server: ServerSettings) -> str:
    identity = {
        "engine": dataclasses.asdict(engine),
        "model": {"name": model.name, "sha256": model.sha256},
        "server": dataclasses.asdict(server),
        "n_predict": run.n_predict,
        "n_probs": run.n_probs,
        "seed": run.seed,
        "add_special": run.add_special,
        "parse_special": run.parse_special,
    }
    return canonical_digest(identity)[:16]


def load_experiment(path: Path, manifest: Path) -> Experiment:
    text = path.read_text()
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as error:
        raise ConfigError(f"{path}: {error}") from error
    _check_keys("", data, {"run", "engine", "model", "server", "cases"})
    run = RunSettings(**_table("run", data["run"], RunSettings))
    engine = EngineRef(**_table("engine", data["engine"], EngineRef))
    model = _find_model(manifest, data["model"])
    configs = tuple(
        EngineConfig(_config_id(run, engine, model, server), server)
        for server in _expand_server(data["server"])
    )
    return Experiment(
        run, engine, model, configs, _cases(data["cases"]), text, canonical_digest(data)
    )


def server_argv(
    server: ServerSettings, *, binary: Path, model: Path, port: int | str, slot_dir: Path
) -> list[str]:
    """Full llama-server command line. Nothing that can change state is left to a default."""

    def switch(name: str, enabled: bool) -> str:
        return f"--{name}" if enabled else f"--no-{name}"

    argv = [
        str(binary),
        "--model", str(model),
        "--host", "127.0.0.1",
        "--port", str(port),
        "--flash-attn", server.flash_attn,
        "--parallel", str(server.parallel),
        "--fit", server.fit,
        switch("kv-unified", server.kv_unified),
        "--cache-ram", str(server.cache_ram),
        switch("cache-prompt", server.cache_prompt),
        switch("cache-idle-slots", server.cache_idle_slots),
        switch("context-shift", server.context_shift),
        "--cache-reuse", str(server.cache_reuse),
        "--checkpoint-min-step", str(server.checkpoint_min_step),
        "--ctx-checkpoints", str(server.ctx_checkpoints),
        "--ctx-size", str(server.ctx_size),
        "--gpu-layers", str(server.gpu_layers),
        "--device", server.device,
        "--threads", str(server.threads),
        "--batch-size", str(server.batch_size),
        "--ubatch-size", str(server.ubatch_size),
        "--cache-type-k", server.cache_type_k,
        "--cache-type-v", server.cache_type_v,
        "--slot-save-path", str(slot_dir),
        # The pinned engine logs device selection and layer offload at level 4, and the
        # default is 3. Fixed rather than configurable: it is evidence, not an experiment.
        "--log-verbosity", "4",
    ]  # fmt: skip
    # --swa-full has no negative form in the pinned engine.
    if server.swa_full:
        argv.append("--swa-full")
    return argv
