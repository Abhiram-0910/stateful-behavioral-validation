"""TOML configuration: validation, matrix expansion, config IDs and server argv."""

import dataclasses
import re
from pathlib import Path
from typing import Any

import pytest

from sbv.cases import Complete
from sbv.config import Experiment, load_experiment, server_argv
from sbv.errors import ConfigError
from sbv.hashing import canonical_digest

RUN: dict[str, Any] = {
    "seed": 42,
    "n_predict": 64,
    "n_probs": 10,
    "repeats": 2,
    "add_special": True,
    "parse_special": False,
    "startup_timeout_s": 180,
    "request_timeout_s": 300,
    "stop_timeout_s": 10,
}
ENGINE: dict[str, Any] = {"commit": "1579b02545274244eb159d204218d8dfab37baf0", "backend": "cpu"}
MODEL: dict[str, Any] = {"name": "tiny", "quant": "Q4_K_M"}
SERVER: dict[str, Any] = {
    "flash_attn": "off",
    "parallel": 1,
    "fit": "off",
    "kv_unified": False,
    "cache_ram": 0,
    "cache_prompt": False,
    "cache_idle_slots": False,
    "context_shift": False,
    "cache_reuse": 0,
    "checkpoint_min_step": 8192,
    "swa_full": False,
    "ctx_checkpoints": 0,
    "ctx_size": 2048,
    "gpu_layers": 0,
    "device": "none",
    "threads": 8,
    "batch_size": 2048,
    "ubatch_size": 512,
    "cache_type_k": "f16",
    "cache_type_v": "f16",
}
TABLES = {"run": RUN, "engine": ENGINE, "model": MODEL, "server": SERVER}
CASES = '[[cases]]\nid = "capital"\nturns = [{ text = "The capital of France is" }]\n'


def toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, str):
        return f'"{value}"'
    if isinstance(value, list):
        return "[" + ", ".join(toml_value(v) for v in value) + "]"
    return str(value)


def toml_text(tables: dict[str, dict[str, Any]], cases: str = CASES) -> str:
    lines = []
    for name, table in tables.items():
        lines.append(f"[{name}]")
        lines += [f"{key} = {toml_value(value)}" for key, value in table.items()]
    return "\n".join(lines) + "\n" + cases


def changed(table: str, **values: Any) -> dict[str, dict[str, Any]]:
    return {**TABLES, table: {**TABLES[table], **values}}


@pytest.fixture
def load(tmp_path: Path) -> Any:
    manifest = tmp_path / "models.tsv"
    manifest.write_text(f"# header\ntiny\tQ4_K_M\torg/tiny\t{'a' * 40}\ttiny.gguf\t{'b' * 64}\n")

    def _load(
        tables: dict[str, dict[str, Any]] = TABLES, cases: str = CASES, text: str | None = None
    ) -> Experiment:
        path = tmp_path / "config.toml"
        path.write_text(toml_text(tables, cases) if text is None else text)
        return load_experiment(path, manifest)

    return _load


def test_valid_file_loads(load: Any) -> None:
    experiment = load()
    assert experiment.run.seed == 42
    assert experiment.engine.backend == "cpu"
    assert experiment.model.filename == "tiny.gguf"
    assert experiment.model.sha256 == "b" * 64
    assert len(experiment.configs) == 1
    assert experiment.configs[0].server.ctx_size == 2048
    assert experiment.cases[0].id == "capital"
    assert experiment.cases[0].steps == (Complete("The capital of France is"),)
    assert re.fullmatch(r"[0-9a-f]{64}", experiment.digest)


@pytest.mark.parametrize(
    ("table", "key"), [(name, key) for name, keys in TABLES.items() for key in keys]
)
def test_each_missing_key_is_named(load: Any, table: str, key: str) -> None:
    without = {k: v for k, v in TABLES[table].items() if k != key}
    with pytest.raises(ConfigError, match=rf"missing key.*{table}\.{key}"):
        load({**TABLES, table: without})


@pytest.mark.parametrize("table", TABLES)
def test_unknown_key_is_named(load: Any, table: str) -> None:
    with pytest.raises(ConfigError, match=rf"unknown key.*{table}\.surprise"):
        load(changed(table, surprise=1))


def test_unknown_table_is_named(load: Any) -> None:
    with pytest.raises(ConfigError, match=r"unknown key.*surprise"):
        load({**TABLES, "surprise": {"x": 1}})


def test_missing_table_is_named(load: Any) -> None:
    with pytest.raises(ConfigError, match=r"missing key.*engine"):
        load({k: v for k, v in TABLES.items() if k != "engine"})


@pytest.mark.parametrize(
    ("table", "key", "value"),
    [
        ("run", "seed", "42"),
        ("run", "repeats", 0),
        ("run", "n_predict", -1),
        ("run", "n_probs", 0),
        ("run", "request_timeout_s", 0),
        ("run", "add_special", 1),
        ("engine", "backend", "metal"),
        ("engine", "commit", "v1.1.1"),
        ("server", "parallel", 0),
        ("server", "threads", True),
        ("server", "flash_attn", "auto"),
        ("server", "fit", "on"),
        ("server", "gpu_layers", "auto"),
    ],
)
def test_bad_value_is_named(load: Any, table: str, key: str, value: Any) -> None:
    with pytest.raises(ConfigError, match=rf"{table}\.{key}"):
        load(changed(table, **{key: value}))


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("threads", 0),
        ("threads", -1),
        ("ctx_size", 0),
        ("ctx_size", -1),
        ("batch_size", 0),
        ("batch_size", -1),
        ("ubatch_size", 0),
        ("ubatch_size", -1),
        ("gpu_layers", -1),
        ("gpu_layers", -2),
    ],
)
def test_value_the_server_would_choose_for_itself_is_rejected(
    load: Any, key: str, value: int
) -> None:
    with pytest.raises(ConfigError, match=rf"server\.{key}.*got {value}$"):
        load(changed("server", **{key: value}))


@pytest.mark.parametrize("value", [-1, 0])
def test_auto_value_inside_a_matrix_axis_is_rejected(load: Any, value: int) -> None:
    with pytest.raises(ConfigError, match=r"server\.threads"):
        load(changed("server", threads=[4, value]))


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("threads", 1),
        ("ctx_size", 1),
        ("batch_size", 1),
        ("ubatch_size", 1),
        ("gpu_layers", 0),
        ("gpu_layers", "all"),
    ],
)
def test_smallest_explicit_value_is_accepted(load: Any, key: str, value: int | str) -> None:
    experiment = load(changed("server", **{key: value}))
    assert getattr(experiment.configs[0].server, key) == value


def test_invalid_toml_is_a_config_error(load: Any) -> None:
    with pytest.raises(ConfigError, match=r"config\.toml"):
        load(text="[run\n")


def test_model_not_in_manifest_is_named(load: Any) -> None:
    with pytest.raises(ConfigError, match=r"tiny.*Q2_K"):
        load(changed("model", quant="Q2_K"))


def test_two_value_axis_gives_two_configs_in_order(load: Any) -> None:
    experiment = load(changed("server", flash_attn=["off", "on"]))
    assert [c.server.flash_attn for c in experiment.configs] == ["off", "on"]
    assert len({c.id for c in experiment.configs}) == 2


def test_two_axes_give_the_cartesian_product(load: Any) -> None:
    experiment = load(changed("server", flash_attn=["off", "on"], threads=[4, 8]))
    points = [(c.server.flash_attn, c.server.threads) for c in experiment.configs]
    assert points == [("off", 4), ("off", 8), ("on", 4), ("on", 8)]


@pytest.mark.parametrize("values", [[], [4, 4]], ids=["empty", "duplicate"])
def test_degenerate_axis_is_rejected(load: Any, values: list[int]) -> None:
    with pytest.raises(ConfigError, match=r"server\.threads"):
        load(changed("server", threads=values))


def test_id_is_stable_across_key_order(load: Any) -> None:
    reordered = {name: dict(reversed(table.items())) for name, table in TABLES.items()}
    assert load(reordered).configs[0].id == load().configs[0].id
    assert load(reordered).digest == load().digest


@pytest.mark.parametrize(
    ("table", "key", "value"),
    [
        ("run", "seed", 43),
        ("run", "n_predict", 65),
        ("run", "n_probs", 11),
        ("run", "add_special", False),
        ("run", "parse_special", True),
        ("engine", "backend", "cuda"),
        ("engine", "commit", "c" * 40),
        ("server", "ctx_size", 4096),
        ("server", "swa_full", True),
        ("server", "cache_prompt", True),
    ],
)
def test_id_changes_with_each_identifying_value(
    load: Any, table: str, key: str, value: Any
) -> None:
    assert load(changed(table, **{key: value})).configs[0].id != load().configs[0].id


@pytest.mark.parametrize("key", ["repeats", "startup_timeout_s", "stop_timeout_s"])
def test_id_ignores_values_that_cannot_change_output(load: Any, key: str) -> None:
    other = load(changed("run", **{key: 7}))
    assert other.configs[0].id == load().configs[0].id
    assert other.digest != load().digest


def test_dataclasses_are_frozen(load: Any) -> None:
    experiment = load()
    with pytest.raises(dataclasses.FrozenInstanceError):
        experiment.configs[0].server.threads = 99


def test_idle_slot_cache_without_cache_ram_is_rejected(load: Any) -> None:
    with pytest.raises(ConfigError, match=r"cache_idle_slots.*cache_ram"):
        load(changed("server", cache_idle_slots=True, cache_ram=0))


def test_idle_slot_cache_with_cache_ram_is_accepted(load: Any) -> None:
    assert load(changed("server", cache_idle_slots=True, cache_ram=512)).configs


@pytest.mark.parametrize("kind", ["q8_0", "q4_0", "q4_1", "iq4_nl", "q5_0", "q5_1"])
def test_quantized_v_cache_without_flash_attention_is_rejected(load: Any, kind: str) -> None:
    # src/llama-context.cpp:4580 in the pinned engine refuses to create the context.
    with pytest.raises(ConfigError, match=rf"cache_type_v = {kind} needs server\.flash_attn"):
        load(changed("server", cache_type_v=kind, flash_attn="off"))


def test_one_bad_point_of_a_matrix_rejects_the_file(load: Any) -> None:
    with pytest.raises(ConfigError, match=r"cache_type_v = q8_0"):
        load(changed("server", cache_type_v=["f16", "q8_0"], flash_attn=["off", "on"]))


@pytest.mark.parametrize(
    ("k", "v", "flash_attn"),
    [
        ("q8_0", "f16", "off"),
        ("q8_0", "q8_0", "on"),
        ("f16", "bf16", "off"),
        ("f16", "f8_e4m3", "off"),
    ],
)
def test_other_kv_types_load(load: Any, k: str, v: str, flash_attn: str) -> None:
    server = load(changed("server", cache_type_k=k, cache_type_v=v, flash_attn=flash_attn))
    assert (server.configs[0].server.cache_type_k, server.configs[0].server.cache_type_v) == (k, v)


@pytest.mark.parametrize(
    ("cases", "message"),
    [
        ("", "missing key.*cases"),
        ("cases = []\n", "cases"),
        (CASES + CASES, "duplicate.*capital"),
        ('[[cases]]\nid = "a"\nturns = []\n', "turns"),
        ('[[cases]]\nid = "a/b"\nturns = [{ text = "x" }]\n', "a/b"),
        ('[[cases]]\nid = "a"\nturns = [{ text = "x", role = "user" }]\n', "unknown key.*role"),
        ('[[cases]]\nid = "a"\n', "missing key.*turns"),
        ('[[cases]]\nid = "a"\nturns = [{ text = 3 }]\n', "text"),
    ],
)
def test_bad_cases_are_rejected(load: Any, cases: str, message: str) -> None:
    # A bare key must precede the first table header, so prepend rather than append.
    with pytest.raises(ConfigError, match=message):
        if cases.startswith("cases ="):
            load(text=cases + toml_text(TABLES, ""))
        else:
            load(cases=cases)


def argv_for(experiment: Experiment, port: int = 41873, slots: str = "runs/x/slots") -> list[str]:
    return server_argv(
        experiment.configs[0].server,
        binary=Path("bin/llama-server"),
        model=Path("models/tiny.gguf"),
        port=port,
        slot_dir=Path(slots),
    )


@pytest.mark.parametrize(
    "flags",
    [
        ["--model", "models/tiny.gguf"],
        ["--host", "127.0.0.1"],
        ["--port", "41873"],
        ["--slot-save-path", "runs/x/slots"],
        ["--log-verbosity", "4"],
        ["--flash-attn", "off"],
        ["--parallel", "1"],
        ["--fit", "off"],
        ["--no-kv-unified"],
        ["--cache-ram", "0"],
        ["--no-cache-prompt"],
        ["--no-cache-idle-slots"],
        ["--no-context-shift"],
        ["--cache-reuse", "0"],
        ["--checkpoint-min-step", "8192"],
        ["--ctx-checkpoints", "0"],
        ["--ctx-size", "2048"],
        ["--gpu-layers", "0"],
        ["--device", "none"],
        ["--threads", "8"],
        ["--batch-size", "2048"],
        ["--ubatch-size", "512"],
        ["--cache-type-k", "f16"],
        ["--cache-type-v", "f16"],
    ],
    ids=lambda flags: flags[0],
)
def test_argv_contains_every_required_flag(load: Any, flags: list[str]) -> None:
    argv = argv_for(load())
    start = argv.index(flags[0])
    assert argv[start : start + len(flags)] == flags


@pytest.mark.parametrize(
    "flag", ["--kv-unified", "--cache-prompt", "--context-shift", "--swa-full"]
)
def test_true_boolean_uses_the_positive_flag(load: Any, flag: str) -> None:
    key = flag.removeprefix("--").replace("-", "_")
    assert flag in argv_for(load(changed("server", **{key: True})))


def test_swa_full_false_omits_the_flag(load: Any) -> None:
    assert not any("swa" in arg for arg in argv_for(load()))


def test_log_verbosity_is_not_a_toml_key(load: Any) -> None:
    with pytest.raises(ConfigError, match=r"unknown key.*server\.log_verbosity"):
        load(changed("server", log_verbosity=3))


def test_id_covers_exactly_the_identifying_values(load: Any) -> None:
    # Fixed arguments such as --log-verbosity are not part of a configuration's identity.
    identity = {
        "engine": ENGINE,
        "model": {"name": "tiny", "sha256": "b" * 64},
        "server": SERVER,
        **{
            key: RUN[key]
            for key in ["n_predict", "n_probs", "seed", "add_special", "parse_special"]
        },
    }
    assert load().configs[0].id == canonical_digest(identity)[:16]


def test_run_local_values_do_not_affect_the_id(load: Any) -> None:
    first, second = load(), load()
    assert argv_for(first, 1111, "runs/a/slots") != argv_for(second, 2222, "runs/b/slots")
    assert first.configs[0].id == second.configs[0].id
