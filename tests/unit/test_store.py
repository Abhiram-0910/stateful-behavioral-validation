"""Append-only run store: manifest, resume, torn tails, duplicates and gaps."""

import copy
import json
import signal
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

from sbv import __version__
from sbv.config import Experiment, load_experiment
from sbv.hashing import canonical_digest
from sbv.provenance import Engine, source_digest
from sbv.store import RunLocked, RunStore, StoreError, build_manifest, run_lock, work_plan

PLAN = ["c1:capital:0", "c1:capital:1", "c1:list:0", "c1:list:1"]
MANIFEST: dict[str, Any] = {
    "schema": 1,
    "sbv_git_commit": "1" * 40,
    "sbv_git_dirty": False,
    "sbv_source_sha256": "e" * 64,
    "config_digest": "a" * 64,
    "plan": PLAN,
    "machine_fingerprint": "f" * 16,
    "build": {"build_info": {"binary_sha256": "b" * 64}},
    "model": {"sha256": "c" * 64},
}


@pytest.fixture
def run_dir(tmp_path: Path) -> Path:
    return tmp_path / "runs" / "x"


def fill(run_dir: Path, count: int) -> Path:
    store = RunStore.open(run_dir, MANIFEST)
    for key in PLAN[:count]:
        store.append({"key": key, "status": "ok"})
    return run_dir / "records.jsonl"


def records(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_new_run_writes_the_manifest_and_has_the_whole_plan_left(run_dir: Path) -> None:
    store = RunStore.open(run_dir, MANIFEST)
    assert json.loads((run_dir / "manifest.json").read_text()) == MANIFEST
    assert store.remaining == tuple(PLAN)


def test_append_adds_sequence_number_and_digest(run_dir: Path) -> None:
    first, second = records(fill(run_dir, 2))
    assert [first["seq"], second["seq"]] == [0, 1]
    for record in (first, second):
        digest = record.pop("digest")
        assert digest == canonical_digest(record)


def test_reopening_continues_after_the_last_record(run_dir: Path) -> None:
    fill(run_dir, 2)
    store = RunStore.open(run_dir, MANIFEST)
    assert store.remaining == tuple(PLAN[2:])
    assert store.quarantined is None
    store.append({"key": PLAN[2], "status": "ok"})
    assert [r["seq"] for r in records(run_dir / "records.jsonl")] == [0, 1, 2]


def test_error_records_count_as_done(run_dir: Path) -> None:
    RunStore.open(run_dir, MANIFEST).append({"key": PLAN[0], "status": "error"})
    assert RunStore.open(run_dir, MANIFEST).remaining == tuple(PLAN[1:])


def test_non_ascii_text_and_tuples_round_trip(run_dir: Path) -> None:
    # U+2028 ends a line for str.splitlines but not for JSONL.
    turn = {"generated_text": "日本の首都は" + chr(0x2028), "logprobs": (-0.5, None)}
    RunStore.open(run_dir, MANIFEST).append({"key": PLAN[0], "turns": (turn,)})
    assert RunStore.open(run_dir, MANIFEST).remaining == tuple(PLAN[1:])


def test_append_out_of_plan_order_is_refused(run_dir: Path) -> None:
    path = fill(run_dir, 1)
    before = path.read_bytes()
    with pytest.raises(StoreError, match=rf"expected {PLAN[1]}.*got {PLAN[2]}"):
        RunStore.open(run_dir, MANIFEST).append({"key": PLAN[2]})
    assert path.read_bytes() == before


def test_append_to_a_finished_run_is_refused(run_dir: Path) -> None:
    fill(run_dir, len(PLAN))
    with pytest.raises(StoreError, match="complete"):
        RunStore.open(run_dir, MANIFEST).append({"key": PLAN[0]})


def test_non_finite_number_is_refused_before_anything_is_written(run_dir: Path) -> None:
    path = fill(run_dir, 1)
    before = path.read_bytes()
    with pytest.raises(ValueError, match="JSON compliant"):
        RunStore.open(run_dir, MANIFEST).append({"key": PLAN[1], "logprob": float("nan")})
    assert path.read_bytes() == before


def test_each_append_is_fsynced(run_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = RunStore.open(run_dir, MANIFEST)
    synced: list[int] = []
    monkeypatch.setattr("os.fsync", synced.append)
    store.append({"key": PLAN[0]})
    assert synced


TAILS = {
    "cut mid-record": b'{"key": "c1:list:0", "status": "o',
    "cut mid-character": '{"text": "日'.encode()[:-1],
    "valid JSON without newline": b'{"key": "c1:list:0"}',
    "complete line, bad digest": b'{"key": "c1:list:0", "seq": 2, "digest": "00"}\n',
    "complete line, no digest": b'{"key": "c1:list:0", "seq": 2}\n',
    "not an object": b"[1, 2]\n",
}


@pytest.mark.parametrize("tail", TAILS.values(), ids=TAILS)
def test_torn_last_line_is_quarantined_and_truncated(run_dir: Path, tail: bytes) -> None:
    path = fill(run_dir, 2)
    good = path.read_bytes()
    path.write_bytes(good + tail)
    store = RunStore.open(run_dir, MANIFEST)
    assert store.quarantined == run_dir / "records.jsonl.torn-0"
    assert store.quarantined.read_bytes() == tail
    assert path.read_bytes() == good
    assert store.remaining == tuple(PLAN[2:])


def test_the_only_record_can_be_torn(run_dir: Path) -> None:
    path = fill(run_dir, 0)
    path.write_bytes(b'{"ke')
    assert RunStore.open(run_dir, MANIFEST).remaining == tuple(PLAN)


def test_a_second_torn_line_does_not_overwrite_the_first(run_dir: Path) -> None:
    path = fill(run_dir, 1)
    good = path.read_bytes()
    path.write_bytes(good + b"first")
    RunStore.open(run_dir, MANIFEST)
    path.write_bytes(good + b"second")
    RunStore.open(run_dir, MANIFEST)
    assert (run_dir / "records.jsonl.torn-0").read_bytes() == b"first"
    assert (run_dir / "records.jsonl.torn-1").read_bytes() == b"second"


def assert_refused_untouched(run_dir: Path, message: str) -> None:
    before = {p.name: p.read_bytes() for p in run_dir.iterdir()}
    with pytest.raises(StoreError, match=message):
        RunStore.open(run_dir, MANIFEST)
    assert {p.name: p.read_bytes() for p in run_dir.iterdir()} == before


def test_tampered_record_fails_its_digest(run_dir: Path) -> None:
    path = fill(run_dir, 3)
    path.write_text(path.read_text().replace('"status":"ok"', '"status":"no"', 1))
    assert_refused_untouched(run_dir, r"line 1.*digest")


def test_bad_line_in_the_middle_is_refused_even_with_a_torn_tail(run_dir: Path) -> None:
    path = fill(run_dir, 3)
    lines = path.read_bytes().splitlines(keepends=True)
    path.write_bytes(lines[0] + b"garbage\n" + lines[2] + b'{"torn')
    assert_refused_untouched(run_dir, "line 2")


def test_duplicate_key_is_refused(run_dir: Path) -> None:
    path = fill(run_dir, 2)
    record = {"key": PLAN[0], "status": "ok", "seq": 2}
    line = json.dumps({**record, "digest": canonical_digest(record)}) + "\n"
    path.write_text(path.read_text() + line)
    assert_refused_untouched(run_dir, rf"duplicate.*{PLAN[0]}")


def test_missing_record_is_refused(run_dir: Path) -> None:
    path = fill(run_dir, 3)
    lines = path.read_bytes().splitlines(keepends=True)
    path.write_bytes(lines[0] + lines[2])
    assert_refused_untouched(run_dir, rf"line 2.*expected.*{PLAN[1]}")


def test_wrong_sequence_number_is_refused(run_dir: Path) -> None:
    path = fill(run_dir, 1)
    record = {"key": PLAN[1], "status": "ok", "seq": 7}
    line = json.dumps({**record, "digest": canonical_digest(record)}) + "\n"
    path.write_text(path.read_text() + line)
    assert_refused_untouched(run_dir, r"line 2.*seq 7")


def test_more_records_than_the_plan_is_refused(run_dir: Path) -> None:
    path = fill(run_dir, len(PLAN))
    record = {"key": "c1:extra:0", "seq": len(PLAN)}
    line = json.dumps({**record, "digest": canonical_digest(record)}) + "\n"
    path.write_text(path.read_text() + line)
    assert_refused_untouched(run_dir, r"line 5.*beyond")


@pytest.mark.parametrize(
    ("field", "change"),
    [
        ("config_digest", lambda m: m.update(config_digest="d" * 64)),
        ("plan", lambda m: m.update(plan=PLAN[:2])),
        ("binary_sha256", lambda m: m["build"]["build_info"].update(binary_sha256="d" * 64)),
        ("model.sha256", lambda m: m["model"].update(sha256="d" * 64)),
        ("machine_fingerprint", lambda m: m.update(machine_fingerprint="d" * 16)),
        ("sbv_git_commit", lambda m: m.update(sbv_git_commit="2" * 40)),
        ("sbv_git_dirty", lambda m: m.update(sbv_git_dirty=True)),
        ("sbv_source_sha256", lambda m: m.update(sbv_source_sha256="d" * 64)),
    ],
)
def test_resume_under_different_conditions_is_refused(
    run_dir: Path, field: str, change: Any
) -> None:
    path = fill(run_dir, 2)
    path.write_bytes(path.read_bytes() + b'{"torn')
    before = {p.name: p.read_bytes() for p in run_dir.iterdir()}
    current = copy.deepcopy(MANIFEST)
    change(current)
    with pytest.raises(StoreError, match=rf"refusing to resume.*{field}"):
        RunStore.open(run_dir, current)
    assert {p.name: p.read_bytes() for p in run_dir.iterdir()} == before


def test_resume_keeps_the_original_manifest(run_dir: Path) -> None:
    fill(run_dir, 1)
    RunStore.open(run_dir, {**MANIFEST, "stripped_env": ["GGML_X"]})
    assert json.loads((run_dir / "manifest.json").read_text()) == MANIFEST


def test_records_without_a_manifest_are_refused(run_dir: Path) -> None:
    run_dir.mkdir(parents=True)
    (run_dir / "records.jsonl").write_text("{}\n")
    assert_refused_untouched(run_dir, "no manifest")


@pytest.mark.parametrize("content", ["{", "[]", "{}"], ids=["truncated", "array", "empty"])
def test_unusable_manifest_is_refused(run_dir: Path, content: str) -> None:
    run_dir.mkdir(parents=True)
    (run_dir / "manifest.json").write_text(content)
    assert_refused_untouched(run_dir, "manifest")


CONFIG = """
[run]
seed = 42
n_predict = 4
n_probs = 2
repeats = 2
add_special = true
parse_special = false
startup_timeout_s = 10
request_timeout_s = 10
stop_timeout_s = 1
[engine]
commit = "1579b02545274244eb159d204218d8dfab37baf0"
backend = "cpu"
[model]
name = "tiny"
quant = "Q4_K_M"
[server]
flash_attn = ["off", "on"]
parallel = 1
fit = "off"
kv_unified = false
cache_ram = 0
cache_prompt = false
cache_idle_slots = false
context_shift = false
cache_reuse = 0
checkpoint_min_step = 8192
swa_full = false
ctx_checkpoints = 0
ctx_size = 512
gpu_layers = 0
device = "none"
threads = 1
batch_size = 512
ubatch_size = 512
cache_type_k = "f16"
cache_type_v = "f16"
[[cases]]
id = "capital"
turns = [{ text = "The capital of France is" }]
[[cases]]
id = "list"
turns = [{ text = "1. apple" }]
"""


@pytest.fixture
def experiment(tmp_path: Path) -> Experiment:
    (tmp_path / "models.tsv").write_text(
        f"tiny\tQ4_K_M\torg/tiny\t{'a' * 40}\ttiny.gguf\t{'c' * 64}\n"
    )
    (tmp_path / "config.toml").write_text(CONFIG)
    return load_experiment(tmp_path / "config.toml", tmp_path / "models.tsv")


def test_work_plan_orders_by_config_then_case_then_repeat(experiment: Experiment) -> None:
    off, on = (config.id for config in experiment.configs)
    assert work_plan(experiment) == tuple(
        f"{config}:{case}:{repeat}"
        for config in (off, on)
        for case in ("capital", "list")
        for repeat in (0, 1)
    )


def test_each_replayed_turn_follows_its_stateful_key(tmp_path: Path) -> None:
    steps = (
        '[[cases]]\nid = "p5"\nsteps = [{ do = "complete", text = "a" }, { do = "save" }, '
        '{ do = "restart" }, { do = "restore" }, { do = "complete", text = "b" }, '
        '{ do = "complete", text = "c" }]\n'
    )
    (tmp_path / "models.tsv").write_text(
        f"tiny\tQ4_K_M\torg/tiny\t{'a' * 40}\ttiny.gguf\t{'c' * 64}\n"
    )
    single = CONFIG.replace('flash_attn = ["off", "on"]', 'flash_attn = "off"')
    (tmp_path / "config.toml").write_text(single + steps)
    experiment = load_experiment(tmp_path / "config.toml", tmp_path / "models.tsv")
    (config,) = experiment.configs
    assert work_plan(experiment)[-7:] == tuple(
        f"{config.id}:{key}"
        for key in (
            "list:1",
            "p5:0",
            "p5:0:replay-1",
            "p5:0:replay-2",
            "p5:1",
            "p5:1:replay-1",
            "p5:1:replay-2",
        )
    )


@pytest.fixture
def engine(tmp_path: Path, experiment: Experiment) -> Engine:
    fake = Path(__file__).resolve().parents[1] / "fake_llama_server.py"
    binary = tmp_path / "llama-server"
    binary.write_text(f"#!{sys.executable}\n{fake.read_text()}")
    binary.chmod(0o755)
    info = {"commit": experiment.engine.commit, "binary_sha256": "b" * 64}
    return Engine(experiment.engine, tmp_path, binary, "b" * 64, info)


@pytest.fixture
def checkout(tmp_path: Path) -> Path:
    path = tmp_path / "checkout"
    path.mkdir()
    identity = ["-c", "user.name=test", "-c", "user.email=test@invalid"]
    git = ["git", "-C", str(path), *identity, "-c", "commit.gpgsign=false"]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "commit", "-q", "--allow-empty", "-m", "initial"], check=True)
    return path


@pytest.fixture
def machine(monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    facts = {"cpu_model": "cpu", "gpu_name": "none", "nvidia_driver_version": "none"}
    monkeypatch.setattr("sbv.store.machine_facts", lambda: facts)
    return facts


def test_manifest_contents(
    experiment: Experiment,
    engine: Engine,
    checkout: Path,
    machine: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GGML_CUDA_FORCE_MMQ", "1")
    manifest = build_manifest(experiment, engine, checkout)
    assert manifest["schema"] == 2
    assert manifest["sbv_version"] == __version__
    assert len(manifest["sbv_git_commit"]) == 40
    assert manifest["sbv_source_sha256"] == source_digest()
    assert manifest["config_toml"] == CONFIG
    assert manifest["config_digest"] == experiment.digest
    assert manifest["plan"] == list(work_plan(experiment))
    assert manifest["machine"] == machine
    assert len(manifest["machine_fingerprint"]) == 16
    assert manifest["build"]["build_info"] == engine.build_info
    assert manifest["build"]["devices"] == ["(none)"]
    assert manifest["model"] == {"name": "tiny", "quant": "Q4_K_M", "sha256": "c" * 64}
    assert "GGML_CUDA_FORCE_MMQ" in manifest["stripped_env"]


@pytest.mark.usefixtures("machine")
def test_manifest_records_a_clean_checkout(
    experiment: Experiment, engine: Engine, checkout: Path
) -> None:
    assert build_manifest(experiment, engine, checkout)["sbv_git_dirty"] is False


@pytest.mark.usefixtures("machine")
def test_manifest_records_a_dirty_checkout(
    experiment: Experiment, engine: Engine, checkout: Path
) -> None:
    (checkout / "uncommitted.py").write_text("")
    assert build_manifest(experiment, engine, checkout)["sbv_git_dirty"] is True


@contextmanager
def lock_held_by_another_process(directory: Path) -> Iterator["subprocess.Popen[str]"]:
    script = (
        "import sys, time\n"
        "from pathlib import Path\n"
        "from sbv.store import run_lock\n"
        "with run_lock(Path(sys.argv[1])):\n"
        "    print('locked', flush=True)\n"
        "    time.sleep(60)\n"
    )
    command = [sys.executable, "-c", script, str(directory)]
    with subprocess.Popen(command, stdout=subprocess.PIPE, text=True) as holder:
        try:
            assert holder.stdout is not None
            assert holder.stdout.readline() == "locked\n"
            yield holder
        finally:
            holder.kill()


def test_a_run_directory_held_by_another_process_is_refused(run_dir: Path) -> None:
    with (
        lock_held_by_another_process(run_dir),
        pytest.raises(RunLocked, match="in use by another sbv"),
        run_lock(run_dir),
    ):
        pass


def test_the_lock_is_free_again_after_its_holder_is_killed(run_dir: Path) -> None:
    with lock_held_by_another_process(run_dir) as holder:
        holder.send_signal(signal.SIGKILL)
        holder.wait()
        with run_lock(run_dir):
            pass


def test_the_lock_is_released_at_the_end_of_the_block(run_dir: Path) -> None:
    with run_lock(run_dir):
        pass
    with run_lock(run_dir):
        pass


def test_the_lock_is_released_when_the_block_raises(run_dir: Path) -> None:
    with pytest.raises(KeyboardInterrupt), run_lock(run_dir):
        raise KeyboardInterrupt
    with run_lock(run_dir):
        pass


def test_different_run_directories_do_not_block_each_other(run_dir: Path) -> None:
    with lock_held_by_another_process(run_dir), run_lock(run_dir.with_name("other")):
        pass
