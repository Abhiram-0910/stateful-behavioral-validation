"""T3 probes against the real CPU build and TinyLlama. Run with `uv run pytest -m engine`.

They assert that each probe exercised its state and that runs complete. Divergences between
a stateful turn and its replay, or between configurations, are findings: printed, never
asserted.
"""

import os
import signal
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from sbv.store import read_run

pytestmark = pytest.mark.engine
ROOT = Path(__file__).resolve().parents[2]
SBV = [sys.executable, "-c", "import sys; from sbv.cli import main; sys.exit(main(sys.argv[1:]))"]


def sbv(*args: object) -> "subprocess.CompletedProcess[str]":
    command = [*SBV, *map(str, args)]
    return subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=3600)


@pytest.fixture(scope="module", params=["p1", "p2", "p4"])
def run(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp(request.param) / "run"
    result = sbv("run", ROOT / f"configs/t3-{request.param}-cpu.toml", "--out", out)
    assert result.returncode == 0, result.stdout + result.stderr
    print(sbv("report", out).stdout)
    return out


def stateful(out: Path) -> Iterator[dict[str, Any]]:
    yield from (r for r in read_run(out)[1] if r["kind"] == "stateful")


def test_every_expected_mechanism_is_exercised(run: Path) -> None:
    for record in stateful(run):
        assert record["status"] == "ok", record["error"]
        for turn in record["turns"]:
            missing = set(turn["expected"]) - set(turn["exercised"])
            assert not missing, f"{record['key']} turn {turn['index']}: {missing}"


def test_the_p2_replay_shifts_like_its_stateful_turn(run: Path) -> None:
    records = {r["key"]: r for r in read_run(run)[1]}
    replays = [r for r in records.values() if r["kind"] == "replay" and r["case_id"] == "p2-growth"]
    if not replays:
        pytest.skip("not the P2 run")
    shifted = 0
    for replay in replays:
        (turn,) = replay["turns"]
        source = records[replay["replay_of"]["key"]]["turns"][turn["index"]]
        assert turn["context_shifts"] == source["context_shifts"], replay["key"]
        shifted += bool(source["context_shifts"])
    assert shifted == 2  # The last turn, in both K cache types.


def test_the_partial_fault_hits_the_last_v_type_and_is_refused(run: Path) -> None:
    records = [r for r in stateful(run) if r["case_id"] == "p5-fault-partial"]
    if not records:
        pytest.skip("not the P1 run")
    for record in records:
        events = [e for t in record["turns"] for e in t["state_events"]]
        (corrupt,) = [e for e in events if e["event"] == "corrupt"]
        (restore,) = [e for e in events if e["event"] == "restore"]
        assert corrupt["changes"][0]["old"] == 1  # GGML_TYPE_F16
        assert restore["accepted"] is False


def test_a_kill_mid_case_then_resume_gives_a_complete_run(tmp_path: Path) -> None:
    out = tmp_path / "killed"
    command = [*SBV, "run", str(ROOT / "configs/t3-p1-cpu.toml"), "--out", str(out)]
    with subprocess.Popen(command, cwd=ROOT, stdout=subprocess.DEVNULL) as process:
        deadline = time.monotonic() + 600
        while not any((out / "slots").glob("*.slot")):
            assert process.poll() is None and time.monotonic() < deadline
            time.sleep(0.1)
        os.kill(process.pid, signal.SIGKILL)
    time.sleep(1)
    survivors = subprocess.run(["pgrep", "-f", str(out)], capture_output=True, text=True)
    assert survivors.stdout == "", survivors.stdout
    result = sbv("run", ROOT / "configs/t3-p1-cpu.toml", "--out", out)
    assert result.returncode == 0, result.stdout + result.stderr
    _, records, torn = read_run(out)
    assert not torn
    keys = [r["key"] for r in records]
    assert len(keys) == len(set(keys))
    report = sbv("report", out).stdout
    assert f"records: {len(records)}/{len(records)}" in report, report
