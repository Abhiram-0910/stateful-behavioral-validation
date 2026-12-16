"""Against the real CPU build and TinyLlama. Run with `uv run pytest -m engine`.

These assert that runs complete and can be compared. Whether two runs come out identical is
a finding, so it is printed and never asserted.
"""

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from sbv.store import read_run

pytestmark = pytest.mark.engine
ROOT = Path(__file__).resolve().parents[2]
SBV = [sys.executable, "-c", "import sys; from sbv.cli import main; sys.exit(main(sys.argv[1:]))"]


@pytest.fixture
def config(tmp_path: Path) -> Path:
    text = (ROOT / "configs/t1-cpu.toml").read_text()
    path = tmp_path / "short.toml"
    path.write_text(
        text.replace("n_predict = 64", "n_predict = 8").replace('["off", "on"]', '"off"')
    )
    return path


def sbv(*args: object) -> "subprocess.CompletedProcess[str]":
    command = [*SBV, *map(str, args)]
    return subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=600)


def test_the_same_configuration_twice_is_compared(config: Path, tmp_path: Path) -> None:
    for name in ("a", "b"):
        result = sbv("run", config, "--out", tmp_path / name)
        assert result.returncode == 0, result.stderr
    result = sbv("report", tmp_path / "a", "--compare", tmp_path / "b")
    assert result.returncode == 0, result.stderr
    assert "in 16 pair(s)" in result.stdout, result.stdout
    print(result.stdout)


def test_kill_and_restart_gives_one_complete_record_set(config: Path, tmp_path: Path) -> None:
    out = tmp_path / "killed"
    records = out / "records.jsonl"
    command = [*SBV, "run", str(config), "--out", str(out)]
    with subprocess.Popen(command, cwd=ROOT) as process:
        deadline = time.monotonic() + 300
        while not (records.exists() and b"\n" in records.read_bytes()):
            assert process.poll() is None and time.monotonic() < deadline
            time.sleep(0.2)
        os.kill(process.pid, signal.SIGKILL)
    assert len(read_run(out)[1]) < 16
    result = sbv("run", config, "--out", out)
    assert result.returncode == 0, result.stderr
    manifest, complete, torn = read_run(out)
    assert [record["key"] for record in complete] == manifest["plan"]
    assert len(complete) == 16
    assert not torn
