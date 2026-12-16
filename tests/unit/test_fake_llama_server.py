"""The fake must behave like llama-server where the lifecycle tests rely on it."""

import subprocess
import sys
from pathlib import Path

FAKE = Path(__file__).resolve().parents[1] / "fake_llama_server.py"


def test_list_devices_matches_a_cpu_build() -> None:
    command = [sys.executable, str(FAKE), "--list-devices"]
    result = subprocess.run(command, capture_output=True, text=True, timeout=10, check=True)
    assert result.stdout == "Available devices:\n  (none)\n"


def test_exit_on_start_fails_with_a_message_on_stderr() -> None:
    command = [sys.executable, str(FAKE), "--port", "1"]
    env = {"FAKE_MODE": "exit_on_start"}
    result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=10)
    assert result.returncode == 3
    assert "failed to load model" in result.stderr
