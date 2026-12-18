"""llama-server process lifecycle, against the fake server."""

import os
import re
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Mapping
from pathlib import Path

import pytest

from sbv.server import EngineExited, Server, StartupTimeout

FAKE = Path(__file__).resolve().parents[1] / "fake_llama_server.py"
ServerFactory = Callable[..., Server]


def argv_for_port(port: int) -> list[str]:
    return [sys.executable, str(FAKE), "--port", str(port)]


@pytest.fixture
def make(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ServerFactory:
    def _make(
        mode: str = "ok",
        startup_timeout_s: float = 10,
        stop_timeout_s: float = 5,
        extra_env: Mapping[str, str] | None = None,
    ) -> Server:
        monkeypatch.setenv("FAKE_MODE", mode)
        monkeypatch.setenv("FAKE_MARKER", str(tmp_path / "bind-marker"))
        return Server(
            argv_for_port,
            tmp_path / "server.log",
            startup_timeout_s,
            stop_timeout_s,
            extra_env=extra_env,
        )

    return _make


def logged_pids(tmp_path: Path) -> list[int]:
    return [int(pid) for pid in re.findall(r"pid=(\d+)", (tmp_path / "server.log").read_text())]


def is_running(pid: int) -> bool:
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except (FileNotFoundError, ProcessLookupError):
        return False
    return stat.rsplit(")", 1)[1].split()[0] != "Z"


def test_waits_through_a_health_delay(make: ServerFactory) -> None:
    started = time.monotonic()
    with make("health_delay") as server:
        assert time.monotonic() - started >= 0.6
        assert is_running(server.pid)


def test_log_offset_is_where_this_attempt_starts_in_the_log(
    make: ServerFactory, tmp_path: Path
) -> None:
    (tmp_path / "server.log").write_bytes(b"left by a killed attempt\n")
    with make() as server:
        assert server.log_offset == len(b"left by a killed attempt\n")
        assert "pid=" in server.log_tail(server.log_offset)
        assert "killed attempt" not in server.log_tail(server.log_offset)


def test_argv_carries_the_port_in_use(make: ServerFactory) -> None:
    with make() as server:
        assert server.argv == argv_for_port(server.port)


def test_never_ready_times_out_and_leaves_no_process(make: ServerFactory, tmp_path: Path) -> None:
    with pytest.raises(StartupTimeout, match=r"0\.8"), make("never_ready", startup_timeout_s=0.8):
        pass
    (pid,) = logged_pids(tmp_path)
    assert not is_running(pid)


def test_exit_on_start_reports_code_and_log_tail(make: ServerFactory) -> None:
    with pytest.raises(EngineExited) as info, make("exit_on_start"):
        pass
    assert info.value.exit_code == 3
    assert "failed to load model" in info.value.log_tail


def test_bind_failure_is_retried_on_a_new_port(make: ServerFactory, tmp_path: Path) -> None:
    with make("bind_fail_once") as server:
        assert is_running(server.pid)
    assert len(logged_pids(tmp_path)) == 2


def test_bind_retries_are_bounded(make: ServerFactory, tmp_path: Path) -> None:
    with pytest.raises(EngineExited, match="couldn't bind"), make("bind_fail_always"):
        pass
    assert len(logged_pids(tmp_path)) == 4


def test_an_earlier_bind_failure_in_the_log_does_not_cause_a_retry(
    make: ServerFactory, tmp_path: Path
) -> None:
    (tmp_path / "server.log").write_text("couldn't bind HTTP server socket\n")
    with pytest.raises(EngineExited), make("exit_on_start"):
        pass
    assert len(logged_pids(tmp_path)) == 1


def test_no_process_after_a_normal_exit(make: ServerFactory) -> None:
    with make() as server:
        pid = server.pid
    assert not is_running(pid)


@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt, SystemExit])
def test_no_process_after_an_exception(make: ServerFactory, error: type[BaseException]) -> None:
    pids = []
    with pytest.raises(error), make() as server:
        pids.append(server.pid)
        raise error
    assert not is_running(pids[0])


def test_interrupt_during_startup_leaves_no_process(
    make: ServerFactory, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def interrupt_once_spawned(_seconds: float) -> None:
        if (tmp_path / "server.log").stat().st_size:
            raise KeyboardInterrupt

    server = make("never_ready")
    with monkeypatch.context() as patch:
        patch.setattr("sbv.server._pause", interrupt_once_spawned)
        with pytest.raises(KeyboardInterrupt), server:
            pass
    (pid,) = logged_pids(tmp_path)
    assert not is_running(pid)


def test_a_server_that_ignores_sigterm_is_killed(make: ServerFactory) -> None:
    with make("ignore_sigterm", stop_timeout_s=0.5) as server:
        pid = server.pid
    assert not is_running(pid)


def test_engine_variables_are_stripped_and_named(
    make: ServerFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LLAMA_ARG_CTX_SIZE", "512")
    monkeypatch.setenv("GGML_CUDA_FORCE_MMQ", "1")
    with make() as server:
        environ = Path(f"/proc/{server.pid}/environ").read_bytes().split(b"\0")
        names = {entry.split(b"=", 1)[0].decode() for entry in environ if entry}
        assert "PATH" in names
        assert not names & {"LLAMA_ARG_CTX_SIZE", "GGML_CUDA_FORCE_MMQ"}
        assert {"GGML_CUDA_FORCE_MMQ", "LLAMA_ARG_CTX_SIZE"} <= set(server.stripped_env)


def test_stderr_goes_to_the_log(make: ServerFactory, tmp_path: Path) -> None:
    with pytest.raises(EngineExited), make("exit_on_start"):
        pass
    assert "error: failed to load model" in (tmp_path / "server.log").read_text()


def test_killing_the_parent_kills_the_server(tmp_path: Path) -> None:
    script = (
        "import sys, time\n"
        "from pathlib import Path\n"
        "from sbv.server import Server\n"
        f"argv = lambda port: [sys.executable, {str(FAKE)!r}, '--port', str(port)]\n"
        f"with Server(argv, Path({str(tmp_path / 'server.log')!r}), 10, 5) as server:\n"
        "    print(server.pid, flush=True)\n"
        "    time.sleep(60)\n"
    )
    env = {**os.environ, "FAKE_MODE": "ok"}
    command = [sys.executable, "-c", script]
    with subprocess.Popen(command, env=env, stdout=subprocess.PIPE, text=True) as parent:
        assert parent.stdout is not None
        pid = int(parent.stdout.readline())
        assert is_running(pid)
        parent.send_signal(signal.SIGKILL)
    deadline = time.monotonic() + 5
    while is_running(pid) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not is_running(pid)


def _child_env(pid: int) -> dict[str, str]:
    entries = Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
    return dict(entry.decode().split("=", 1) for entry in entries if entry and b"=" in entry)


def test_extra_env_reaches_subprocess_and_preserves_existing_env(
    make: ServerFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LLAMA_ARG_CTX_SIZE", "512")
    monkeypatch.setenv("SBV_EXISTING_VAR", "keep-me")
    with make(extra_env={"LLAMA_ATTN_ROT_DISABLE": "1", "SBV_EXTRA": "added"}) as server:
        env = _child_env(server.pid)
        assert env.get("PATH") == os.environ.get("PATH")
        assert env.get("SBV_EXISTING_VAR") == "keep-me"
        assert env.get("SBV_EXTRA") == "added"
        assert env.get("LLAMA_ATTN_ROT_DISABLE") == "1"
        assert "LLAMA_ARG_CTX_SIZE" not in env
        assert "LLAMA_ARG_CTX_SIZE" in server.stripped_env
