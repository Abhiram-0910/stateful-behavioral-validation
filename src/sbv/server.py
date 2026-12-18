"""Lifecycle of one llama-server process: start, wait until healthy, stop."""

import contextlib
import ctypes
import logging
import os
import signal
import socket
import subprocess
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from pathlib import Path
from types import TracebackType
from typing import Self

from sbv.provenance import child_env

logger = logging.getLogger(__name__)

_BIND_ATTEMPTS = 4
_POLL_INTERVAL_S = 0.25
_LOG_TAIL_LINES = 40
_PR_SET_PDEATHSIG = 1
_libc = ctypes.CDLL(None, use_errno=True)
# Proxy variables must not route requests for the local server elsewhere.
_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
_pause = time.sleep


class ServerError(RuntimeError):
    """llama-server could not be brought to a usable state."""


class StartupTimeout(ServerError):
    """llama-server was still not healthy when the startup timeout passed."""


class EngineExited(ServerError):
    """llama-server exited before it became healthy."""

    def __init__(self, exit_code: int, log_tail: str) -> None:
        super().__init__(f"llama-server exited with code {exit_code} during startup:\n{log_tail}")
        self.exit_code = exit_code
        self.log_tail = log_tail


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port: int = sock.getsockname()[1]
    return port


def _die_with_parent(parent_pid: int) -> None:
    # Runs in the child before exec. Covers `kill -9` of sbv, where no cleanup code runs.
    if _libc.prctl(_PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "prctl(PR_SET_PDEATHSIG) failed")
    if os.getppid() != parent_pid:
        os._exit(1)


def _healthy(port: int) -> bool:
    try:
        with _opener.open(f"http://127.0.0.1:{port}/health", timeout=1) as response:
            return bool(response.status == 200)
    except (urllib.error.URLError, TimeoutError, ConnectionError):
        # Not listening yet, or answering 503 while the model loads.
        return False


class Server:
    """Context manager for one llama-server process. The process never outlives the block."""

    def __init__(
        self,
        argv_for_port: Callable[[int], list[str]],
        log_path: Path,
        startup_timeout_s: float,
        stop_timeout_s: float,
        extra_env: Mapping[str, str] | None = None,
    ) -> None:
        self._argv_for_port = argv_for_port
        self._log_path = log_path
        self._startup_timeout_s = startup_timeout_s
        self._stop_timeout_s = stop_timeout_s
        self._env, self.stripped_env = child_env(os.environ)
        if extra_env is not None:
            self._env = {**self._env, **extra_env}
        self._process: subprocess.Popen[bytes] | None = None
        self.port = 0
        self.argv: list[str] = []
        # Where this process's lines start in the log, which earlier attempts also wrote to.
        self.log_offset = 0

    @property
    def pid(self) -> int:
        if self._process is None:
            raise ServerError("llama-server has not been started")
        return self._process.pid

    def exit_code(self) -> int | None:
        """The exit code, or None while the process is running."""
        return None if self._process is None else self._process.poll()

    def log_text(self) -> str:
        """This process's part of the log. Read it after the process stopped, because the
        engine writes its log from another thread."""
        with self._log_path.open("rb") as log:
            log.seek(self.log_offset)
            return log.read().decode(errors="replace")

    def log_tail(self, offset: int = 0) -> str:
        with self._log_path.open("rb") as log:
            log.seek(offset)
            lines = log.read().decode(errors="replace").splitlines()
        return "\n".join(lines[-_LOG_TAIL_LINES:])

    def __enter__(self) -> Self:
        self._log_path.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(1, _BIND_ATTEMPTS + 1):
            try:
                self._start()
            except EngineExited as error:
                if "couldn't bind" not in error.log_tail or attempt == _BIND_ATTEMPTS:
                    raise
                logger.warning("port %d was taken before llama-server bound it", self.port)
            else:
                break
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.stop()

    def _start(self) -> None:
        self.port = _free_port()
        self.argv = self._argv_for_port(self.port)
        parent_pid = os.getpid()
        with self._log_path.open("ab") as log:
            self.log_offset = log.tell()
            self._process = subprocess.Popen(
                self.argv,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=self._env,
                start_new_session=True,
                preexec_fn=lambda: _die_with_parent(parent_pid),
            )
        # __exit__ does not run if __enter__ raises, so startup cleans up after itself.
        try:
            self._wait_until_healthy(self.log_offset)
        except BaseException:
            self.stop()
            raise

    def _wait_until_healthy(self, log_offset: int) -> None:
        deadline = time.monotonic() + self._startup_timeout_s
        while True:
            code = self.exit_code()
            if code is not None:
                raise EngineExited(code, self.log_tail(log_offset))
            if _healthy(self.port):
                return
            if time.monotonic() >= deadline:
                raise StartupTimeout(
                    f"llama-server was not healthy after {self._startup_timeout_s} s, "
                    f"see {self._log_path}"
                )
            _pause(_POLL_INTERVAL_S)

    def stop(self) -> None:
        process = self._process
        if process is None or process.poll() is not None:
            return
        try:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGTERM)
            with contextlib.suppress(subprocess.TimeoutExpired):
                process.wait(self._stop_timeout_s)
        finally:
            # Also reached by a second Ctrl+C during the wait above.
            if process.poll() is None:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait()
