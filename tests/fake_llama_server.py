"""Stand-in for llama-server in unit tests. Behaviour is selected by FAKE_MODE."""

import http.server
import os
import signal
import sys
import time
from pathlib import Path

MODE = os.environ.get("FAKE_MODE", "ok")
STARTED = time.monotonic()
HEALTH_DELAY_S = 0.6


def ready() -> bool:
    if MODE == "never_ready":
        return False
    return MODE != "health_delay" or time.monotonic() - STARTED >= HEALTH_DELAY_S


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args: object) -> None:
        pass

    def reply(self, status: int, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path != "/health":
            self.reply(404, b"{}")
        elif ready():
            self.reply(200, b'{"status":"ok"}')
        else:
            self.reply(503, b'{"error":{"message":"Loading model","code":503}}')


def bind_fails() -> bool:
    if MODE == "bind_fail_always":
        return True
    if MODE != "bind_fail_once":
        return False
    marker = Path(os.environ["FAKE_MARKER"])
    if marker.exists():
        return False
    marker.touch()
    return True


def main(argv: list[str]) -> int:
    if "--list-devices" in argv:
        print("Available devices:\n  (none)")
        return 0
    port = int(argv[argv.index("--port") + 1])
    print(f"fake llama-server pid={os.getpid()} port={port}", flush=True)
    if MODE == "exit_on_start":
        print("error: failed to load model", file=sys.stderr, flush=True)
        return 3
    if bind_fails():
        print(f"couldn't bind HTTP server socket, hostname: 127.0.0.1, port: {port}", flush=True)
        return 1
    if MODE == "ignore_sigterm":
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
