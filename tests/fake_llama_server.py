"""Stand-in for llama-server in unit tests. Behaviour is selected by FAKE_MODE."""

import http.server
import json
import os
import signal
import sys
import time
from pathlib import Path

MODE = os.environ.get("FAKE_MODE", "ok")
STARTED = time.monotonic()
HEALTH_DELAY_S = 0.6


def token_entry(token: int, text: str) -> dict[str, object]:
    top = [{"id": token, "token": text, "bytes": list(text.encode()), "logprob": -0.5}]
    return {**top[0], "top_logprobs": top}


COMPLETION = {
    "content": "ab",
    "tokens": [100, 101],
    "stop_type": "limit",
    "truncated": False,
    "tokens_evaluated": 3,
    "tokens_cached": 0,
    "timings": {"cache_n": 0, "prompt_n": 3},
}
REPLIES: dict[str, object] = {
    "/tokenize": {"tokens": [1, 2, 3]},
    "/completion": {
        **COMPLETION,
        "completion_probabilities": [token_entry(100, "a"), token_entry(101, "b")],
    },
    "/slots/0?action=save": {"n_saved": 7},
    "/slots/0?action=restore": {"n_restored": 8},
    "/slots/0?action=erase": {"n_erased": 9},
}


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

    def do_POST(self) -> None:
        body = self.rfile.read(int(self.headers["Content-Length"])).decode()
        print(f"request {self.path} {body}", flush=True)
        # The markers let one case fail while the other cases of the same run succeed.
        if MODE == "hang":
            time.sleep(3600)
        elif MODE == "crash_mid_request" or "__crash__" in body:
            os._exit(134)
        elif "__malformed__" in body:
            self.reply(200, b'{"tokens": [1,')
        elif MODE == "drop_connection":
            self.close_connection = True
        elif MODE == "http_error":
            self.reply(400, b'{"error":{"message":"prompt is too long"}}')
        elif MODE == "malformed_json":
            self.reply(200, b'{"content": "ab", "tokens": [100,')
        elif MODE == "missing_probs":
            self.reply(200, json.dumps(COMPLETION).encode())
        elif MODE == "bad_tokens":
            self.reply(200, b'{"tokens": ["one"]}')
        else:
            self.reply(200, json.dumps(REPLIES[self.path]).encode())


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
