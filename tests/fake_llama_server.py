"""Stand-in for llama-server in unit tests. Behaviour is selected by FAKE_MODE."""

import http.server
import json
import os
import re
import signal
import struct
import sys
import time
from pathlib import Path
from typing import Any

MODE = os.environ.get("FAKE_MODE", "ok")
STARTED = time.monotonic()
HEALTH_DELAY_S = 0.6
GENERATED = [100, 101]
MAGIC = b"ggsq"
RESTORE_REFUSED = "Unable to restore slot: No available space in KV cache or invalid slot save file"
# A prompt with this token generates past the context and shifts, as with "__shift__".
SHIFT_TOKEN = 999
# The tokens held in slot 0, where --slot-save-path points, whether --context-shift was given,
# and the last task id.
slot: list[int] = []
slot_dir = Path()
context_shift = False
task = -1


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


def error(message: str) -> tuple[int, dict[str, object]]:
    return 400, {"error": {"code": 400, "message": message, "type": "invalid_request_error"}}


def tokenize(request: dict[str, Any]) -> tuple[int, dict[str, object]]:
    # "__ids:7,8__" tokenizes to exactly those ids, for tests that choose them.
    chosen = re.fullmatch(r"__ids:([\d,]*)__", request["content"])
    if chosen:
        return 200, {"tokens": [int(i) for i in chosen[1].split(",") if i]}
    # A stand-in for BOS: present only with add_special.
    tokens = [1, 2, 3] if request["add_special"] else [2, 3]
    marker = [SHIFT_TOKEN] if request["content"] == "__shift__" else []
    return 200, {"tokens": tokens + marker}


def complete(request: dict[str, Any]) -> tuple[int, dict[str, object]]:
    """Like the engine: the cached prefix is reused, but at least one prompt token is
    decoded, and the last generated token is never decoded into the slot."""
    global slot, task
    prompt = list(request["prompt"])
    task += 10
    # The real lines, with a fixed time stamp (tests/fixtures/shift.log).
    line = f"0.00.000.000 I slot   operator(): id  0 | task {task} | new prompt, n_ctx_slot = 512"
    print(f"{line}, n_keep = 0, task.n_tokens = {len(prompt)}", flush=True)
    shifted = context_shift and SHIFT_TOKEN in prompt
    if shifted:
        line = f"0.00.000.000 W slot   operator(): id  0 | task {task} | slot context shift"
        print(f"{line}, n_keep = 1, n_left = 254, n_discard = 127", flush=True)
    cached = 0
    if request.get("cache_prompt"):
        while cached < min(len(slot), len(prompt)) and slot[cached] == prompt[cached]:
            cached += 1
        cached = min(cached, len(prompt) - 1)
    slot = prompt + GENERATED[:-1]
    probabilities = [token_entry(100, "a"), token_entry(101, "b")]
    timings = {"cache_n": cached, "prompt_n": len(prompt) - cached}
    reply = {**COMPLETION, "truncated": shifted, "timings": timings}
    return 200, {**reply, "completion_probabilities": probabilities}


def save(request: dict[str, Any]) -> tuple[int, dict[str, object]]:
    filename = str(request["filename"])
    magic = b"bad!" if "__bad_magic__" in filename else MAGIC
    data = magic + struct.pack(f"<{len(slot)}i", *slot)
    (slot_dir / filename).write_bytes(data)
    return 200, {"id_slot": 0, "filename": filename, "n_saved": len(slot), "n_written": len(data)}


def restore(request: dict[str, Any]) -> tuple[int, dict[str, object]]:
    global slot
    filename = str(request["filename"])
    if "__crash_restore__" in filename:
        os._exit(134)
    if "__invalid_filename__" in filename:
        return error("Invalid filename")
    path = slot_dir / filename
    data = path.read_bytes() if path.is_file() else b""
    if not data.startswith(MAGIC):
        slot = []
        return error(RESTORE_REFUSED)
    slot = list(struct.unpack(f"<{(len(data) - 4) // 4}i", data[4:]))
    return 200, {"id_slot": 0, "filename": filename, "n_restored": len(slot), "n_read": len(data)}


def erase(_request: dict[str, Any]) -> tuple[int, dict[str, object]]:
    global slot
    erased, slot = len(slot), []
    return 200, {"id_slot": 0, "n_erased": erased}


HANDLERS = {
    "/tokenize": tokenize,
    "/completion": complete,
    "/slots/0?action=save": save,
    "/slots/0?action=restore": restore,
    "/slots/0?action=erase": erase,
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
            status, reply = HANDLERS[self.path](json.loads(body))
            self.reply(status, json.dumps(reply).encode())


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
    global slot_dir, context_shift
    port = int(argv[argv.index("--port") + 1])
    context_shift = "--context-shift" in argv
    if "--slot-save-path" in argv:
        slot_dir = Path(argv[argv.index("--slot-save-path") + 1])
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
