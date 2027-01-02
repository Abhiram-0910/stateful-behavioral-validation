"""Reproduce Candidate #18 (PR #12161): `--cache-reuse` shifts more KV than the matched chunk.

At the bad commit the first reused chunk is moved with seq_add(head_c, -1, shift), which moves the
whole tail. The next chunk's seq_rm then works on positions that were already shifted. One moved
chunk is not affected; two are.

Each run, on fresh servers with one commit-compatible argv (TinyLlama, ctx 4096, one slot):
- stateful: A B C D E (n_predict 1), then A C E F with cache_prompt (two chunks moved);
- state-free: a fresh server given A C E F in one request, caching off (verdict side);
- healthy control: A B C (n_predict 1), then A C F with cache_prompt (one chunk moved), against
  its own state-free run of A C F.
"""

from __future__ import annotations

import argparse
import json
import re
import tempfile
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from regressions.common import (
    RunArtifacts,
    compare_runs,
    completion_to_dict,
    greedy_params,
    load_provenance,
    run_fresh_trials,
)
from sbv.client import Completion, parse_completion
from sbv.server import Server

SEGMENTS = {
    "A": (
        "The old observatory stood on a hill above the town, and every clear night the "
        "astronomer climbed its iron steps to open the dome. She kept careful notes of the "
        "planets, the comets and the faint smudges of distant galaxies, writing each entry by "
        "lamplight in a leather book that had belonged to her grandfather."
    ),
    "B": (
        "In the valley below, the miller's family rose before dawn to start the great wheel. "
        "Sacks of barley and rye arrived on carts from the farms, and the children counted "
        "them at the door while their father checked the stones. By noon the air inside was "
        "white with flour, and the river ran fast and cold under the floorboards."
    ),
    "C": (
        "A travelling clockmaker came to the town every spring with a wagon full of tools and "
        "tiny brass gears. People brought him watches that had stopped, kitchen clocks that "
        "ran slow, and once a music box that played only half of its tune. He repaired them "
        "all in the square, talking to each machine as if it could hear him."
    ),
    "D": (
        "The harbour master kept a chalkboard of tides outside his office, rewritten each "
        "morning in a careful hand. Fishing boats left on the ebb and returned on the flood, "
        "their holds full of herring and mackerel. Gulls followed them in, and the fishwives "
        "on the quay sold the catch before the nets had even dried."
    ),
    "E": (
        "Every winter the schoolteacher organised a play in the village hall. The children "
        "painted the scenery themselves, sewed costumes from old curtains, and practised "
        "their lines for weeks. On the night of the show the whole valley came, and the "
        "applause could be heard from the road outside."
    ),
}
SUFFIX = "\n\nQuestion: What did the clockmaker bring to the town every spring? Answer:"
N_PREDICT = 64
CACHE_REUSE = 32
N_CTX = 4096
CHUNK_RE = re.compile(
    r"reusing chunk with size (\d+), shifting KV cache \[(\d+), (\d+)\) -> \[(\d+), (\d+)\)"
)
# Flags the pinned engine needs but this 2025-03 build does not have (from help/18-*.txt).
DROPPED = {
    "--fit": "absent at this commit",
    "--kv-unified / --no-kv-unified": "absent at this commit",
    "--cache-ram": "absent; this build has no RAM prompt cache",
    "--cache-prompt / --no-cache-prompt": "absent; cache_prompt is set per request",
    "--ctx-checkpoints": "absent at this commit",
    "--checkpoint-min-step": "absent at this commit",
    "--cache-idle-slots / --no-cache-idle-slots": "absent at this commit",
    "--context-shift": "absent; --no-context-shift is passed instead",
    "--swa-full": "absent at this commit",
    "--flash-attn on|off": "takes no value here (-fa enables); omitted, so flash attention is off",
}
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


@dataclass(frozen=True)
class Spec:
    server_bin: Path
    model: Path
    ids: dict[str, tuple[int, ...]]

    def prompt(self, keys: str) -> list[int]:
        return [t for k in keys for t in self.ids[k]]


def argv_for(spec: Spec, slot_dir: Path) -> Callable[[int], list[str]]:
    def build(port: int) -> list[str]:
        return [
            str(spec.server_bin), "--model", str(spec.model),
            "--host", "127.0.0.1", "--port", str(port),
            "--parallel", "1", "--ctx-size", str(N_CTX),
            "--gpu-layers", "0", "--device", "none", "--threads", "8",
            "--batch-size", "512", "--ubatch-size", "512",
            "--cache-type-k", "f16", "--cache-type-v", "f16",
            "--cache-reuse", str(CACHE_REUSE), "--no-context-shift",
            "--slot-save-path", str(slot_dir), "--log-verbosity", "4",
        ]  # fmt: skip

    return build


def _post(url: str, payload: object) -> Any:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with _OPENER.open(req, timeout=600) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {url}: {body}") from exc


def _complete(url: str, ids: Sequence[int], n_predict: int, cache: bool) -> Completion:
    payload = greedy_params(cache_prompt=cache, n_predict=n_predict, id_slot=0)
    payload["prompt"] = list(ids)
    reply = _post(f"{url}/completion", payload)
    timings = reply.get("timings") if isinstance(reply, dict) else None
    if not isinstance(timings, dict) or not isinstance(timings.get("prompt_n"), int):
        raise RuntimeError(f"reply has no timings.prompt_n: {timings!r}")
    if "cache_n" not in timings:
        # This build does not report cache_n. Derive it from prompt_n so parse_completion
        # accepts the reply; the record names the value cache_n_derived_from_prompt_n.
        reply = {**reply, "timings": {**timings, "cache_n": len(ids) - timings["prompt_n"]}}
    return parse_completion(reply)


def _chunks(log: Path) -> list[list[int]]:
    text = log.read_text(encoding="utf-8", errors="replace")
    return [[int(x) for x in m] for m in CHUNK_RE.findall(text)]


def _serve(spec: Spec, log: Path, body: Callable[[str], Any]) -> tuple[Any, list[str]]:
    log.unlink(missing_ok=True)
    with (
        tempfile.TemporaryDirectory(prefix="sbv-repro18-") as tmp,
        Server(argv_for(spec, Path(tmp)), log, startup_timeout_s=180, stop_timeout_s=10) as srv,
    ):
        result = body(f"http://127.0.0.1:{srv.port}")
        argv = list(srv.argv)
        stripped = sorted(srv.stripped_env)
    return result, [*argv, "# stripped env: " + ",".join(stripped)]


def _two_turn(spec: Spec, log: Path, first: str, second: str) -> dict[str, Any]:
    def body(url: str) -> dict[str, Any]:
        t1 = _complete(url, spec.prompt(first), 1, True)
        t2 = _complete(url, spec.prompt(second), N_PREDICT, True)
        return {"turn1": t1, "turn2": t2}

    res: dict[str, Any]
    res, argv = _serve(spec, log, body)
    res["argv"] = argv
    res["chunks_reused"] = _chunks(log)
    return res


def _state_free(spec: Spec, log: Path, keys: str) -> Completion:
    comp: Completion
    comp, _ = _serve(spec, log, lambda url: _complete(url, spec.prompt(keys), N_PREDICT, False))
    return comp


def _cmp(base: Completion, state: Completion) -> dict[str, Any]:
    return compare_runs(
        base.generated_token_ids, (base.logprobs, base.top_logprobs),
        state.generated_token_ids, (state.logprobs, state.top_logprobs),
    )  # fmt: skip


def _side(res: dict[str, Any]) -> dict[str, Any]:
    t2: Completion = res["turn2"]
    return {
        "chunks_reused": res["chunks_reused"],
        "turn1": completion_to_dict(res["turn1"]),
        "turn2": {"cache_n_derived_from_prompt_n": t2.cache_n, "prompt_n": t2.prompt_n,
                  **completion_to_dict(t2)},
    }  # fmt: skip


def _execute(spec: Spec, art: RunArtifacts, prov: dict[str, str]) -> dict[str, Any]:
    stem = art.stateful_log.with_suffix("")
    st = _two_turn(spec, art.stateful_log, "ABCDE", "ACEF")
    base = _state_free(spec, art.baseline_log, "ACEF")
    ctrl = _two_turn(spec, Path(f"{stem}-control.log"), "ABC", "ACF")
    ctrl_base = _state_free(spec, Path(f"{stem}-control-baseline.log"), "ACF")
    return {
        "candidate": 18, "pr": 12161, **prov, "model": spec.model.name,
        "argv": st["argv"], "dropped_flags": DROPPED, "cache_reuse": CACHE_REUSE,
        "segment_token_counts": {k: len(v) for k, v in spec.ids.items()},
        "n_predict": N_PREDICT,
        "stateful": _side(st), "state_free": completion_to_dict(base),
        "control": _side(ctrl), "control_state_free": completion_to_dict(ctrl_base),
        "comparison": _cmp(base, st["turn2"]),
        "comparisons": {"control_vs_state_free": _cmp(ctrl_base, ctrl["turn2"])},
    }  # fmt: skip


def _tokenize(server_bin: Path, model: Path) -> dict[str, tuple[int, ...]]:
    probe = Spec(server_bin, model, {})
    texts = {**SEGMENTS, "F": SUFFIX}

    def body(url: str) -> dict[str, tuple[int, ...]]:
        return {
            k: tuple(_post(f"{url}/tokenize", {"content": v, "add_special": k == "A"})["tokens"])
            for k, v in texts.items()
        }

    with tempfile.TemporaryDirectory(prefix="sbv-repro18-tok-") as tmp:
        ids: dict[str, tuple[int, ...]]
        ids, _ = _serve(probe, Path(tmp) / "tok.log", body)
    short = {k: len(v) for k, v in ids.items() if k != "F" and len(v) < 2 * CACHE_REUSE}
    if short:
        raise RuntimeError(f"segments shorter than {2 * CACHE_REUSE} tokens: {short}")
    return ids


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server-bin", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args(argv)
    p = load_provenance(args.server_bin, args.model)
    prov = {"engine_commit": p.engine_commit, "binary_sha256": p.binary_sha256,
            "model_sha256": p.model_sha256}  # fmt: skip
    spec = Spec(args.server_bin, args.model, _tokenize(args.server_bin, args.model))
    run_fresh_trials(
        out_path=args.out, runs=args.runs, execute_one=lambda art: _execute(spec, art, prov)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
