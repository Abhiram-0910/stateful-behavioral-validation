# T1 core harness: implementation plan

Specification: `docs/tasks/T1-core-harness.md`. Owner: Abhiram. Branch: `feat/core-harness`.
Plan author: Claude Code (Opus 5.5). Amended once after review by Abhiram, and again at
approval with three additions (SIGINT handler, `sbv_git_dirty`, `generated_text`).

## Context

Today the repo has only a CLI skeleton (`src/sbv/cli.py`) and `scripts/build_at_commit.sh`.
T1 adds `sbv run`. It starts an unmodified llama.cpp `v1.1.1` server from a TOML config,
sends greedy requests and stores every token with its top-k logprobs in resumable JSONL.
Probes (T3) and statistics (T4) will read these records, and the paper will cite them, so
every record has to trace to the engine commit, the flags, the model hash and the seed. No
probes, statistics or verdicts.

Conventional commits with no AI-attribution trailer. Run the full AGENTS.md check before
every push. **No new Python dependencies**: everything uses the stdlib (`tomllib`, `urllib`,
`subprocess`, `ctypes`, `hashlib`, `json`, `socket`, `signal`).

## Facts verified (llama.cpp cloned at v1.1.1 = `1579b02545274244eb159d204218d8dfab37baf0`)

| Item | Source | Finding |
|---|---|---|
| All AGENTS.md flags | `common/arg.cpp` 1508–1760, 2433–2446, 2531, 2725, 2797, 2876, 3643 | Every one exists with that spelling. `--gpu-layers` accepts an int, `auto` or `all`. `--device none` means CPU. `--parallel` defaults to -1 (auto, l.1394) |
| `--cache-idle-slots/--no-cache-idle-slots` | arg.cpp:1724, common.h:661 | default **on**, needs cache-ram |
| `--context-shift/--no-context-shift` | arg.cpp:1732, common.h:600 | default off |
| `--cache-reuse N` | arg.cpp:3650, common.h:659 | default 0 |
| `--checkpoint-min-step N` | arg.cpp:1696, common.h:664 | default 8192, must be ≥0 |
| `--swa-full` | arg.cpp:1681 | **no negative form**; default false |
| `--cache-ram` | common.h:665 | default 8192 MiB |
| Env vars | README:317, arg.cpp:105–131 | `LLAMA_ARG_*` fills any flag not given on the command line |
| `--slot-save-path` | arg.cpp:3683, server-context.cpp:5858 | must be an existing directory; without it, every slot action returns an error |
| `--port 0` | server-http.cpp:641 | supported, but the chosen port is only visible in the log |
| `--list-devices` | arg.cpp:1175–1191 | prints `  <name>: <description> (N MiB, M MiB free)` and exits |
| `/health` | README:489 | 503 while loading, 200 `{"status":"ok"}` |
| `/completion` reply | server-task.cpp:327–353 | `tokens`, `tokens_evaluated`, `tokens_cached`, `stop_type`, and **`completion_probabilities`**: `[{id, token, bytes, logprob, top_logprobs:[{id, token, bytes, logprob}]}]`. The README example's `probs` key is wrong |
| Token/probability alignment | server-context.cpp:2137–2180, 606; server-common.cpp:1121; server-task.cpp:351 | With `return_tokens`, every token is pushed to `tokens`. `slot.add_token()` (which stores probabilities) is skipped while `validate_utf8` calls the generated text incomplete. `completion_probabilities` can therefore be shorter than `tokens`, and the key is absent when every token was skipped |
| `/tokenize` | README:696 | `{content, add_special, parse_special}` returns `{tokens:[int]}` |
| `/slots/{id}?action=save\|restore\|erase` | README:1272–1321 | body `{filename}`; replies `n_saved`/`n_restored`/`n_erased` |
| Device proof in the log | llama.cpp:306, llama-model.cpp:2127, common/log.cpp:551 | `using device CUDA0 (…)`, `offloaded N/M layers to GPU`. Both are `LLAMA_LOG_INFO`, which maps to level 4; the default verbosity is 3, so they need `--log-verbosity 4` |
| Greedy with n_probs | common/sampling.cpp:410–414, llama-sampler.cpp:271 | see problem 2 |
| CUDA defaults | ggml-cuda/CMakeLists.txt:41 | `GGML_NATIVE` means `native` arch unless `CMAKE_CUDA_ARCHITECTURES` is set |

**Laptop (2026-12-16):** RTX 4050 Laptop GPU with 6141 MiB, driver UMD for CUDA 13.4 ·
**nvcc missing** · gcc 15.2.0 (only version installed) · **cmake missing** · **vulkaninfo
missing** · **shellcheck missing** · 9.7 GiB RAM (5.9 GiB available), 4 GiB swap · 888 GB
free disk · 16 threads · uv 0.12.7.

**CUDA toolkit:** NVIDIA's `wsl-ubuntu` repo tops out at `cuda-toolkit-13-3` (13.3.1). Its
`crt/host_config.h` (extracted from `cuda-crt-13-3_13.3.73`) refuses only `__GNUC__ > 15`,
so **GCC 15 works and no host-compiler override is needed**. Fallback: if a toolkit older
than 13.x gets installed, use `apt install g++-14` and set
`SBV_CMAKE_ARGS="-DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-14"`. Do not use Ubuntu's
`nvidia-cuda-toolkit` (12.4). It does not come from the WSL repo and pulls in
`nvidia-cuda-dev`, which risks a Linux `libcuda` that shadows the one in `/usr/lib/wsl/lib`.

**Models (HF API, opened 2026-12-16):**
- TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF @ `52e7645b…`: Q4_K_M `9fecc3b3…` (668,788,096 B)
  and Q8_0. **No F16 file.**
- Qwen/Qwen2.5-1.5B-Instruct-GGUF @ `91cad511…`: fp16, q8_0, q4_k_m.
- bartowski/Llama-3.2-3B-Instruct-GGUF @ `5ab33fa9…`: f16 (6,433,687,840 B), Q8_0, Q4_K_M.

I copy the full 40-character revisions and full SHA-256 values into the manifest from the
API at implementation time.

## Environment setup (needs sudo, so Abhiram runs these)

```bash
sudo apt install -y cmake shellcheck libvulkan-dev glslc vulkan-tools spirv-headers mesa-vulkan-drivers
# CUDA 13.3 from NVIDIA's WSL-Ubuntu repo (as in SETUP.md), then: export PATH=/usr/local/cuda/bin:$PATH
SBV_JOBS=2 scripts/build_at_commit.sh v1.1.1 cpu
SBV_JOBS=2 SBV_CMAKE_ARGS="-DCMAKE_CUDA_ARCHITECTURES=89" scripts/build_at_commit.sh v1.1.1 cuda
```

No Vulkan engine is built or run in T1 (decided 2026-12-16, see problem 6). The Vulkan
packages above are needed only for `vulkaninfo`.

Every build failure goes into SESSION-LOG with the exact error text. Decision: keep
`build_at_commit.sh` unchanged (T2 owns it) and make CUDA explicit through
`SBV_CMAKE_ARGS`. The CPU build stays native; the CPU model is part of the machine
fingerprint, so a native build is never compared across laptops.

## Modules under `src/sbv/`

| Module | One responsibility |
|---|---|
| `cli.py` (exists) | argparse for `run` / `report`; exit codes. The only module that prints |
| `hashing.py` | `sha256_file()` and `canonical_digest(obj)` (sorted-key compact JSON → sha256). Used for the config ID, the fingerprint and record digests |
| `config.py` | TOML → frozen dataclasses; rejects missing and unknown keys; cross-key rules; expands the matrix; config ID |
| `provenance.py` | Finds and verifies the engine (path convention, `build-info.json`, binary sha256 recomputed) and the model (`scripts/models.tsv` row, sha256 recomputed); collects the machine block, the build block and the fingerprint; captures `--list-devices` |
| `server.py` | Process lifecycle: argv from config, free port, filtered env, spawn with parent-death signal, health wait, stop. Context manager |
| `client.py` | HTTP calls with timeouts (health, tokenize, completion, slot save/restore/erase); validates replies into typed results, including token/probability alignment; typed errors |
| `store.py` | Append-only JSONL: fsync'd append, load with digest check, torn-tail quarantine, duplicate/gap detection |
| `runner.py` | Orchestration: one fresh server per case and repeat, under the run lock, resuming from the store |
| `records.py` | The JSON stored for a completed turn and for a failure |
| `report.py` | Plain summary, comparability check, token-by-token comparison of two runs. No verdicts |

Other new files: `scripts/download_models.sh`, `scripts/models.tsv`, `docs/models.md`
(sources and the TinyLlama F16 conversion), `configs/t1-{cpu,cuda}.toml`, and
`tests/fake_llama_server.py`.

## TOML schema

Every key is required, and an unknown key is an error that names the key. In `[server]`, a
list value is a matrix axis, and the configs are the cartesian product. A run uses one
engine and one model. A case is an ordered list of turns; T1 cases have exactly one turn.

```toml
[run]
seed = 42
n_predict = 64
n_probs = 10
repeats = 2
add_special = true             # /tokenize options, stored with every turn
parse_special = false
startup_timeout_s = 180
request_timeout_s = 300
stop_timeout_s = 10

[engine]
commit = "1579b02545274244eb159d204218d8dfab37baf0"
backend = "cpu"                # cpu | cuda | vulkan

[model]
name = "tinyllama-1.1b-chat"   # row in scripts/models.tsv
quant = "Q4_K_M"

[server]
flash_attn = ["off", "on"]     # list = matrix axis -> 2 configs
parallel = 1
fit = "off"
kv_unified = false
cache_ram = 0
cache_prompt = false
cache_idle_slots = false
context_shift = false
cache_reuse = 0
checkpoint_min_step = 8192
swa_full = false               # false = flag omitted (no negative form); value still recorded
ctx_checkpoints = 0
ctx_size = 2048
gpu_layers = 0                 # int or "all"
device = "none"                # none | CUDA0 | Vulkan0
threads = 8
batch_size = 2048
ubatch_size = 512
cache_type_k = "f16"
cache_type_v = "f16"

[[cases]]
id = "capital"
turns = [{ text = "The capital of France is" }]

[[cases]]
id = "japanese"
turns = [{ text = "日本の首都は" }]    # expected to produce multi-byte output
```

The T1 configs contain at least 8 varied cases: factual completion, a list, code, arithmetic,
a long prompt (~300 tokens), a chat-template-shaped prompt, non-English text that should
produce multi-byte characters (Japanese), and one that tends towards emoji. The T1 baseline
uses `cache_idle_slots = false`, `context_shift = false`, `cache_reuse = 0` and
`cache_ram = 0`. Later probes turn these on deliberately, as separate configurations.

Cross-key rules: `cache_idle_slots = true` together with `cache_ram = 0` is rejected; case
ids must be unique; every case has ≥1 turn; `parallel` and `repeats` must be ≥1.

Values that make llama-server choose a setting for itself are rejected, in every point of a
matrix axis: `threads`, `ctx_size`, `batch_size` and `ubatch_size` must be ≥1, and
`gpu_layers` must be ≥0 or `"all"`. (`threads` ≤ 0 uses every hardware thread, `ctx_size` 0
takes the model's size and `gpu_layers` -1 means auto.)

**Config ID** = the first 16 hex characters of `canonical_digest` over {engine, model name +
manifest sha256, every server value, n_predict, n_probs, seed, add_special, parse_special}.
It does not change with key order or file formatting. Host, port, `--slot-save-path` and
log paths are run-local and excluded.

**Server argv** always contains `--model`, `--host 127.0.0.1`, `--port`, every `[server]`
setting as an explicit flag (`swa_full = false` is the one omission),
`--slot-save-path runs/<name>/slots/` (created before start) and `--log-verbosity 4`. Without
the slot path, save, restore and erase cannot work. Without the verbosity, the server log
does not show which device was used. `--log-verbosity` is a fixed argument, not a TOML key,
and is not part of the config ID.

**Each request** is `{"prompt": [token ids], "n_predict", "temperature": 0, "samplers":
["temperature"], "seed", "n_probs", "cache_prompt": <server.cache_prompt>, "id_slot": 0,
"return_tokens": true}`.

## Execution model

The work plan is the deterministic list of keys `config_id:case_id:repeat`, ordered by
config (matrix order), then case (file order), then repeat. **Every key gets a fresh
`llama-server` process.** The paper defines stateless calibration as fresh processes, so
T1 does not rely on `slot_erase` to clear state, and the T1 run path never calls it. The
client keeps save, restore and erase for T3.

For one key: start server → for each turn: tokenize → completion → validate → stop server →
write **one** record. A record is written only after the whole case has finished, so a
multi-turn case is never half-recorded.

## JSONL record (`runs/<name>/records.jsonl`, one per case and repeat)

```json
{"schema": 1, "seq": 0, "key": "3f9c0a1be27d4c55:capital:0", "status": "ok",
 "config_id": "3f9c0a1be27d4c55", "case_id": "capital", "repeat": 0, "seed": 42,
 "engine": {"commit": "1579b02545274244eb159d204218d8dfab37baf0", "backend": "cpu",
            "binary_sha256": "<64 hex>", "devices": ["(none)"]},
 "model": {"name": "tinyllama-1.1b-chat", "quant": "Q4_K_M", "sha256": "<64 hex>"},
 "machine_fingerprint": "<16 hex>",
 "server_args": ["engines/1579b0254527/cpu/bin/llama-server", "--model", "...", "--host", "127.0.0.1",
                 "--port", "41873", "--flash-attn", "off", "...", "--slot-save-path", "runs/cpu-a/slots/"],
 "stripped_env": ["GGML_CUDA_FORCE_MMQ"],
 "server_log": "logs/3f9c0a1be27d4c55.capital.0.log",
 "turns": [
   {"index": 0,
    "prompt_text": "The capital of France is",
    "tokenize": {"add_special": true, "parse_special": false},
    "prompt_token_ids": [1, 450, 7483, 310, 3444, 338],
    "request": {"n_predict": 64, "temperature": 0, "samplers": ["temperature"], "seed": 42,
                "n_probs": 10, "cache_prompt": false, "id_slot": 0, "return_tokens": true},
    "generated_token_ids": [3681, 29889],
    "generated_text": " Paris.",
    "logprobs": [-0.0123, -0.3311],
    "top_logprobs": [[{"id": 3681, "logprob": -0.0123}, {"id": 278, "logprob": -4.91}], [...]],
    "alignment": "exact", "null_indexes": [], "ambiguous_indexes": [], "non_finite_indexes": [],
    "stop_type": "limit", "truncated": false, "tokens_evaluated": 6, "tokens_cached": 0,
    "state_events": [{"event": "server_start", "pid": 12345}]}
 ],
 "error": null,
 "digest": "<sha256 of the canonical record without this field>"}
```

`generated_text` is the `content` string of the `/completion` reply, stored for every turn
beside the token ids. The token ids are authoritative; the text is there for reading.

`logprobs[i]` and `top_logprobs[i]` are `null` where the server gave no probabilities for
token `i`, or where alignment is ambiguous (next section).

**Error records** carry `status: "error"`, `error: {type, message, turn_index, exit_code,
log_tail, response_body}`, and the turns completed before the failure. For a
`MalformedResponse`, `response_body` is the path, relative to the run directory, of the raw
reply saved under `logs/`; otherwise it is null. They are data. Resume never retries
them, and `sbv run` exits 1 if any case failed.

## Token/probability alignment (`client.py`)

`tokens` (length n) contains every generated id; `completion_probabilities` (length m ≤ n)
contains one entry per token after which the server considered the text complete. The server
skips the entry for a token after which the text is incomplete, and the next entry's `bytes`
hold everything since the previous one.

"Complete" means what llama.cpp's `validate_utf8` says (server-common.cpp:1121), which is not
the same as valid UTF-8: it only looks for a lead byte too close to the end and never checks
continuation bytes. The pieces `E3`, `61`, `62` produce one entry with bytes `E3 61 62`. The
client ports that function and uses it for every decision below.

Rule:
1. An assignment gives each entry, in order, one token with the same id.
2. Tokens without an entry may sit directly before an entry only if that entry's `bytes` are
   complete and some shorter prefix of them is incomplete. There is no length requirement,
   because a skipped token can have empty text.
3. Tokens without an entry may follow the last entry only if `content` contains U+FFFD, which
   is what the server's JSON encoder makes of text that ends inside a character.
4. A missing `completion_probabilities` key counts as zero entries only if `content` contains
   U+FFFD. The server omits the key when every token was skipped (server-task.cpp:351).
5. A token keeps an entry only if it has that entry in every valid assignment. A token with no
   entry in any of them is `null`. A token whose owner differs between valid assignments is
   `null` and listed as ambiguous.
6. If no valid assignment exists, the reply is `MalformedResponse`, which becomes an error
   record. This includes `m > n` and an id that matches no token.

Every turn stores `alignment: "exact" | "utf8_gaps" | "ambiguous"`, the null indexes and the
ambiguous indexes, so T4 can count them. Skips, trailing tokens and a missing key accepted
under rules 2–4 are `utf8_gaps`, never an engine error.

A probability that is NaN in the engine arrives as `"logprob": null`, on an entry or on one
of its `top_logprobs` candidates. The turn is still completed: the value is stored as null
and the token index is listed in `non_finite_indexes`. Where the owner of such an entry is
ambiguous, every index that may own it is listed. `null_indexes` keeps its meaning, tokens
with no entry assigned. A `logprob` that is absent or has any other type is
`MalformedResponse`.

## Run manifest and machine fingerprint

`runs/<name>/manifest.json` is written once, at the start of a run:

```json
{"schema": 1, "sbv_version": "0.1.0", "sbv_git_commit": "<40 hex>", "sbv_git_dirty": false,
 "sbv_source_sha256": "<64 hex, over the package's .py files>",
 "config_toml": "<file text>", "config_digest": "<64 hex>", "plan": ["3f9c0a1be27d4c55:capital:0", "..."],
 "machine": {
   "cpu_model": "<from /proc/cpuinfo 'model name'>",
   "gpu_name": "<nvidia-smi --query-gpu=name>",
   "nvidia_driver_version": "<nvidia-smi --query-gpu=driver_version>"},
 "machine_fingerprint": "<first 16 hex of canonical_digest(machine)>",
 "build": {
   "build_info": { "...full build-info.json contents, verbatim..." },
   "cuda_toolkit_version": "<CMAKE_CUDA_COMPILER_VERSION from the build's CMake files, or 'none'>",
   "cxx_compiler": "<CMAKE_CXX_COMPILER_ID + CMAKE_CXX_COMPILER_VERSION from the build's CMake files>",
   "devices": ["<llama-server --list-devices lines>"]},
 "model": {"name": "...", "quant": "...", "sha256": "..."},
 "stripped_env": ["GGML_CUDA_FORCE_MMQ"]}
```

Sources and fallbacks:
- **Fingerprint:** uses only `cpu_model`, `gpu_name` and `nvidia_driver_version`. A CPU
  build and a CUDA build on the same laptop therefore share it.
- **GPU name and driver version:** `nvidia-smi --query-gpu=name,driver_version
  --format=csv,noheader`. When nvidia-smi is absent, both are recorded as `"none"`.
- **Toolkit and compiler versions:** read from
  `engines/<sha12>/<backend>/cmake/CMakeFiles/<cmake version>/CMakeCUDACompiler.cmake` and
  `CMakeCXXCompiler.cmake`. These name the compilers that actually built the binary.
- **`sbv_git_dirty`:** `true` if `git status --porcelain` in the sbv checkout prints
  anything, else `false`. `sbv report` prints a LIMITATION line when it is `true`, because
  the recorded commit is then not the code that produced the records.
- **Any missing fact:** recorded as `"unverified"`, never guessed.

**Comparability (`sbv report A --compare B`).** Before any record is read, the report
requires `machine_fingerprint` and `build_info.commit` to be equal. On a mismatch it exits
2 with `refusing to compare: different machine` (or `engine commit`), followed by each
differing field with both values. **Build differences are never refused**, because
cross-backend comparison needs them. Backend, `binary_sha256`, `cmake_args`, toolkit and
compiler differences are printed above the comparison.

## Resume, process cleanup, timeouts

**Lock.** `sbv run` holds `fcntl.flock` on `runs/X/run.lock` from before it reads the run
directory until it exits. A second `sbv run` on the same directory exits 2 and changes
nothing. The kernel releases the lock when the process ends, including by `kill -9`.

**Resume.** `sbv run cfg.toml --out runs/X`, pointed at an existing `runs/X`:
1. Requires the manifest's config digest, plan, `binary_sha256`, model sha256, machine
   fingerprint, `sbv_source_sha256`, `sbv_git_commit` and `sbv_git_dirty` to equal the
   recomputed values. If any differs, it refuses and names the field.
2. Loads the records. If the last line has no trailing `\n`, or fails JSON parsing or the
   digest check, it moves the line to `records.jsonl.torn-<n>` (evidence is kept) and
   truncates the file. A bad line anywhere else is a hard error.
3. Requires `seq` to be 0..n-1 with `key[i] == plan[i]`. A duplicate or a gap is a hard
   error, never silently fixed.
4. Continues from `plan[n]` with a fresh server. Error records count as done. Each append
   is one `write` + `flush` + `fsync`.

Because every key runs in its own fresh process, and a record is written only after its
whole case has finished, a resumed run is equivalent to an uninterrupted one.

**Process cleanup.** `Popen(..., start_new_session=True, preexec_fn=set_pdeathsig)`.
`set_pdeathsig` calls `prctl(PR_SET_PDEATHSIG, SIGKILL)` through `ctypes`, so `kill -9` of
`sbv` takes the server down too. `Server` is a context manager whose `__exit__` always runs
`stop()`: SIGTERM to the process group, wait `stop_timeout_s`, then SIGKILL, then wait.
`sbv` turns SIGTERM into `SystemExit`, so `finally` blocks run. Ctrl+C is a
KeyboardInterrupt that unwinds through `__exit__`; the CLI exits 130 and leaves the run
resumable.

A background process started from a non-interactive shell inherits SIGINT as ignored, and
Python then never raises KeyboardInterrupt, so the `kill -INT` proof would do nothing. The
CLI therefore installs `signal.default_int_handler` for SIGINT explicitly at startup.

**Env.** The child env is the parent env minus every `LLAMA_*` and `GGML_*` name. PATH,
LD_LIBRARY_PATH and the rest are kept, because WSL CUDA needs them. Stripped names (never
values) go into the manifest and every record.

**Port.** Bind `127.0.0.1:0` in Python, read the port, close the socket, pass `--port`. If
the server exits during startup with `couldn't bind` in its log, retry up to 3 times with a
new port. Any other early exit raises `EngineExited` with the exit code and the last 40 log
lines.

**Timeouts.** Startup: poll `/health` every 0.25 s until 200, the process exits, or
`startup_timeout_s` passes (`StartupTimeout`, then stop). Request: urllib `timeout =
request_timeout_s` (`RequestTimeout`). This is a per-socket-operation timeout; non-streamed
`/completion` sends nothing until it is done, so it equals the total time. Stop:
`stop_timeout_s`, then SIGKILL. A connection error during a request plus a dead process
gives `EngineCrashed`; a connection error from a live process or an HTTP error status gives
`RequestFailed`; a reply that isn't JSON, lacks a required field or fails alignment
gives `MalformedResponse`. Server stdout and stderr go to
`runs/<name>/logs/<config_id>.<case_id>.<repeat>.log`.

**Exit codes.** 0 = every case ok; 1 = at least one error record; 2 = usage error, config
error or refusal; 130 = interrupted.

## Tests written first (`uv run pytest`, no GPU or model; fake server on 127.0.0.1 only)

`tests/fake_llama_server.py` is a stdlib `http.server`. It accepts llama-server's argv
(including `--list-devices` and `--slot-save-path`), and its behaviour is set by
`FAKE_MODE`: `ok`, `health_delay`, `never_ready`, `exit_on_start`, `hang`,
`crash_mid_request`, `drop_connection`, `http_error`, `malformed_json`, `missing_probs` and
a few lifecycle modes. Alignment cases need no server and are tested on reply bodies. Tests install it as an executable `llama-server` inside a
fake `engines/<sha12>/<backend>/` tree with `build-info.json` and fixture CMake files, next
to a tiny fake model listed in a temporary manifest.

1. `test_config.py`: a valid file loads; each missing key (parametrized) raises and names
   it; an unknown key raises; a 2-value axis gives 2 configs; the ID is stable across key
   reorder, changes per value, and ignores the slot-save path and port; the dataclass is
   frozen; `cache_idle_slots=true` + `cache_ram=0` is rejected; a missing `repeats` raises;
   the argv contains every required flag (parametrized over the AGENTS list plus the five
   new ones), `--slot-save-path` and `--log-verbosity 4`; `swa_full=false` omits the flag;
   each auto value (`threads` 0, `ctx_size` 0, `gpu_layers` -1 and the like) is rejected.
2. `test_server.py`: health delay then ready; never ready gives `StartupTimeout` and no pid
   left; exit on start gives `EngineExited` with the log tail; no pid left after a normal
   exit, an exception, or a KeyboardInterrupt inside `with`; parent SIGKILL removes the
   child (helper subprocess); `LLAMA_ARG_CTX_SIZE` and `GGML_CUDA_FORCE_MMQ` set in the
   parent are absent from `/proc/<pid>/environ` and are listed by name.
3. `test_client.py`: `hang` gives `RequestTimeout`; `crash_mid_request` gives
   `EngineCrashed`; `malformed_json` and `missing_probs` give `MalformedResponse`; slot
   save, restore and erase send the right path and body.
4. `test_alignment.py`, on reply bodies: exact case gives no nulls; a split character gives
   nulls only at the skipped tokens; `E3 61 62` is `utf8_gaps`; a missing key is `utf8_gaps`
   with U+FFFD and `MalformedResponse` without; a trailing partial gives a null tail with
   U+FFFD and `MalformedResponse` without; two possible owners give `alignment: "ambiguous"`;
   an id matching no token and `m > n` give `MalformedResponse`; `validate_utf8` matches
   llama.cpp on fixed vectors.
5. `test_store.py`: append/load roundtrip; a tampered record fails its digest; a torn last
   line is quarantined and truncated; a duplicate key raises; a seq gap raises; a manifest
   mismatch on resume (binary sha, fingerprint) raises and names the field.
6. `test_runner.py`: a full run writes exactly plan-length records (cases × repeats ×
   configs), each record is from a different server pid, and every turn carries
   `generated_text`. Interrupt after k records (an
   injected exception, plus a subprocess killed with SIGKILL), resume, and get seq 0..N-1
   with no duplicates. A crash on one case gives an error record; the remaining cases still
   run; the exit code is 1; and a resume does not retry the failed case. A 2-turn fake case
   writes a single record with 2 turns.
7. `test_provenance.py`: reads compiler and CUDA versions from fixture CMake files; a
   missing nvidia-smi gives `"none"`; the fingerprint uses only the three machine fields,
   is stable across calls, changes when any of them changes, and stays the same between a
   CPU build and a CUDA build.
8. `test_report.py`: two identical runs report "identical N/N tokens"; a divergent pair
   reports the first divergent index and both token ids; differing prompt ids are flagged;
   a different fingerprint or engine commit gives exit 2 and names the field; a different
   backend or `binary_sha256` is compared, with the differences printed. A manifest with
   `sbv_git_dirty: true` prints a LIMITATION line, and one with `false` does not.
9. `test_cli.py` (extend): `run --dry-run` prints one exact command per config and starts
   no process. A subprocess started with SIGINT ignored gets a KeyboardInterrupt from
   `kill -INT` once `main` has run.

## Commit sequence (`feat/core-harness`)

0. `docs: add T1 implementation plan` (this file as `docs/tasks/T1-plan.md`)
1. `chore: add model manifest and download script` (models.tsv, download_models.sh with
   curl + sha256 check + `.part` rename, docs/models.md)
2. `feat: add typed TOML configuration with matrix expansion`
3. `docs: require state-affecting server flags and strip engine env vars` (AGENTS.md engine
   rules: the five new flags, `LLAMA_*`/`GGML_*` stripping, `samplers` and `n_predict` in
   requests; lands with the config code that enforces them)
4. `feat: add engine, build and machine provenance`
5. `test: add fake llama-server` + `feat: add llama-server process lifecycle`
6. `feat: add llama-server HTTP client with token/probability alignment`
7. `feat: add append-only run store with resume`
8. `feat: add run orchestration and sbv run`
9. `feat: add sbv report with run comparison`
10. `chore: add T1 example configs for cpu and cuda`
11. `docs: update architecture, session log and todo`

Each commit passes the full check. Then I open the PR with the evidence below.

## Acceptance criteria → proving command

`uv run` starts `sbv` as a child process, so `kill $!` would hit `uv` and leave `sbv`
running. Every kill, Ctrl+C and timeout proof therefore uses `.venv/bin/sbv` directly. Each
interruption waits until at least one record exists, and before the last one, instead of
using a fixed sleep:

```bash
wait_mid() { until [ -s "$1/records.jsonl" ] && [ "$(wc -l < "$1/records.jsonl")" -ge 1 ]; do sleep 0.2; done; wc -l < "$1/records.jsonl"; }
```

| Criterion | Command (output pasted in the PR) |
|---|---|
| CI green | `uv run ruff format --check . && uv run ruff check . && uv run mypy && uv run pytest && shellcheck scripts/*.sh`, then `gh pr checks` |
| TinyLlama Q4_K_M on CPU and CUDA with top-k | `scripts/download_models.sh tinyllama-1.1b-chat Q4_K_M`; `.venv/bin/sbv run configs/t1-cpu.toml --out runs/cpu-a`; same for `t1-cuda.toml` → `runs/cuda-a`; `.venv/bin/sbv report runs/cpu-a` (top-k count per token, null counts); `head -1 runs/cpu-a/records.jsonl \| python3 -m json.tool` |
| Log proves the RTX 4050 | `grep -E 'using device\|offloaded .* layers to GPU' runs/cuda-a/logs/*.log` |
| Vulkan device recorded; llvmpipe a limitation | `vulkaninfo --summary`, with the device section pasted in the PR and SESSION-LOG.md. No Vulkan engine is built or run |
| Same config twice, token by token | `.venv/bin/sbv run configs/t1-cpu.toml --out runs/cpu-b`; `.venv/bin/sbv report runs/cpu-a --compare runs/cpu-b` (same for CUDA). The `repeats = 2` pairs inside one run are also compared. A mismatch is reported as found and kept |
| Kill + restart gives one complete set | `.venv/bin/sbv run configs/t1-cpu.toml --out runs/kill & pid=$!; wait_mid runs/kill; kill -9 $pid`; `pgrep -a llama-server \|\| echo none`; rerun the same command; `.venv/bin/sbv report runs/kill` (N/N, seq contiguous, torn tail noted); `ls runs/kill/records.jsonl.torn-* 2>/dev/null` |
| No server left after success, failure, Ctrl+C | `pgrep -a llama-server \|\| echo none` after a successful run; after a failing config (`device = "CUDA9"`, exit 1); after `.venv/bin/sbv run … & pid=$!; wait_mid …; kill -INT $pid` (exit 130); after `timeout -s INT 30 .venv/bin/sbv run …`; after `kill -9` (row above) |
| Comparability enforced | `python3 -m json.tool runs/cpu-a/manifest.json` (machine block, build block with full build_info); `.venv/bin/sbv report runs/cpu-a --compare runs/cuda-a` runs (same fingerprint and commit; build differences printed); a copy of `runs/cpu-b` with an edited `nvidia_driver_version` gives exit 2 and the reason |
| Traces to commit, flags, model hash, seed | `.venv/bin/sbv report runs/cpu-a` (commit, cmake args, server argv, model sha, seed per config); `sha256sum models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf engines/1579b0254527/cpu/bin/llama-server` match the record |

## Problems in the specification (accepted 2026-12-16)

1. **The README's `/completion` example is wrong.** The non-streamed reply's key is
   `completion_probabilities` (server-task.cpp:352), not `probs`. I follow the source.
2. **"Greedy" plus `n_probs` does not use the greedy sampler.** When `n_probs > 0` the
   server always appends `dist` (sampling.cpp:410–414). Greedy decoding then depends on
   `temperature = 0`, which makes the temp sampler keep only the argmax (first index wins a
   tie, llama-sampler.cpp:271). Requests also send `samplers: ["temperature"]`, so that no
   penalty, DRY, top-k or top-p sampler is in the chain. AGENTS.md's required request
   fields gain `samplers` and `n_predict`.
3. **The AGENTS.md flag list was incomplete.** Fixed in this PR: cache_idle_slots,
   context_shift, cache_reuse, checkpoint_min_step and swa_full, plus `LLAMA_*` and
   `GGML_*` env stripping.
4. **"Stateless" also needs `cache_ram = 0`.** With the default 8192 MiB, the RAM prompt
   cache survives a slot erase. The T1 baseline sets 0, and every case also gets a fresh
   process.
5. **Toolchain.** CUDA, Vulkan and shellcheck can't be built or run until the sudo installs
   above, and CI's shellcheck step can't be reproduced locally until then. The GCC worry
   does not apply to CUDA 13.3.
6. **Vulkan in WSL can't be a native NVIDIA Vulkan driver.** Checked 2026-12-16:
   `vulkaninfo --summary` on the laptop lists one device, `llvmpipe (LLVM 22.1.2, 256 bits)`,
   of type `PHYSICAL_DEVICE_TYPE_CPU`. Vulkan was therefore removed from T1: no config, no
   engine build and no run. It is recorded as a limitation.
7. **TinyLlama has no F16 GGUF upstream.** `docs/models.md` documents
   `convert_hf_to_gguf.py --outtype f16` from `TinyLlama/TinyLlama-1.1B-Chat-v1.0`. Running
   it needs torch, transformers, sentencepiece and gguf, so it is documented and not run.
   Its sha256 stays `unverified`.
8. **Llama-3.2-3B F16 (6.43 GB) can't run on GPU here** (6 GB of VRAM), and on CPU it is
   marginal (5.9 GiB available RAM). It is listed in the manifest and marked "not runnable
   here".
9. **`build-info.json` doesn't fully describe GPU builds.** It records `${CXX:-c++}` and
   leaves out the nvcc/Vulkan SDK versions and `GGML_NATIVE`. T2 owns the script. The
   manifest's build block fills the gap from the build's CMake files, and the missing
   fields go into TODO for T2. The Vulkan SDK version stays `unverified`.
10. **Unit tests use loopback.** "No network" is read as "no external network". The spec's
    fake HTTP server needs 127.0.0.1.
11. **The token and probability lists can differ in length.** The spec assumes one
    probability entry per token. The server drops the entry for any token that leaves an
    incomplete UTF-8 character (server-context.cpp:2147). The alignment rule above handles
    this, and null positions are counted and reported.

Resolved in review: the fingerprint is machine-only (CPU, GPU, driver). Build fields are
reported, never refused. A `binary_sha256` mismatch is not refused in a comparison, but
resume requires the same binary.

## Verification

Full check before every push. Engine-marked tests (`uv run pytest -m engine`) run the CPU
twice-run comparison and the kill/resume test against the real TinyLlama build. Then every
command in the acceptance table runs on this laptop, and its output goes into the PR. If two
identical runs disagree, I report it with the run directories kept and change nothing.
Finally I update SESSION-LOG.md (agent: Claude Code, Opus 5.5) and TODO.md, and open the PR.
