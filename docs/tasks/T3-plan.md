# T3 plan — stateful probes and state-free replay (revision 2)

## Context

T1 runs one fresh `llama-server` per case and records greedy tokens. T3 has to drive one server
through state (prompt cache, batch splits, context shift, slot save/erase/restart/restore,
FA and KV-type axes), and replay every stateful turn in a fresh, cache-off process. T4 will
judge those pairs. This task still gives no verdicts. Spec: `docs/tasks/T3-stateful-probes.md`.
Branch `feat/stateful-probes` (clean, at `5cf8913`). Agent: Claude Code (Opus 5.5).

Revision 2 adds Abhiram's review items 1–9: cross-config pairs, `n_predict = 8` on turn 0,
the `p5-fault-partial` case, `restore_rejected`, `pending_events`, `cache_n_expected`, P2 over
K types, P4 with `p5-restart`, and `kind` in the report from commit 5.

Approved by Abhiram on 2026-12-16. Work stops at the review checkpoint after commit 5.

## 1. Engine facts, checked in v1.1.1 source (`engines/1579b0254527/src`, HEAD `1579b02…`)

Paths below are relative to that directory. `sc` = `tools/server/server-context.cpp`.

**How `cache_n` is computed**
- `timings.cache_n` is `slot.stats.n_prompt_cached` (`tools/server/server-common.cpp:149`). It is
  in the `/completion` reply as `"timings"` (`tools/server/server-task.cpp:349`).
- `n_past` starts at 0 (`sc:4038`). It is set from cache only when the request has
  `cache_prompt` true: `n_past = slot.prompt.tokens.get_common_prefix(input_tokens)` (`sc:4104-4106`).
  Otherwise it is 0 (`sc:4183-4186`).
- With `--cache-reuse` above 0, KV chunks can also be shifted in (`sc:4124-4182`). T3 keeps 0.
- `get_reuse` can lower `n_past` for SWA or hybrid models (`sc:4246-4275`). TinyLlama is
  neither.
- If the whole prompt is cached, `n_past` is reduced by 1 so that one token is evaluated
  (`sc:4292-4296`). Then `stats.n_prompt_cached = n_past` (`sc:4298`).
- With `--cache-ram 0` no host prompt cache is created (`sc:1639-1647`), so `cache_n` can only
  come from the slot's own KV.
- `timings.prompt_n` (`n_prompt_processed`) goes up once per prompt token decoded
  (`sc:5114`). Prompt tokens go into a batch while `batch.size() < n_batch` (`sc:4442`), so
  `prompt_n > batch_size` proves the prompt took at least two batches.
- The slot keeps prompt + generated − 1 tokens. The last sampled token is never decoded
  (69 = 6 + 64 − 1, SESSION-LOG). So turn k+1 should see
  `cache_n = len(prompt_k) + len(gen_k) − 1`.

**When a context shift happens and what it drops**
- It runs only in `pre_decode`, for a slot that is **generating**, when
  `prompt.n_tokens() + 1 >= n_ctx` (`sc:3769`). A prompt never triggers it. A prompt of
  `n_ctx` tokens or more is rejected with HTTP 400 (`sc:4082-4090`).
- `n_keep` is the request's `n_keep` (−1 means the whole prompt), +1 when the model adds BOS,
  capped at `n_ctx − 4` (`sc:3791-3797`).
- `n_left = n_tokens − n_keep` and `n_discard` = the request's value, or `n_left/2` when it is 0,
  clamped to `[0, n_left−1]` (`sc:3799-3803`).
- It drops positions `[n_keep, n_keep+n_discard)` (`seq_rm`), moves the rest back by
  `n_discard` (`seq_add` with a K-shift, `sc:3807-3808`), compacts the token list
  (`sc:3812-3824`), and sets `truncated = true` (`sc:3826`).
- K-shift with a quantized K takes a separate path (`src/llama-kv-cache.cpp:2270`).
- Log line: `SLT_WRN … "slot context shift, n_keep = %d, n_left = %d, n_discard = %d"`
  (`sc:3805`). The prefix includes `task <id>` (`tools/server/server-common.h:32`).
- With context shift off, `truncated` is set at `sc:2189` instead. For completions, those two
  lines are the only places that set it. So `truncated` with context shift on means a shift
  happened. It is reset per task (`sc:449`).
- `n_keep`/`n_discard` request fields: `tools/server/server-schema.cpp:56-62`. Their defaults
  come from server params (`common/common.h:482`), so T3 sends them explicitly.
- Logs are written by a worker thread (`common/log.cpp:344`), so a line can arrive after its
  HTTP reply. Log evidence is read only after the process has stopped. Each request logs
  `new prompt, n_ctx_slot = …, n_keep = …, task.n_tokens = N` with its task id. The line is
  in the real T1 logs, e.g. `runs/cpu-a/logs/a7bbb54a951ffbf1.arithmetic.0.log:213`.

**What slot save and restore write and check**
- Save (`sc:3208-3269`) writes `llama_state_seq_save_file`
  (`src/llama-context.cpp:4063-4081`). The file holds, in order:
  - magic `ggsq` and version 4 (`include/llama.h:43,49`), then a token count and the packed
    tokens. The packing is a `-1` marker, a version and the token vector
    (`tools/server/server-common.cpp:718-737`).
  - KV state (`src/llama-kv-cache.cpp:2367-2437, 2517-2649`): `n_stream`, `cell_count`, and per
    cell `pos`, `n_seq_id` and `seq_id`. Then `v_trans`, `n_layer`, `n_rot_k` and `n_rot_v`.
    Then per layer the K type (i32), row size (u64) and rows.
  - Then the V section. Without transposition (FA on, `:2586-2611`) it is per layer: V type
    (i32), row size (u64) and rows. With transposition (FA off, `:2612-2648`) it is per layer:
    V type (i32), element size (u32), GQA width (u32) and `n_embd_v_gqa` × cells elements.
  - Last, optional context-checkpoint and draft appendices (`sc:2823-2935`). Both are empty
    with `--ctx-checkpoints 0` and no draft model.
  - The reply's `n_saved` is the token count (`sc:3265`).
- Restore (`sc:3270-3338`) **checks**:
  - magic and version (`src/llama-context.cpp:4017`), and token count against file size (`:4029`);
  - packed-token version (`tools/server/server-common.cpp:740-748`);
  - `n_stream` (`src/llama-kv-cache.cpp:2471`), `n_seq_id == 1` (`:2683`) and that the cells fit (`:2657`);
  - layer count, V transposition and rotation (`:2860-2883`);
  - **per layer K type and row size, then per layer V type** (`:2886-2983`). K data and earlier
    V layers are copied into the cache **before** a later V type is checked (`:2911-2913`,
    `:2945-2947`).
  - restored length ≤ `n_ctx` (`sc:3306`) and token ids below `n_vocab` (`sc:3310`,
    `tools/server/server-common.cpp:972`).
- A failure inside `state_read` calls `state_clear`, which zeroes the K/V data written so far
  (`src/llama-kv-cache.cpp:2506-2508, 3027-3060`), and throws. `llama_state_seq_load_file`
  catches the throw and returns 0 (`src/llama-context.cpp:5093-5102`).
- The server then answers `"Unable to restore slot: No available space in KV cache or invalid
  slot save file"` (`sc:3299-3318`) with `ERROR_TYPE_INVALID_REQUEST`, which is HTTP 400
  (`tools/server/server-common.cpp:103-106`). An invalid filename is also an
  `INVALID_REQUEST` 400 (`sc:6675-6677`).
- Restore does **not** check the K/V payload bytes or cell positions.
- `n_restored` is the token count read from the file (`sc:3334`). It does not show that the
  KV was used.
- The filename is joined to `--slot-save-path` (`sc:6679`). The server appends `/` if it is
  missing (`common/arg.cpp:3691`). `:` is forbidden in filenames
  (`common/common.cpp:868`), so record keys cannot be used as filenames.

**TinyLlama geometry** (real log `runs/cpu-a/logs/a7bbb54a951ffbf1.capital.0.log:57-69,169`):
`n_layer = 22`, `n_head_kv = 4`, `n_embd_head_k = 64`, `n_embd_k_gqa = n_embd_v_gqa = 256`. So
an f16 K or V row is 512 bytes.

**Limits on KV-cache types**
- Allowed: f32, f16, bf16, f8_e4m3, q8_0, q4_0, q4_1, iq4_nl, q5_0, q5_1 (`common/arg.cpp:281-292`).
- A quantized V cache needs flash attention. With `--flash-attn off`, context creation fails
  (`src/llama-context.cpp:4574-4581`, and again at `:603-605`).
- **A quantized K or V turns on Hadamard attention rotation** when the head size is a multiple
  of 64 (`src/llama-kv-cache.cpp:311-326`). TinyLlama's head size is 64. The only switch is
  `LLAMA_ATTN_ROT_DISABLE` (`:300`), and sbv strips every `LLAMA_*` variable. So P4 compares
  f16 with q8_0 **plus rotation**, and so does the q8_0 K configuration of P2.

## 2. What in the spec is wrong or cannot work

1. **Context growth cannot cross `n_ctx` through prompts.** A prompt of `n_ctx` tokens or more
   is rejected (`sc:4082`), and a shift only happens during generation (`sc:3769`). P2 crosses
   the context limit by **generating** past it inside one turn.
2. **No turn can follow a context shift.** The token-ID history is then longer than `n_ctx`, and
   the server rejects it. Continuing from the tokens that survived the shift would break item 2
   of the spec, and its replay would not be equivalent either (point 3). So the shifting turn
   must be the last `complete` of its case. If a shift happens earlier, sbv writes an error
   record (`ProbeError`), not a silent 400.
3. **No state-free request is equivalent to the computation after a shift.** The K/V of the
   surviving tokens at layers ≥ 1 were computed while attending to the discarded tokens.
   `seq_rm` and `seq_add` only rotate K (`sc:3807-3808`). Replaying only the surviving tokens
   computes something mathematically different. **What P2 replays:** the stateful turn's exact
   prompt IDs and `n_predict`, in a fresh process with cache off and **context shift on**. The
   shift depends only on token counts (`sc:3791-3803`), so the replay shifts at the same
   token, with the same `n_keep`, `n_left` and `n_discard`. sbv checks this from both logs and
   records any mismatch. The pair isolates prompt-cache state. The shift happens on both
   sides, so no replay can isolate the shift itself. That is reported as a limitation; the
   shift turn is still compared between runs and configurations.
4. **`n_restored > 0` does not prove the restore was used.** It is a token count from the file
   (`sc:3334`). Evidence needs `cache_n > 0` and `cache_n == cache_n_expected` on the next
   turn (section 6).
5. **P4 compares more than the cache type.** q8_0 also turns on attention rotation for
   TinyLlama (section 1). The spec's flash-attention constraint is correct: P4 fixes
   `flash_attn = "on"`. Config loading will also reject quantized V with FA off.
6. **"P3/P4 are axes over P1" with a cartesian matrix** makes K × V = 4 configurations,
   including the mixed f16/q8_0 pairs. All four are approved.
7. **"Existing T1 configs keep working"** means the new case keys must be optional. That breaks
   T1's rule that every key is required, but only inside `[[cases]]`. A multi-turn `turns`
   case now continues by token IDs instead of tokenizing each turn on its own. No committed
   config is multi-turn; one T1 unit test changes.
8. **Where corruption can land.** Restore rejects header, metadata and type corruption. It
   accepts corrupted K/V payload bytes and positions without any check. The payload offset
   depends on token count, so the fault step accepts negative offsets, counted from the end of
   the file. A type field corrupted in the **last** layer is rejected only after K and earlier
   V data were written, which exercises `state_clear` (`p5-fault-partial`).
9. **Within one run, configurations are never compared to each other.** `report._by_position`
   pairs configurations across two runs only, so FA off/on and f16/q8_0 in one run go
   unpaired. The fix is the cross-config section in commit 8.

## 3. TOML schema

A case has either `turns` (unchanged; it becomes `complete` steps) or `steps`, never both.
`[run]`, `[engine]`, `[model]` and `[server]` are unchanged, so the T1 files load as they
are and keep the same config IDs and `config_digest`.

```toml
[[cases]]
id = "p5-erase"
steps = [
  { do = "complete", text = "The three primary colours are", n_predict = 8 },
  { do = "save" },
  { do = "erase" },
  { do = "restore" },
  { do = "complete", text = " Mixing two of them gives", expect = ["restore"] },
]

[[cases]]
id = "p5-fault-payload"                          # fault cases set no `expect`
steps = [
  { do = "complete", text = "The three primary colours are", n_predict = 8 },
  { do = "save" },
  { do = "corrupt", offset = -1, xor = 255 },    # last byte = V payload of the last layer
  { do = "erase" },
  { do = "restore" },
  { do = "complete", text = " Mixing two of them gives" },
]

[[cases]]
id = "p2-growth"           # server: ctx 512, batch 128, ubatch 32, shift on, cache_type_k axis
steps = [
  { do = "complete", text = "<~230-token passage>", n_predict = 16 },
  { do = "complete", text = "<~150-token passage>", n_predict = 16, expect = ["prompt_cache", "batch_split"] },
  { do = "complete", text = "<~40-token passage>", n_predict = 200, expect = ["prompt_cache", "context_shift"] },
]
```

Rules, enforced in `load_experiment` with `ConfigError`:
- `do` is one of `complete | save | corrupt | erase | restart | restore`.
- `complete` takes `text`, plus optional `n_predict` (≥ 1, default `run.n_predict`) and
  optional `expect`, a subset of
  `prompt_cache | batch_split | context_shift | restore | restore_rejected`.
- `corrupt` takes `offset` (an int; negative counts from the end) and `xor` (1–255).
- The first step is `complete`, and so is the last.
- `restore` and `corrupt` need an earlier `save` in the case. `corrupt` must sit between a
  `save` and a `restore`.
- Unknown keys are rejected, and so is a quantized `cache_type_v` with `flash_attn = "off"`
  (`src/llama-context.cpp:4580`).
- There is one slot file per record: `slots/<config>.<case>.<repeat>.slot`. A later save
  overwrites it.

Turn prompts:
- Turn 0: `tokenize(text, add_special=run.add_special)`.
- Turn k > 0: `prev.prompt_token_ids + prev.generated_token_ids + tokenize(text, add_special=false)`.
  BOS is never inserted mid-sequence. The history carries across erase and restart, because
  only server state is reset there.
- Every request also sends `"n_keep": 0, "n_discard": 0`. This changes the stored `request`
  of T1 cases, but not their computation.
- `ignore_eos` is never sent. With `n_probs` the probabilities are read from the raw logits
  (AGENTS.md), so banning EOS would show up as false greedy violations.

**Replayed turns** are worked out from the config alone: every `complete` that is not the
first step of a server process, that is, not step 0 and not right after `restart`. T1 cases
have no replayed turns, so their work plan is unchanged.

## 4. Record schema (`SCHEMA = 2`)

Stateful record: the T1 shape plus `kind`, `replays` and, on error, `pending_events`. Turn
fields added:

```json
{"schema": 2, "kind": "stateful", "key": "e8b5dfe12d37f02b:p5-erase:0", "status": "ok",
 "...": "T1 fields unchanged (engine, model, machine_fingerprint, server_args, stripped_env, server_log)",
 "replays": ["e8b5dfe12d37f02b:p5-erase:0:replay-1"],
 "turns": [
  {"index": 0, "...": "T1 turn fields", "cache_n": 0, "cache_n_expected": 0, "prompt_n": 7,
   "context_shifts": [], "expected": [], "exercised": [], "replayed": false, "not_exercised": false,
   "state_events": [{"event": "server_start", "pid": 4101, "server_log": "logs/e8b5….p5-erase.0.log"}]},
  {"index": 1, "...": "…", "cache_n": 14, "cache_n_expected": 14, "prompt_n": 8,
   "context_shifts": [], "expected": ["restore"], "exercised": ["prompt_cache", "restore"],
   "replayed": true, "not_exercised": false,
   "state_events": [
     {"event": "save", "filename": "e8b5….p5-erase.0.slot", "n_saved": 14, "n_written": 317240, "sha256": "<64 hex>"},
     {"event": "erase", "n_erased": 14},
     {"event": "restore", "accepted": true, "n_restored": 14, "n_read": 317240}]}],
 "error": null}
```

**Events**
- `corrupt`: `{"event": "corrupt", "filename": …, "changes": [{"offset": <absolute>, "old": int, "new": int}], "sha256_before": …, "sha256_after": …}`.
- Rejected restore: `{"event": "restore", "accepted": false, "http_status": 400, "message": "Unable to restore slot: …"}`.
  A restore counts as rejected **only** when the reply is HTTP 400 and its JSON
  `error.message` starts with `Unable to restore slot:`. Any other failure, including a 400
  "Invalid filename", is an error record. A rejected restore is data, not an error, and the
  case goes on. `RequestFailed` gains `status` and `body` so the runner can tell these apart.
- A restart is `{"event": "restart", "old_pid": …}` followed by a new `server_start` with its
  own log file, `logs/<stem>.restart-N.log`.
- A server crash during restore stays an error record (`EngineCrashed` plus the log tail),
  which is the third possible outcome.
- `context_shifts`: one `{n_keep, n_left, n_discard}` per log line for this turn's task.

**`pending_events`** (item 5): every error record stores the state events gathered since the
last completed turn. Otherwise a crash during restore would lose its save, corrupt and restore
evidence. Non-error records do not have the key.

```json
{"status": "error", "turns": ["<turn 0>"],
 "pending_events": [{"event": "save", "…": "…"}, {"event": "corrupt", "…": "…"}],
 "error": {"type": "EngineCrashed", "message": "llama-server exited with code 134 during /slots/0?action=restore",
           "turn_index": 0, "exit_code": 134, "log_tail": "…", "response_body": null}}
```

**`cache_n_expected`** (item 6) is stored on every stateful turn:

| Before this turn | `cache_n_expected` |
|---|---|
| turn 0, a `restart`, an `erase`, or a rejected restore | 0 |
| an accepted restore | `n_restored` of the last accepted restore |
| otherwise | previous turn's `len(prompt) + len(generated) − 1` |

When the server's `cache_prompt` is false it is always 0. When several state events come
before a turn, the last one that changes the slot decides. A mismatch is a finding: it is
listed in the report and never makes an error record.

Replay record, one per replayed turn, written right after its stateful record:

```json
{"schema": 2, "kind": "replay", "key": "e8b5dfe12d37f02b:p5-erase:0:replay-1",
 "replay_of": {"key": "e8b5dfe12d37f02b:p5-erase:0", "turn_index": 1},
 "status": "ok", "config_id": "e8b5dfe12d37f02b", "case_id": "p5-erase", "repeat": 0,
 "server_args": ["…", "--no-cache-prompt", "…"], "server_log": "logs/e8b5….p5-erase.0.replay-1.log",
 "turns": [{"index": 1, "prompt_token_ids": "<copied from the stateful turn>",
            "request": "<the stateful request with cache_prompt false>", "...": "reply fields",
            "cache_n": 0, "context_shifts": [], "state_events": [{"event": "server_start", "pid": 4188}]}],
 "error": null}
```
- `status: "skipped"` with a `reason` when the stateful turn never completed. The plan stays
  fixed, so every key gets a record.
- The replay server is `dataclasses.replace(server, cache_prompt=False)`. Everything else is
  the same, including `context_shift`.

**How existing T1 configs stay valid:** they load unchanged, their config IDs, digests and
plans are unchanged, and the report still reads schema 1 runs (`runs/cpu-a`, `runs/cuda-a`).
New fields are read with defaults: `kind` defaults to `stateful`, and `cache_n` is absent.

## 5. Step sequences

All configs use TinyLlama Q4_K_M, `parallel 1`, `cache_ram 0`, `cache_reuse 0`,
`ctx_checkpoints 0`, `repeats = 1`, `id_slot 0`, `n_probs 10`, and `run.n_predict = 64`.

**Turn 0 has `n_predict = 8` in every P1 and P5 case** (item 2), and later turns keep 64.
Turn 0 is never replayed. If it diverged across configurations, every later turn's prompt
IDs would differ and the cross-config pairs would be lost, so it is kept short.

| Probe | Config file | Server | Cases |
|---|---|---|---|
| P1 multi-turn cache | `t3-p1-<b>.toml` | `cache_prompt true`, ctx 2048, FA axis `["off","on"]`, f16/f16 | `p1-chat`: complete(8) → complete `expect=[prompt_cache]` → complete `expect=[prompt_cache]`; `p1-story`: same pattern on plain prose |
| P3 FA off/on | same file | FA axis above | P1 cases under both FA values, paired by the cross-config section |
| P5 save/erase/restart/restore | `t3-p1-<b>.toml` | as P1 | `p5-erase`: complete(8) → save → erase → restore → complete `expect=[restore]`; `p5-restart`: complete(8) → save → restart → restore → complete `expect=[restore]` |
| Slot faults | same file | as P1 | `p5-fault-header`: complete(8) → save → corrupt `offset=0` → erase → restore → complete; `p5-fault-payload`: same with `offset=-1`; `p5-fault-partial`: see below. No `expect` on any fault case. |
| P4 KV type | `t3-p4-<b>.toml` | FA `"on"`, `cache_type_k = cache_type_v = ["f16","q8_0"]` (4 configs, approved) | P1 cases and `p5-restart` (item 8: save and restore with quantized KV) |
| P2 growth | `t3-p2-<b>.toml` | `cache_prompt true`, `context_shift true`, ctx 512, batch 128, ubatch 32, FA `"off"`, `cache_type_k = ["f16","q8_0"]`, `cache_type_v = "f16"` | `p2-growth` |

- `<b>` is `cpu` or `cuda`. The pairs differ only in backend, device and gpu_layers, and a
  unit test checks that.

**`p5-fault-partial`** (item 3): complete (`n_predict = 1`) → save → corrupt → erase → restore
→ complete.
- With `n_predict = 1`, the generated token is never decoded, so the KV holds the prompt only
  and `n_saved` equals the prompt length n.
- The last layer's V section is type (4) + row size (8) + 512·n bytes with FA on, or
  type (4) + element size (4) + GQA width (4) + 256 × n × 2 bytes with FA off. No appendix
  follows. Either way the low byte of that V type field is at **−(512·n + 12)**.
- n is a constant, read once with `/tokenize` and fixed in the config:
  `offset = -(512 * n + 12)`, `xor = 255`. The record keeps the absolute offset, old and new.
- The restore copies all K and V layers 0–20 into the cache before it checks layer 21's V type
  (`src/llama-kv-cache.cpp:2911-2947`). It then fails and calls `state_clear`. This is the
  path of historical regression #27068. The number comes from Abhiram's review; I have not
  opened it, and T2's catalogue should confirm it.
- The engine test asserts `old == 1` (`GGML_TYPE_F16`), which proves the offset hit the type
  field, and that the restore event has `accepted: false`. The following turn is reported as
  found.

**P2 sizing** (item 7):
- Passages are fixed with the real `/tokenize` while the config is written. The second turn's
  new tokens are more than 128, so `prompt_n > batch_size`. The last prompt is **440–480
  tokens**, and it then generates **200**.
- With `n_ctx = 512`, the shift comes when the slot holds 511 tokens, about 30–70 generated
  tokens in. That makes an early EOS less likely to prevent it. No `ignore_eos` (section 3).
- The q8_0 K configuration runs K-shift on the quantized path (`src/llama-kv-cache.cpp:2270`).
  V stays f16, so FA can stay off. If the engine refuses q8_0 K with FA off, that is recorded
  as found, and the plan comes back to you.

## 6. Proof that state was exercised (`src/sbv/evidence.py`)

Read from the reply, plus the process log from its start offset after the process stops:

| Mechanism | Rule |
|---|---|
| `prompt_cache` | `cache_n > 0` **and** `cache_n == cache_n_expected` |
| `batch_split` | `timings.prompt_n > server.batch_size` (`sc:4442`, `sc:5114`) |
| `context_shift` | reply `truncated` is true with `context_shift` on, **and** at least one `slot context shift` line for this turn's task |
| `restore` | an accepted `restore` event with `n_restored > 0` since the previous turn, **and** `cache_n > 0` **and** `cache_n == cache_n_expected` |
| `restore_rejected` | a `restore` event with `accepted: false` since the previous turn (the rule in section 4) |

- The k-th `new prompt … task.n_tokens = N` line in a process is the k-th completion. sbv
  checks that `N == len(prompt_token_ids)`, and gets the task id from that line to match the
  shift lines.
- `not_exercised` is true for a replayed turn when an expected mechanism is missing, or when
  nothing at all was observed. With `restore_rejected`, a turn after a rejected restore is no
  longer wrongly marked `not_exercised`.
- `tokens_cached` is never used.
- The real shift-line format is copied from an actual CPU run into the test fixture before the
  parser is written (commit 7). It is not invented.

## 7. Resume

- A stateful record is still written only after its whole case is done. A kill in the middle
  of a case reruns it from step 1. `save` rewrites the slot file before any `corrupt`, so a
  fault is never applied twice to one file.
- Each process's log is read from that attempt's start offset, so a killed attempt's lines are
  not counted. `Server` exposes `log_offset`.
- Replay keys come after their stateful key in the plan. Each is resumed on its own, and its
  prompt is read from the stored stateful record.
- Manifest checks are unchanged. The plan now includes replay keys, so a changed case is
  refused on resume.

## 8. Report

**From commit 5 (item 9):**
- Every grouping in `report.py` takes `kind` into account. `_repeat_lines` compares stateful
  records only, so a replay is never counted as a repeat.
- `_by_position` keys on `(position, case, repeat, kind, replayed turn index)`, so a replay
  never overwrites its stateful record.
- Schema 1 records are treated as `stateful`.

**From commit 8:**
- **Stateful vs replay.** For each pair: the first divergent index, both token ids, and the
  top-1 − top-2 logprob margin on each side (`unknown` where null). Also: identical pairs
  counted, the `not_exercised` count, the skipped count, a P2 shift mismatch between the
  stateful and replay logs, and every `cache_n` ≠ `cache_n_expected` listed as a finding.
- **Cross-config (item 1).** Within one run, every configuration is paired with the run's
  first configuration by case and repeat, for stateful records only. For each pairing it
  prints:
  - which `server` fields differ;
  - how many turns were comparable, with the first divergence and margins as above;
  - how many turns were skipped because their prompt ids differ.
- **`--compare`** across runs also pairs replay records.

## 9. Tests first (red, then green, in every commit)

- `tests/unit/test_cases.py`:
  - `turns` desugars to steps, and the T1 files give the same `Case` values;
  - every rule in section 3 has a rejection test naming the value;
  - replayed-turn indexes for each step pattern.
- `tests/unit/test_client.py`: `cache_n`/`prompt_n` are parsed, and missing `timings` is a
  `MalformedResponse`; the request has `n_keep`/`n_discard`; `RequestFailed.status` and
  `body` are set.
- `tests/unit/test_runner.py`:
  - continuation IDs are prompt + generated + new, without BOS;
  - save, erase and restore events; restart gives a new pid and its own log;
  - a 400 `Unable to restore slot: …` is recorded as rejected and the case goes on; a 400
    `Invalid filename` and a crash during restore are both error records;
  - **an error record keeps `pending_events`**: a crash during restore still has its save,
    corrupt and restore-attempt events;
  - `cache_n_expected` for each row of its table;
  - replay records: same prompt IDs, `--no-cache-prompt`, one process each; `skipped` after a
    stateful error;
  - resume after a kill between a stateful record and its replays;
  - the T1 work plan is unchanged.
- `tests/unit/test_slotfile.py`: positive and negative offsets; old and new values; hashes;
  an offset outside the file gives `ProbeError`.
- `tests/unit/test_evidence.py`, using log fixtures copied from real runs:
  - task mapping, the shift lines, and each mechanism rule, including `restore_rejected` and
    the `cache_n != cache_n_expected` cases;
  - `not_exercised`;
  - a turn after a shift gives `ProbeError`.
- `tests/unit/test_report.py`:
  - from commit 5: replays are not repeats, and `_by_position` keeps the stateful record and
    its replay apart;
  - from commit 8: each stateful/replay pair (first divergent index, both IDs, margins, or
    `unknown`); not_exercised, skipped and `cache_n` mismatch lines; schema 1 runs are still
    summarised;
  - cross-config: the differing server fields, the comparable count, and the
    prompt-ids-differ skip count;
  - `--compare` pairs replay records.
- `tests/fake_llama_server.py`:
  - keeps a slot token list, so `cache_n` is the common prefix when `cache_prompt` is on;
  - writes and reads slot files, rejecting a bad magic with a 400 `Unable to restore slot: …`;
  - a marker causes a 400 `Invalid filename`;
  - prints `new prompt` and shift lines in the real format, with a marker to trigger a shift.
- `tests/engine/test_t3_engine.py` (`-m engine`, CPU):
  - every probe has a turn with its mechanism;
  - the P2 replay's shift numbers match the stateful turn's;
  - `p5-fault-partial` has `old == 1` and `accepted: false`;
  - a kill in the middle of a case, then resume, gives a complete run.

  Divergences are printed, never asserted.

## 10. Commits (each pushed, with the full check and CI green)

1. `docs: add T3 plan` — `docs/tasks/T3-plan.md`, this plan with the source citations.
2. `feat: parse case steps alongside one-turn cases` — new `src/sbv/cases.py` (keeps `config.py` under 400 lines); KV/FA check in `config.py`.
3. `feat: read prompt timings and send n_keep and n_discard` — `client.py` (`timings`, `RequestFailed.status/body`), fake server.
4. `feat: run cases as steps with token-id continuation` — new `src/sbv/steps.py`; `runner.py` dispatch; `server.py` `log_offset`; `records.py` error union, `pending_events`; `cache_n_expected`.
5. `feat: replay each stateful turn in a fresh server` — `store.work_plan` replay keys; replay execution in `runner.py`; **`report.py` handles `kind`** (item 9).

**Review checkpoint.** I stop here, push, and show you:
- the diff summary;
- one fake-server P5 record and its replay record;
- one real CPU P1 smoke run (`cache_n == cache_n_expected` > 0 on turns 1–2, and its
  replays).

I wait for your go-ahead before commit 6.

6. `feat: corrupt chosen bytes of a saved slot file` — `src/sbv/slotfile.py`.
7. `feat: record evidence that each turn exercised its state` — `src/sbv/evidence.py`, with `restore_rejected`; real log lines captured first.
8. `feat: pair stateful turns with replays and configs in sbv report` — `report.py`: the stateful-vs-replay and cross-config sections.
9. `feat: add T3 probe configs for CPU and CUDA` — the six `configs/t3-*.toml` files (P2 and `p5-fault-partial` sized with the real `/tokenize`), `test_example_configs.py`, engine tests.
10. `docs: record T3 acceptance` — `SESSION-LOG.md`, `TODO.md`, `ARCHITECTURE.md`, and the PR body with pasted output.

No AI-attribution trailers.

## 11. Acceptance criteria → proving command

In the loops below, `p` ranges over `p1 p2 p4` and `b` over `cpu cuda`. Kill tests signal
`.venv/bin/sbv`, not `uv`.

| Criterion | Command |
|---|---|
| CI green; T1 gives the same tokens as before | `gh pr checks`; `uv run sbv run configs/t1-cpu.toml --out runs/t1-cpu-t3 && uv run sbv report runs/cpu-a --compare runs/t1-cpu-t3` (expect `identical 1776/1776`, as found before); the same for CUDA against `runs/cuda-a` (1840/1840) |
| P1–P5 on CPU and CUDA | `for p in p1 p2 p4; do for b in cpu cuda; do uv run sbv run configs/t3-$p-$b.toml --out runs/t3-$p-$b-a; done; done` |
| Every probe has an exercised turn | `uv run sbv report runs/t3-<p>-<b>-a`: per-mechanism exercised counts, `not_exercised: 0` on the expected turns, and `cache_n` mismatches listed; `uv run pytest -m engine tests/engine/test_t3_engine.py` |
| Each probe run twice and compared | a second run into `…-b`, then `uv run sbv report runs/t3-<p>-<b>-a --compare runs/t3-<p>-<b>-b`; plus the cross-config section of each run (FA off/on, the K/V types) |
| Stateful vs replay reported as found | the stateful-vs-replay section of `sbv report` (first divergence, margins), pasted into the PR with no claim about cause |
| Kill mid multi-turn case, resume, complete | `.venv/bin/sbv run configs/t3-p1-cpu.toml --out runs/t3-kill &`; wait for `runs/t3-kill/slots/*.slot`; `kill -9` that pid; `pgrep llama-server` shows none; rerun; `sbv report runs/t3-kill` shows `records: N/N` and no torn line; plus the engine test |
| A corrupted slot file restored, response recorded | `sbv report runs/t3-p1-cpu-a` lists the `corrupt` change (offset, old, new) and the `restore` result for `p5-fault-header`, `p5-fault-payload` and `p5-fault-partial`; the engine test asserts `old == 1` and `accepted: false` for `p5-fault-partial` |

Then the full check from AGENTS.md: `uv run ruff format --check . && uv run ruff check . && uv run mypy && uv run pytest && shellcheck scripts/*.sh`.

