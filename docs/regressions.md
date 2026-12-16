# Historical llama.cpp Stateful Regressions

Catalogue of 12 documented, state-dependent `llama.cpp` regressions across all 6 target state categories (`KV-cache reuse across turns`, `Slot save/restore`, `Context shift / context growth thresholds`, `Prompt / prefix cache`, `Parallel slots`, and `Flash attention`). Every candidate requires accumulated state across turns, slot operations, context shifts, or concurrent/multi-sequence execution—bugs visible on the first prompt of a fresh server are excluded.

All GitHub issues (`gh issue view`), PRs (`gh pr view`), fixing 40-character hashes, and buggy parent 40-character hashes (`git -C engines/llama.cpp show --stat`) were verified directly against `ggml-org/llama.cpp` and `engines/llama.cpp`. PRs without a linked GitHub issue are marked `none linked`; `unverified` is reserved for fields that could not be checked.

---

## Summary Table

| # | State Category | Issue | Fixing PR | Fixing Commit (12c) | Buggy Commit (12c) | Failure Mode | Reachable through `llama-server` | Confidence | Runnable Here (CPU / 6 GB VRAM, <= 1.5B) |
|---|---|---|---|---|---|---|---|---|---|
| 1 | KV-cache reuse across turns | `none linked` | [#30666](https://github.com/ggml-org/llama.cpp/pull/30666) | `f174553e1621` | `7951f601e894` | Wrong output / logprobs | yes | confirmed by maintainers | Yes (CPU / 6 GB VRAM) |
| 2 | KV-cache reuse / Parallel slots | [#32258](https://github.com/ggml-org/llama.cpp/issues/32258) | [#32309](https://github.com/ggml-org/llama.cpp/pull/32309) | `ce94c097bc2e` | `a1973da63751` | Error / halt (`failed to find a memory slot`) | yes | confirmed by maintainers | Yes (CPU / 6 GB VRAM) |
| 3 | Slot save/restore | [#27068](https://github.com/ggml-org/llama.cpp/issues/27068) | [#27530](https://github.com/ggml-org/llama.cpp/pull/27530) | `08618ff8e735` | `a1de614ba37d` | Corrupted / empty output | yes | confirmed by maintainers | Yes (CPU / 6 GB VRAM) |
| 4 | Slot save/restore | `none linked` | [#30541](https://github.com/ggml-org/llama.cpp/pull/30541) | `e56f006ed6b4` | `3de52ac38818` | Wrong output or crash | no | confirmed by maintainers | Not reachable through `llama-server` |
| 5 | Slot save/restore | `none linked` | [#28498](https://github.com/ggml-org/llama.cpp/pull/28498) | `210791069bf5` | `e5983d67043b` | Wrong / misaligned KV | yes | confirmed by maintainers | Yes (CPU / 6 GB VRAM) |
| 6 | Context shift | `none linked` | [#14742](https://github.com/ggml-org/llama.cpp/pull/14742) | `d6fb3f6b49b2` | `01612b74090d` | Wrong RoPE / output | yes | confirmed by maintainers | Yes (CPU / 6 GB VRAM) |
| 7 | Context shift | `none linked` | [#31683](https://github.com/ggml-org/llama.cpp/pull/31683) | `6023692b1e13` | `b1c902f026d3` | Wrong RoPE / output | yes | confirmed by maintainers | Yes (CPU / 6 GB VRAM) |
| 8 | Context shift | [#16983](https://github.com/ggml-org/llama.cpp/issues/16983) | [#17000](https://github.com/ggml-org/llama.cpp/pull/17000) | `66d8eccd42b5` | `afd353246d6e` | Server error (`context shift is disabled`) | yes | confirmed by maintainers | Yes (CPU / 6 GB VRAM) |
| 9 | Prompt / prefix cache | [#30129](https://github.com/ggml-org/llama.cpp/issues/30129) | [#32434](https://github.com/ggml-org/llama.cpp/pull/32434) | `52975342ff6b` | `3574df84b776` | Wrong / LoRA-contaminated output | yes | confirmed by maintainers | Yes (CPU / 6 GB VRAM) |
| 10 | Parallel slots | `none linked` | [#30295](https://github.com/ggml-org/llama.cpp/pull/30295) | `23b0202a189c` | `69f201a2051e` | Wrong context mid-generation | yes | confirmed by maintainers | Yes (CPU / 6 GB VRAM) |
| 11 | Flash attention | `none linked` | [#34597](https://github.com/ggml-org/llama.cpp/pull/34597) | `499cfcc9dbe3` | `adcc42b26b42` | Wrong output or illegal memory access | no | confirmed by maintainers | Not reachable through `llama-server` (repro via `test-backend-ops` on 6 GB VRAM CUDA) |
| 12 | Flash attention / Graph optimizer | [#27805](https://github.com/ggml-org/llama.cpp/issues/27805) | [#27812](https://github.com/ggml-org/llama.cpp/pull/27812) | `b387ddfd84b4` | `a43c3986b442` | Wrong / non-deterministic tokens | yes | confirmed by maintainers | Not runnable here (reported on 27B) |

---

## Detailed Candidate Entries

### Candidate #1 — SWA checkpoint restored from an unrelated earlier prompt

- **Issue link:** `none linked` (no standalone issue linked in PR #30666)
- **Fixing PR link:** https://github.com/ggml-org/llama.cpp/pull/30666
- **Fixing commit:** `f174553e1621c6a22a64e7bfcbb58d3a5c49e6fb`
- **Buggy commit:** `7951f601e89494f2ed12dbd4eb52e254b8401197` (parent of fix)
- **Kind of state:** KV-cache reuse across turns (SWA context checkpoints)
- **Symptom:** In `llama-server`, checkpoint invalidation only checked `cur.pos_max > pos_next` without checking `cur.n_tokens > n_prefix`. When a slot handles an unrelated prompt and later returns to a prefix from an earlier prompt, an SWA checkpoint captured during the unrelated prompt satisfies `pos_max <= pos_next` and gets restored, altering next-token top probabilities and generated tokens.
- **Backend, model, and flags:** CPU (or CUDA/Vulkan), `<= 1.5B` SWA model (upstream test uses `tinygemma3`), `llama-server -np 1 --cache-ram 0 --temp 0.0` (with explicit SBV server flags: `--flash-attn on|off --parallel 1 --fit off --no-kv-unified --cache-ram 0 --cache-prompt --ctx-checkpoints 8 --ctx-size 2048 --gpu-layers 0`).
- **Steps to reproduce:**
  1. Record baseline greedy logprobs (`n_probs: 5, cache_prompt: false`) for tokens `P[:2]`.
  2. Send a 5-token unrelated prompt `U[:5]` with `cache_prompt: true` (stores an SWA checkpoint at `pos=1`).
  3. Send `P[:1]` with `cache_prompt: true`.
  4. Send `P[:2]` with `cache_prompt: true` and compare top token IDs and logprobs against step 1.
- **Reachable through llama-server:** `yes` — fix directly modifies `tools/server/server-context.cpp` (`POST /completion` with `cache_prompt: true` and SWA context checkpoints).
- **Confidence:** `confirmed by maintainers` (merged PR #30666 includes regression test `test_completion_checkpoint_after_unrelated_prompt` demonstrating failure before fix and pass after).
- **Runnability:** Runnable here on CPU or 6 GB VRAM with a `<= 1.5B` SWA model (e.g., Gemma-3 1B / `tinygemma3`).

---

### Candidate #2 — Shared SWA cells never recycled under unified KV + parallel slots

- **Issue link:** https://github.com/ggml-org/llama.cpp/issues/32258
- **Fixing PR link:** https://github.com/ggml-org/llama.cpp/pull/32309
- **Fixing commit:** `ce94c097bc2e6d8023728ce9f85de8247264d8b7`
- **Buggy commit:** `a1973da637517382188ae271a268cc987bc95ed0` (parent of fix)
- **Kind of state:** KV-cache reuse / Parallel slots (unified iSWA cell ownership)
- **Symptom:** Under `--kv-unified` with parallel sequences on an SWA model, cells copied across sequences (`llama_memory_seq_cp` for a shared prompt prefix) are owned by multiple sequences. `find_slot` only recycled SWA-masked cells with a single owner, leaving shared cells pinned permanently until total sequence tokens exceed iSWA padding and decode halts with `failed to find a memory slot`. (Error/halt-only #1 of max 2.)
- **Backend, model, and flags:** CPU, HIP, or Vulkan; `<= 1.5B` SWA model (issue #32258 reproduced with Gemma-4 E2B/E4B/31B; mechanism applies to any iSWA model); `-kvu -np 8 -fa 1 -c 16384`.
- **Steps to reproduce:**
  1. Start server with an SWA model, `-kvu`, and multiple slots (`-np 8`).
  2. Send parallel requests sharing a common prefix (`llama_memory_seq_cp`) and continue decoding past `n_swa + n_ubatch` tokens across slots.
  3. Observe decode aborting with `failed to find a memory slot`.
- **Reachable through llama-server:** `yes` — verified at `a1973da63751` that `tools/server/server-context.cpp` (`mem.seq_cp(id, other.id, -1, -1)`) invokes `llama_kv_cache::seq_cp` for shared-prompt slots under `--kv-unified`, triggering `find_slot` in `src/llama-kv-cache.cpp`.
- **Confidence:** `confirmed by maintainers` (merged PR #32309 closes #32258 and adds unit regression tests in `tests/test-kv-cache.cpp`).
- **Runnability:** Runnable here on CPU or 6 GB VRAM with a `<= 1.5B` SWA model (Gemma-4 E2B/31B listed in #32258 are > 1.5B, so use a <= 1.5B SWA model).

---

### Candidate #3 — Failed slot restore leaves corrupted K/V data breaking subsequent inference

- **Issue link:** https://github.com/ggml-org/llama.cpp/issues/27068
- **Fixing PR link:** https://github.com/ggml-org/llama.cpp/pull/27530
- **Fixing commit:** `08618ff8e735141d8e4e5be28e6d6af170e4757b`
- **Buggy commit:** `a1de614ba37d0ee4028c82d71cbcfb47bf1c6938` (parent of fix)
- **Kind of state:** Slot save/restore
- **Symptom:** When `POST /slots/{id}?action=restore` reads a corrupted/truncated slot file and fails validation mid-restore, sequence metadata is removed while partially written K/V or recurrent-state tensor data (and pending deferred writes) remain in cache. Subsequent requests on the server produce empty or corrupted completions even after erasing the slot, until `llama-server` is restarted.
- **Backend, model, and flags:** CPU or CUDA, `<= 1.5B` model (issue #27068 used Gemma 3 4B / Qwen3.5 2B; mechanism is model-agnostic), `llama-server --slot-save-path <dir> -np 1 -c 4096 -fa on`.
- **Steps to reproduce:**
  1. Start `llama-server` with `--slot-save-path`.
  2. Send a ~2k-token prompt with `cache_prompt: true` and save slot 0 via `POST /slots/0?action=save`.
  3. Corrupt bytes mid-file in the saved `.bin` snapshot and call `POST /slots/0?action=restore` (returns error).
  4. Send a fresh completion request (`cache_prompt: false`, `temperature: 0`) and observe empty/corrupted output persisting even after `action=erase`.
- **Reachable through llama-server:** `yes` — `POST /slots/0?action=restore` in `tools/server/server-context.cpp` calls `llama_state_seq_load_file`.
- **Confidence:** `confirmed by maintainers` (merged PR #27530 explicitly closes #27068).
- **Runnability:** Runnable here on CPU or 6 GB VRAM with any `<= 1.5B` model.

---

### Candidate #4 — `ON_DEVICE` sequence state save/restore truncates quantized KV caches

- **Issue link:** `none linked` (no standalone issue linked in PR #30541)
- **Fixing PR link:** https://github.com/ggml-org/llama.cpp/pull/30541
- **Fixing commit:** `e56f006ed6b416ae8b7ccb5243b204743f09df1e`
- **Buggy commit:** `3de52ac38818978d6da8f386eda43a856e53714a` (parent of fix)
- **Kind of state:** Slot save/restore (`LLAMA_STATE_SEQ_FLAGS_ON_DEVICE` with quantized KV)
- **Symptom:** For `LLAMA_STATE_SEQ_FLAGS_ON_DEVICE` state save/restore/copy paths with quantized KV types (`q8_0` or `q4_0`), the element count passed to backend copy helpers was computed as `size / ggml_element_size()`—which equals the number of quant blocks rather than elements (`blck_size` factor missing). Only a small fraction of each KV range was copied, corrupting restored state and subsequent output (or crashing).
- **Backend, model, and flags:** CUDA (6 GB VRAM), `<= 1.5B` model with `--cache-type-k q8_0 --cache-type-v q8_0` (or `q4_0`) and direct C API calls using `LLAMA_STATE_SEQ_FLAGS_ON_DEVICE`.
- **Steps to reproduce:**
  1. Using the `llama.cpp` C API (`llama_state_seq_get_data_ext` / `llama_state_seq_set_data_ext`), load a `<= 1.5B` model on CUDA with `type_k = q8_0`, `type_v = q8_0` and pass `LLAMA_STATE_SEQ_FLAGS_ON_DEVICE`.
  2. Prefill prompt `P`, save sequence state to device buffer, clear sequence, and restore.
  3. Generate greedy tokens and compare against an un-restored run; output diverges or crashes.
- **Reachable through llama-server:** `no` — verified at `3de52ac38818` that nothing in `tools/server/` or `common/` passes `LLAMA_STATE_SEQ_FLAGS_ON_DEVICE`; all server callers in `tools/server/server-context.cpp` and `server-task.cpp` pass `LLAMA_STATE_SEQ_FLAGS_NONE`, `LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY`, or `0`.
- **Confidence:** `confirmed by maintainers` (merged PR #30541 commit message documents the exact truncation math and failure).
- **Runnability:** Not reachable through `llama-server` (requires direct C API usage with `LLAMA_STATE_SEQ_FLAGS_ON_DEVICE`; cannot be triggered via `sbv` HTTP driving).

---

### Candidate #5 — Restoring KV cache with mismatched rotation metadata goes undetected

- **Issue link:** `none linked` (no standalone issue linked in PR #28498)
- **Fixing PR link:** https://github.com/ggml-org/llama.cpp/pull/28498
- **Fixing commit:** `210791069bf5460bef3c09b982ee6f0aa9967404`
- **Buggy commit:** `e5983d67043bf989e1d28e037951da559119f479` (parent of fix)
- **Kind of state:** Slot save/restore (KV rotation metadata)
- **Symptom:** `llama_kv_cache` state serialization recorded only a boolean indicating whether rotation was used (`attn_rot_k`/`attn_rot_v`), omitting the rotation matrix size (`n_rot_k`/`n_rot_v`). Loading a saved slot/sequence state into a context with a mismatched rotation configuration succeeded silently instead of rejecting, causing attention over misaligned rotated KV entries.
- **Backend, model, and flags:** CPU or CUDA, `<= 1.5B` model with `--slot-save-path <dir>` and quantized KV (`-ctk q8_0 -ctv q8_0`) across mismatched rotation settings (e.g., `LLAMA_ATTN_ROT_DISABLE=0` vs `1` or mismatched rotation matrix dimensions).
- **Steps to reproduce:**
  1. Start `llama-server` with `--slot-save-path`, `-ctk q8_0 -ctv q8_0`, prefill a prompt, and save slot 0 via `POST /slots/0?action=save`.
  2. Restart `llama-server` with a mismatched rotation configuration (e.g., `LLAMA_ATTN_ROT_DISABLE=1` or incompatible rotation size) and restore via `POST /slots/0?action=restore`.
  3. Observe silent acceptance instead of mismatch rejection and corrupted continuation logits.
- **Reachable through llama-server:** `yes` — verified at `e5983d67043b` that `tools/server/server-context.cpp` calls `llama_state_seq_save_file` (`POST /slots/{id}?action=save`) and `llama_state_seq_load_file` (`POST /slots/{id}?action=restore`), reaching `llama_kv_cache::state_write_data` / `state_read_data` in `src/llama-kv-cache.cpp`.
- **Confidence:** `confirmed by maintainers` (merged PR #28498 adds explicit save/load rotation tests in `tests/test-save-load-state.cpp`).
- **Runnability:** Runnable here on CPU or 6 GB VRAM with `<= 1.5B` model.

---

### Candidate #6 — Multi-stream K-shift overwrites stream 0 and leaves streams > 1 unshifted

- **Issue link:** `none linked` (follow-up to `#14363`, no separate issue)
- **Fixing PR link:** https://github.com/ggml-org/llama.cpp/pull/14742
- **Fixing commit:** `d6fb3f6b49b27ef1c04cf5128e041f7e7dc03af`
- **Buggy commit:** `01612b74090df592663cfa01f661c9628f403b59` (parent of fix)
- **Kind of state:** Context shift (multi-stream KV K-shift)
- **Symptom:** In `llama_kv_cache_unified::set_input_k_shift`, the loop over streams `s` wrote `data[i]` instead of `data[s*cells.size() + i]`. Whenever context shifting occurs with multiple streams (`n_stream = n_seq_max`), stream `s > 0` overwrote stream 0's shift array and left stream `s > 0`'s own K-shift slots zeroed, corrupting RoPE key positions and generated text after context shift.
- **Backend, model, and flags:** CPU or CUDA, `<= 1.5B` model; verified at `01612b74090d` (`tools/server/server.cpp`, `common/arg.cpp`, `src/llama-context.cpp`): there is no `--no-kv-unified` flag, `src/llama-context.cpp` forces `kv_unified = true` unless `LLAMA_SET_ROWS=1` is set in the environment (and `--kv-unified` is omitted), and context shift is enabled by default (`params.ctx_shift = true`; only `--no-context-shift` exists). Run `LLAMA_SET_ROWS=1 llama-server -np 2 -c 512`.
- **Steps to reproduce:**
  1. Start server with `LLAMA_SET_ROWS=1` in the environment, `-np 2`, `-c 512`, and omit `--kv-unified` and `--no-context-shift` so multi-stream KV (`n_stream = 2`) and context shift are active.
  2. Fill slot 1 (`id_slot: 1`) past `n_ctx` while slot 0 (`id_slot: 0`) also holds active context so context shift triggers on stream 1.
  3. Continue greedy generation on both slots; shifted tokens diverge from clean re-prefill due to unshifted/overwritten K-shift offsets.
- **Reachable through llama-server:** `yes` — verified at `01612b74090d` that `tools/server/server.cpp` invokes context shift by default (`ctx_shift = true`) and `src/llama-context.cpp` uses `n_stream = n_seq_max` when `LLAMA_SET_ROWS=1` is set without `--kv-unified`.
- **Confidence:** `confirmed by maintainers` (merged PR #14742 is a direct 1-line fix by Georgi Gerganov).
- **Runnability:** Runnable here on CPU or 6 GB VRAM with any `<= 1.5B` model.

---

### Candidate #7 — Generic `build_rope` corrupts KV shifting on non-standard RoPE models

- **Issue link:** `none linked` (references `#31693`, no separate issue)
- **Fixing PR link:** https://github.com/ggml-org/llama.cpp/pull/31683
- **Fixing commit:** `6023692b1e13a6d4ee6b93f989c4713e474e6165`
- **Buggy commit:** `b1c902f026d32535b5e8eae55e5e47b379e57672` (parent of fix)
- **Kind of state:** Context shift (RoPE parameter mismatch during KV shift)
- **Symptom:** `llama_kv_cache::build_rope_shift` used generic global RoPE settings rather than per-model `build_rope` logic, causing models with custom RoPE layouts (e.g., per-layer RoPE, `k_norm` before RoPE, `n_offs > 0`, M-RoPE, YaRN/indexer RoPE) to apply incorrect rotations when KV cells shift past `n_ctx`.
- **Backend, model, and flags:** CPU or CUDA, `<= 1.5B` affected model, `llama-server --context-shift --ctx-size 512` (or `test-llama-archs --kv-shift`).
- **Steps to reproduce:**
  1. Run a model with custom per-layer/offset/`k_norm` RoPE configuration in `llama-server --context-shift -c 512` past `n_ctx` (or run `test-llama-archs --kv-shift`).
  2. Compare post-shift logits/tokens against a fresh prefill of the retained context window; outputs diverge after the shift threshold.
- **Reachable through llama-server:** `yes` — verified at `b1c902f026d3` that `tools/server/server-context.cpp` calls `slot.mem.seq_add(...)` during `--context-shift`, which invokes `llama_kv_cache::build_rope_shift` in `src/llama-kv-cache.cpp`.
- **Confidence:** `confirmed by maintainers` (merged PR #31683 adds `--kv-shift` CI tests in `.github/workflows/models-check.yml`).
- **Runnability:** Runnable here on CPU or 6 GB VRAM with a `<= 1.5B` model (or `test-llama-archs --kv-shift`).

---

### Candidate #8 — Context shift check fires outside generation, breaking new conversations after full context

- **Issue link:** https://github.com/ggml-org/llama.cpp/issues/16983
- **Fixing PR link:** https://github.com/ggml-org/llama.cpp/pull/17000
- **Fixing commit:** `66d8eccd42b5b5b2179c60a6d41376d3917f3b40`
- **Buggy commit:** `afd353246d6e91ba3a3c86d4f5b0ae176e54e801` (parent of fix)
- **Kind of state:** Context shift / context growth threshold (error/refusal #2 of max 2)
- **Symptom:** In `tools/server/server.cpp`, the context-shift guard ran during slot start/prompt processing rather than only while generating. Once an earlier conversation filled `n_ctx`, switching to a new conversation errored out with `"context shift is disabled"`.
- **Backend, model, and flags:** CPU (or CUDA), `<= 1.5B` model, `llama-server -c 512 -np 1 --no-context-shift`.
- **Steps to reproduce:**
  1. Start `llama-server` with a small context (`-c 512`, `--no-context-shift`).
  2. Chat in conversation 1 until the context fills (`n_past >= n_ctx`).
  3. Start a new conversation on the server; the request fails with `"context shift is disabled"`.
- **Reachable through llama-server:** `yes` — fix directly modifies `tools/server/server.cpp` (triggered via HTTP completions on `llama-server` with `--no-context-shift`).
- **Confidence:** `confirmed by maintainers` (merged PR #17000 closes #16983).
- **Runnability:** Runnable here on CPU or 6 GB VRAM with any `<= 1.5B` model.

---

### Candidate #9 — RAM prompt cache restores KV computed under a different LoRA configuration

- **Issue link:** https://github.com/ggml-org/llama.cpp/issues/30129 (also fixes `#32339`)
- **Fixing PR link:** https://github.com/ggml-org/llama.cpp/pull/32434
- **Fixing commit:** `52975342ff6b85127ff31930d39e36725fd08809`
- **Buggy commit:** `3574df84b776611928d9b227bf614be71fbb9849` (parent of fix)
- **Kind of state:** Prompt / prefix cache (LoRA state mismatch across RAM prompt cache eviction/restore)
- **Symptom:** The RAM prompt cache did not key cached slot states by active LoRA scales. After prompt `P` is evaluated with LoRA scale 0, evicted to RAM cache by an intervening prompt `Q` (scale 1), and then `P` is requested again with LoRA scale 1, the server restores `P`'s scale-0 KV (`cache_n ~ 874`, `prompt_n = 1`) and decodes under scale 1—contaminating output on 20/20 test prompts.
- **Backend, model, and flags:** CPU or CUDA, `<= 1.5B` model + any compatible LoRA adapter, `llama-server -m <base>.gguf --lora <A>.gguf --lora-init-without-apply -np 1 -c 4096`.
- **Steps to reproduce:**
  1. Send prompt `P` (~875 tokens) with `"lora":[{"id":0,"scale":0}]`, `cache_prompt: true`.
  2. Send unrelated prompt `Q` with `"lora":[{"id":0,"scale":1}]` (evicts `P` from slot 0 into RAM cache).
  3. Send `P` with `"lora":[{"id":0,"scale":1}]` and compare greedy output against `P` with `scale: 1, cache_prompt: false` (or `--cache-ram 0`).
- **Reachable through llama-server:** `yes` — fix directly modifies `tools/server/server-context.cpp` and `tools/server/server-slot-sched.cpp` (`/completion` with `--lora --lora-init-without-apply`).
- **Confidence:** `confirmed by maintainers` (merged PR #32434 explicitly fixes #30129 and adds `tools/server/tests/unit/test_lora.py` regression coverage).
- **Runnability:** Runnable here on CPU or 6 GB VRAM with a `<= 1.5B` model and small LoRA adapter.

---

### Candidate #10 — Pinning a busy `id_slot` overwrites its live KV from RAM prompt cache mid-generation

- **Issue link:** `none linked` (discovered while investigating `#27624`)
- **Fixing PR link:** https://github.com/ggml-org/llama.cpp/pull/30295
- **Fixing commit:** `23b0202a189c44a54625aadcb37a946dd1d6278d`
- **Buggy commit:** `69f201a2051ea9b9e9b50c3cc56afd9e2ae64414` (parent of fix)
- **Kind of state:** Parallel slots / RAM prompt cache interaction
- **Symptom:** When a new request specifies `id_slot: 0` while slot 0 is actively generating, the server still executed prompt-cache lookup/restore on slot 0 before deferring the new request. If the RAM cache held a longer prefix match for the incoming request, that cached KV overwrote slot 0's live KV mid-stream, causing the in-flight request to silently continue generating on the wrong context.
- **Backend, model, and flags:** CPU or CUDA, `<= 1.5B` model, `llama-server -c 4096 -np 2 --cache-ram 1024 --temp 0.0`.
- **Steps to reproduce:**
  1. Prime slot 0 and RAM cache with prefix `S` (`n_predict: 4, id_slot: 0`).
  2. Start a long streaming request on `id_slot: 0` with an unrelated prompt (`n_predict: 1024, stream: true, temperature: 0.0`).
  3. While step 2 is streaming, send a second request with `prompt: S + "The dragon", id_slot: 0`.
  4. Observe step 2's remaining streamed tokens diverge onto `S`'s context compared to a solo baseline.
- **Reachable through llama-server:** `yes` — fix directly modifies `tools/server/server-context.cpp` (concurrent `/completion` requests pinning `id_slot`).
- **Confidence:** `confirmed by maintainers` (merged PR #30295 includes `test_pinned_request_on_busy_slot` which fails before the fix and passes after).
- **Runnability:** Runnable here on CPU or 6 GB VRAM with any `<= 1.5B` model.

---

### Candidate #11 — CUDA Flash Attention mask scan reads past shared mask across multiple Q sequences

- **Issue link:** `none linked` (reported via `ServeurpersoCom/ggml#4`, no standalone `ggml-org/llama.cpp` issue)
- **Fixing PR link:** https://github.com/ggml-org/llama.cpp/pull/34597
- **Fixing commit:** `499cfcc9dbe3fe36309d4e27e983775fda00f70f`
- **Buggy commit:** `adcc42b26b42b5d58f87dbfc5f495072e9c69a07` (parent of fix)
- **Kind of state:** Flash attention (multi-sequence shared mask)
- **Symptom:** When `ggml_flash_attn_ext` receives multiple Q sequences sharing a single attention mask (`q->ne[3] > 1`, `mask->ne[3] == 1`), `flash_attn_mask_to_KV_max` indexed the mask by `sequence * nb[3]` instead of `(sequence % ne33) * nb[3]`. Reading past the mask slice caused the CUDA vec FA kernel to skip valid keys (wrong output) or hit an illegal memory access. Verified via `git -C engines/llama.cpp merge-base --is-ancestor 1579b02545274244eb159d204218d8dfab37baf0 499cfcc9dbe3fe36309d4e27e983775fda00f70f` that PR #34597 is newer than pinned `v1.1.1`, so **this bug is still present in `v1.1.1`**.
- **Backend, model, and flags:** CUDA (6 GB VRAM), `test-backend-ops -o FLASH_ATTN_EXT` (`test_flash_attn_ext_mask_shared`) or external `ggml_flash_attn_ext` callers with `q->ne[3] > 1` and `mask->ne[3] == 1`.
- **Steps to reproduce:**
  1. Build `tests/test-backend-ops` with `-DGGML_CUDA=ON` on buggy parent `adcc42b26b42` (or pinned `v1.1.1`).
  2. Run `test-backend-ops -o FLASH_ATTN_EXT` (`test_flash_attn_ext_mask_shared`).
  3. Observe incorrect attention output on sequence indices `>= mask->ne[3]` (or illegal memory access when mask sits at buffer end).
- **Reachable through llama-server:** `no` — verified in `src/llama-graph.cpp` (`build_attn_inp_kq_mask` and `build_attn_mha`) and `src/models/minimax-m3.cpp` that `llama.cpp` models match `mask->ne[3]` to `q->ne[3]` (`n_stream` or `C`); the shared-mask mismatch (`q->ne[3] > 1, mask->ne[3] == 1`) only occurs in external callers (e.g., `yue2.cpp`) or `test-backend-ops`.
- **Confidence:** `confirmed by maintainers` (merged PR #34597 adds `test_flash_attn_ext_mask_shared` failing on CUDA without the fix).
- **Runnability:** Not reachable through `llama-server` (though the CUDA kernel bug itself is present in `v1.1.1` and reproducible via `test-backend-ops` on 6 GB VRAM CUDA).

---

### Candidate #12 — Vulkan graph optimizer ignores view-alias dependencies on recurrent state

- **Issue link:** https://github.com/ggml-org/llama.cpp/issues/27805
- **Fixing PR link:** https://github.com/ggml-org/llama.cpp/pull/27812
- **Fixing commit:** `b387ddfd84b4b1f79a6e09910748195e3320e89e`
- **Buggy commit:** `a43c3986b44225c8633fe938464278d20dff0ec0` (parent of fix)
- **Kind of state:** Flash attention / Graph optimizer (view-aliased recurrent state)
- **Symptom:** `is_src_of` in `ggml_vk_graph_optimize` failed to treat distinct views sharing the same underlying `view_src` tensor as dependent, allowing the Vulkan optimizer to reorder reads and writes of recurrent state. Under `temperature=0, seed=0`, models with view-aliased state silently chose wrong tokens and produced different outputs on every server start.
- **Backend, model, and flags:** Vulkan; documented repro used `Qwen3.8-27B` (`IQ2_XXS`/`Q2`/`Q3`) + DFlash2 drafter (`temp=0, seed=0`).
- **Steps to reproduce:**
  1. Start Vulkan `llama-server` / `llama-cli` with a view-aliased recurrent-state model (e.g., Qwen3.8-27B + DFlash2 verify graph) at `temperature=0, seed=0`.
  2. Run identical greedy requests across repeated server restarts.
  3. Observe non-deterministic token divergence across runs and mismatches against CUDA reference output with zero errors logged.
- **Reachable through llama-server:** `yes` — `llama-server` on Vulkan executes `ggml_vk_graph_optimize` (`ggml/src/ggml-vulkan/ggml-vulkan.cpp`) on compute graphs for models with view-aliased recurrent state.
- **Confidence:** `confirmed by maintainers` (merged PR #27812 closes #27805; verified 12/12 matches on AMD and NVIDIA Vulkan after fix vs 0/12 before).
- **Runnability:** Not runnable here (documented model `Qwen3.8-27B` exceeds 6 GB VRAM and `<= 1.5B` target; smaller view-aliased recurrent models on Vulkan were not verified in the issue).

---

## Build Trials (`cpu`, `SBV_JOBS=2`)

All builds ran unmodified inside WSL Ubuntu using `SBV_JOBS=2 scripts/build_at_commit.sh <commit|tag> cpu` (`g++ 15.2.0`, Ubuntu `cmake 4.2.3`). Zero `llama.cpp` source files were patched.

| Target | Candidate / Role | Commit (40-char SHA) | Outcome | Notes / Exact Error |
|---|---|---|---|---|
| `v1.1.1` | Pinned control (`v1.1.1`) | `1579b02545274244eb159d204218d8dfab37baf0` | **PASS** | Built `engines/1579b0254527/cpu/bin/llama-server` (`sha256: 82744dfd...`) |
| #1 buggy | PR #30666 parent (2026) | `7951f601e89494f2ed12dbd4eb52e254b8401197` | **PASS** | Built `engines/7951f601e894/cpu/bin/llama-server` (`sha256: 5754404a...`) |
| #1 fixed | PR #30666 fix (2026) | `f174553e1621c6a22a64e7bfcbb58d3a5c49e6fb` | **PASS** | Built `engines/f174553e1621/cpu/bin/llama-server` (`sha256: 28f42662...`) |
| #3 buggy | PR #27530 parent (2026) | `a1de614ba37d0ee4028c82d71cbcfb47bf1c6938` | **PASS** | Built `engines/a1de614ba37d/cpu/bin/llama-server` (`sha256: 6f7f0c84...`) |
| #3 fixed | PR #27530 fix (2026) | `08618ff8e735141d8e4e5be28e6d6af170e4757b` | **PASS** | Built `engines/08618ff8e735/cpu/bin/llama-server` (`sha256: ef85d7bb...`) |
| #6 buggy | PR #14742 parent (Jul 2025) | `01612b74090df592663cfa01f661c9628f403b59` | **PASS** | Built `engines/01612b74090d/cpu/bin/llama-server` (`sha256: 449d2045...`; `LLAMA_CURL=OFF`, skipped missing `LLAMA_USE_PREBUILT_UI`/`LLAMA_OPENSSL`) |
| #6 fixed | PR #14742 fix (Jul 2025) | `d6fb3f6b49b27ef1c04cf5128e041f7e7dc03af` | **PASS** | Built `engines/d6fb3f6b49b2/cpu/bin/llama-server` (`sha256: ef059be6...`; `LLAMA_CURL=OFF`, skipped missing `LLAMA_USE_PREBUILT_UI`/`LLAMA_OPENSSL`) |

### `build-info.json` Records

- **Pinned `v1.1.1` (`1579b0254527`):** `binary_sha256`: `82744dfd421abbbc5624b8fa79725e3eaeab2544a691f4ef322f5f26717ffa51`
- **Candidate #1 buggy (`7951f601e894`):** `binary_sha256`: `5754404a074d0c3129ab9a2d40b13fd8445693ffa131b0e6ac3eedb035e0ad11`
- **Candidate #1 fixed (`f174553e1621`):** `binary_sha256`: `28f42662e605b2c7f220d6c7b7b420e10974076a455c4191287d8b79d74beda8`
- **Candidate #3 buggy (`a1de614ba37d`):** `binary_sha256`: `6f7f0c84da682dfa6ec977713f75b446da9bf2249d064a2b75a52fc275d30c88`
- **Candidate #3 fixed (`08618ff8e735`):** `binary_sha256`: `ef85d7bb00216c345c6fe274e21a424c1f6936773a6c9b0d3ffb5eb0bf501543`
- **Candidate #6 buggy (`01612b74090d`):** `binary_sha256`: `449d2045e351f6698a0d655005219fdfa9bfef47eabdde393c3c6407ca5ee059`
- **Candidate #6 fixed (`d6fb3f6b49b2`):** `binary_sha256`: `ef059be602da0f3ffd6e2f3f170bab93e5716ae5963023fbd32c5d59a7877a74`

---

## Top 5 Candidates (Ranked)

1. **Candidate #10 — Busy pinned `id_slot` overwritten from RAM prompt cache (`PR #30295`, Parallel slots):** Purely deterministic HTTP-level wrong-context corruption mid-generation on CPU with any `<= 1.5B` model, requiring no LoRA files or manual binary corruption.
2. **Candidate #1 — SWA checkpoint restored from unrelated prior prompt (`PR #30666`, KV-cache reuse across turns):** Minimal 4-request HTTP sequence on CPU (`<= 1.5B` SWA model) that directly alters greedy top-token logprobs, with both buggy and fixed binaries verified building cleanly.
3. **Candidate #9 — RAM prompt cache restores KV from wrong LoRA config (`Issue #30129` / `PR #32434`, Prompt / prefix cache):** Triggers deterministic output divergence on 20/20 prompts across 3 sequential HTTP requests (`P` scale 0 -> `Q` scale 1 -> `P` scale 1) on CPU with `<= 1.5B` + a tiny LoRA.
4. **Candidate #3 — Failed slot restore leaves dirty K/V data breaking subsequent requests (`Issue #27068` / `PR #27530`, Slot save/restore):** Directly exercises `sbv`'s slot save/restore and persistent dirty-state fault-injection path on CPU (`<= 1.5B`), with both buggy and fixed commits built cleanly.
5. **Candidate #6 — Multi-stream K-shift overwrites stream 0 and skips streams > 1 (`PR #14742`, Context shift):** Crisp 1-line deterministic RoPE-shift corruption under parallel streams (`LLAMA_SET_ROWS=1` without `--kv-unified`) on CPU (`<= 1.5B`), proving `scripts/build_at_commit.sh` builds both July 2025 commits cleanly without source patches.
