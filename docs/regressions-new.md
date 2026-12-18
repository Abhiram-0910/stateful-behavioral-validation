# New llama.cpp stateful regression candidates (T7)

Candidates #13–#20, found on 2026-12-18 in addition to #1–#12 in `regressions.md`.
Results of the repro scripts are under "Reproduction results" and builds under "Build
status". Each entry rests on the merged PR, its linked issue and the source at the buggy commit.

- Bad commit = the only parent of the fix commit. Both come from `gh api`; the output is at
  the end of this file. A script filled in the hashes.
- Every fix is in `master` and already contained in the pinned `v1.1.1` (GitHub compare API),
  so the pinned engine should not show any of these bugs.
- `unverified` marks what was not checked. In particular, a model is confirmed to show a bug
  only where the entry says the report used it.

## Summary

| # | Kind of state | Fix PR | Model to try | Wrong output reported? | Model confirmed? |
|---|---|---|---|---|---|
| 13 | LoRA change, slot KV reuse | [#30367](https://github.com/ggml-org/llama.cpp/pull/30367) | stories15M_MOE + LoRA | yes | yes, by the issue |
| 14 | Prompt cache, repeated prompt | [#5420](https://github.com/ggml-org/llama.cpp/pull/5420) | TinyLlama Q4_K_M | yes | unverified |
| 15 | Prompt cache, system prompt | [#4914](https://github.com/ggml-org/llama.cpp/pull/4914) | TinyLlama Q4_K_M | yes, same issue as #14 | unverified |
| 16 | Context shift | [#12373](https://github.com/ggml-org/llama.cpp/pull/12373) | Gemma 3 1B | yes (on 4B) | unverified |
| 17 | SWA checkpoint | [#24411](https://github.com/ggml-org/llama.cpp/pull/24411) | Gemma 3 1B | yes (on 12B, 26B) | unverified |
| 18 | Cache reuse by shifting | [#12161](https://github.com/ggml-org/llama.cpp/pull/12161) | TinyLlama Q4_K_M | no, mechanism only | unverified |
| 19 | Context shift | [#4889](https://github.com/ggml-org/llama.cpp/pull/4889) | Phi-1.5 (1.3B) | yes (Phi-2, outside the server) | unverified |
| 20 | Context shift with system prompt | [#5195](https://github.com/ggml-org/llama.cpp/pull/5195) | TinyLlama Q4_K_M | no, mechanism only | unverified |

Suggested build order: #13, #14, #16, #18, then the rest. #20 is the weakest.

## Before building

- **Old HTTP API.** The 2024 builds (#14, #15, #19, #20) use `slot_id` instead of `id_slot` and
  name the binary `server`. The 2024 and early 2025 builds may not accept `return_tokens`,
  `samplers` or the flags `sbv` always passes. Check each build's `--help`. `regressions/common.py`
  may not work with them unchanged (unverified).
- **Overlapping bugs.** #15 and #20 have bad and fix commits that still contain the #14 bug. Do
  not use an identical repeated prompt as the healthy control there.
- **Models outside `scripts/models.tsv`** (#13, #16, #17, #19) have no pinned revision or hash.

## Candidates

### Candidate #13: global LoRA change keeps the slot's old KV

- **Issue link:** https://github.com/ggml-org/llama.cpp/issues/30366
- **Fixing PR link:** https://github.com/ggml-org/llama.cpp/pull/30367
- **Fixing commit:** `58a4a6b49ccc5a8915da562e8f384760c817d8d9`
- **Buggy commit:** `5a4afd80779ba51166b59986e61a0bfbb9e1a4c6`
- **Kind of state:** slot prompt cache across a LoRA scale change
- **Symptom:** after `POST /lora-adapters`, a request without a `lora` field reuses KV computed
  under the old scale (`cache_n` 46, `prompt_n` 1) and returns wrong output.
- **Backend, model, flags:** CPU; `stories15M_MOE-F16.gguf` with `moe_shakespeare15M.gguf`
  (https://huggingface.co/ggml-org/stories15M_MOE); `--lora <adapter> --lora-init-without-apply -np 1 -c 2048 --cache-ram 0 --fit off`
- **Steps:** set scale 0 → `POST /completion` P, temperature 0 → set scale 1 → send P again →
  compare with scale 1 and `cache_prompt: false`. The issue gives P.
- **Reachable over HTTP:** yes, `POST /lora-adapters` and `POST /completion`.
- **Checked:** PR merged; at the bad commit, `launch_slot_with_task` in `server-context.cpp`
  assigns the global LoRA config to the slot without clearing its prompt.
- **Related:** #9 is the same theme through the RAM prompt cache; `--cache-ram 0` keeps them apart.
- **Confidence:** high; reproduced by the reporter, not by us.
- **Recipe (upstream's regression test):** `tools/server/tests/unit/test_lora.py::test_lora_global_change_clears_slot_cache`
  at fix commit `58a4a6b49ccc5a8915da562e8f384760c817d8d9`, read with
  `gh api 'repos/ggml-org/llama.cpp/contents/tools/server/tests/unit/test_lora.py?ref=58a4a6b49ccc5a8915da562e8f384760c817d8d9'`.
  The test was added by the fix, so it does not exist at the bad commit.
  - *Server* (`ServerPreset.stories15m_moe()` in `tools/server/tests/utils.py` at the same commit,
    plus the test's settings): `--hf-repo ggml-org-dev/stories15M_MOE --hf-file stories15M_MOE-F16.gguf`,
    `--lora moe_shakespeare15M.gguf` (from `https://huggingface.co/ggml-org-dev/stories15M_MOE/resolve/main/moe_shakespeare15M.gguf`),
    `--ctx-size 2048 --batch-size 1024 --parallel 1 --n-predict 64 --temp 0.0 --seed 42 --cache-ram 0`.
    The test does not pass `--lora-init-without-apply`; it sets the scale over HTTP before every
    step. The other arguments are the `ServerProcess` defaults in `utils.py`. `ggml-org-dev/stories15M_MOE`
    is a different repo from the one in the entry above, but Hugging Face reports the same LFS
    sha256 for both GGUF files in both repos (see Models).
  - *Prompt:* `"Look in thy glass and tell the face thou viewest, now is the time that face should form another, whose fresh repair if now thou not renewest, thou dost beguile the world, unbless some mother."`
  - *Each completion:* `POST /completion` with `{"prompt": P, "cache_prompt": <bool>, "temperature": 0.0, "seed": 42, "n_predict": 16}`,
    plus `"lora"` where noted. The global scale is set with `POST /lora-adapters` and `[{"id": 0, "scale": s}]`.
  - *Steps and assertions, in order:*
    1. scale 0.0, `cache_prompt: false` → `expected_zero`; scale 1.0, `cache_prompt: false` →
       `expected_one`; assert `expected_zero != expected_one`.
    2. scale 0.0, `cache_prompt: true` → assert `timings.cache_n == 0` and `content == expected_zero`.
    3. scale 1.0, `cache_prompt: true` → assert `timings.cache_n == 0` and `content == expected_one`.
       This step matches the issue's symptom (a scale change between two requests without
       `lora`). Run on 2026-12-18: the bad commit does **not** fail here; it fails at steps 2
       and 5b. See "Reproduction results".
    4. same request again → assert `timings.cache_n > 0` (an unchanged config keeps the cache).
    5. request with `"lora": [{"id": 0, "scale": 0.0}]` → assert `cache_n == 0` and
       `content == expected_zero`; then without `lora` → assert `cache_n == 0` and
       `content == expected_one`.

### Candidate #14: a repeated prompt re-decodes its last token on top of itself

- **Issue link:** https://github.com/ggml-org/llama.cpp/issues/4902
- **Fixing PR link:** https://github.com/ggml-org/llama.cpp/pull/5420
- **Fixing commit:** `7c777fcd5dd4af7079e33390cf6a19c328a2666f`
- **Buggy commit:** `e5ca3937c685d6e012ac4db40555d6ec100ff03c`
- **Kind of state:** prompt cache
- **Symptom:** the same prompt with `cache_prompt: true` gives different completions at
  temperature 0.
- **Backend, model, flags:** CPU; TinyLlama Q4_K_M (unverified); `-c 2048 -np 1`
- **Steps:** send `{"prompt": P, "n_predict": 16, "temperature": 0, "cache_prompt": true}`
  twice; the second differs from a fresh server.
- **Reachable over HTTP:** yes, two identical `/completion` requests.
- **Checked:** at the bad commit, `server.cpp` removes the KV tail first and only then steps
  `n_past` back by one, so the last token is decoded again while its old cell remains.
- **Confidence:** high on the mechanism.

### Candidate #15: slots keep their cached tokens after the system prompt clears the KV

- **Issue link:** https://github.com/ggml-org/llama.cpp/issues/4902 (the PR says "ref")
- **Fixing PR link:** https://github.com/ggml-org/llama.cpp/pull/4914
- **Fixing commit:** `0ea069b87bd296c556824e57455433b6c0357340`
- **Buggy commit:** `f172de03f11465dc6c5a0fc3a22f8ec254c6832c`
- **Kind of state:** prompt cache and shared system prompt
- **Symptom:** changing `system_prompt` clears the KV, but a slot still counts its old prompt as
  cached and skips decoding it.
- **Backend, model, flags:** CPU; TinyLlama Q4_K_M (unverified); `-c 2048 -np 1`
- **Steps:** send P with `cache_prompt: true` → send any request carrying
  `"system_prompt": {"prompt": S}` → send P plus a suffix with `cache_prompt: true` → compare
  with a fresh server given the same system prompt.
- **Reachable over HTTP:** yes, the `system_prompt` field of `/completion`.
- **Checked:** at the bad commit, `update_system_prompt` calls `kv_cache_clear` and nothing
  resets the slots' `cache_tokens`. The exact request order is unverified.
- **Confidence:** medium.

### Candidate #16: Gemma 3 gibberish after context shift

- **Issue link:** https://github.com/ggml-org/llama.cpp/issues/12357
- **Fixing PR link:** https://github.com/ggml-org/llama.cpp/pull/12373
- **Fixing commit:** `84d547554123a62e9ac77107cb20e4f6cc503af4`
- **Buggy commit:** `be7c3034108473beda214fd1d7c98fd6a7a3bdf5`
- **Kind of state:** context shift
- **Symptom:** sliding-window layers are shifted with the wrong RoPE frequency; output turns to
  gibberish after the shift.
- **Backend, model, flags:** CPU; `gemma-3-1b-it` (unverified, the issue used 4B); `-c 512 -b 512 -np 1`
  (context shift is on by default at this commit)
- **Steps:** generate greedily past 512 tokens; compare with the fixed commit and with a large
  context that never shifts.
- **Reachable over HTTP:** yes, any long completion.
- **Checked:** PR merged; the fix adds per-layer frequencies to the K shift; `ctx_shift = true`
  in `common.h` at the bad commit.
- **Confidence:** high on the bug, unverified on 1B.

### Candidate #17: SWA checkpoint claims a wider range than it holds

- **Issue link:** `none linked`
- **Fixing PR link:** https://github.com/ggml-org/llama.cpp/pull/24411
- **Fixing commit:** `db94854ff56549f62b84d2f31608259a9e5e0e9f`
- **Buggy commit:** `ac4cddeb0dbd778f650bf568f6f08344a06abe3a`
- **Kind of state:** context checkpoints (SWA)
- **Symptom:** after several turns, repeating the first message returns corrupted text instead
  of the expected word; `cache_prompt: false` does not.
- **Backend, model, flags:** CPU; `gemma-3-1b-it` (unverified, the report used Gemma 4 12B and
  26B); `-np 1 -c 8192 --ctx-checkpoints 32`, without `--swa-full`
- **Steps:** the script attached to the PR: first turn, three growing turns, first turn again.
  Prompts must exceed the model's sliding window.
- **Reachable over HTTP:** yes, a multi-turn conversation.
- **Checked:** PR output shows the failure and the pass. The bad commit contains #23981, which
  a PR comment names as the cause.
- **Confidence:** medium.

### Candidate #18: `--cache-reuse` shifts more of the KV than the matched chunk

- **Issue link:** https://github.com/ggml-org/llama.cpp/issues/12160
- **Fixing PR link:** https://github.com/ggml-org/llama.cpp/pull/12161
- **Fixing commit:** `06a92a193a07afe445929607be9d5e4d033956fb`
- **Buggy commit:** `a057897ad4e48e3df0354256e0cc80dadcb57595`
- **Kind of state:** prompt cache with KV shifting
- **Symptom:** the first reused chunk shifts the whole tail, so later chunks remove or keep the
  wrong cells. That this changes the text without an error is unverified.
- **Backend, model, flags:** CPU; TinyLlama Q4_K_M (unverified); `-np 1 -c 4096 --cache-reuse 1`
- **Steps:** send segments A B C D E → send A C E with `cache_prompt: true` (two chunks to move)
  → compare with `cache_prompt: false`.
- **Reachable over HTTP:** yes, two `/completion` requests.
- **Checked:** at the bad commit, `llama_kv_cache_seq_add(..., head_c, -1, kv_shift)` in
  `server.cpp`; `--cache-reuse` exists in `arg.cpp`.
- **Confidence:** medium.

### Candidate #19: Phi context shift rotates every head dimension

- **Issue link:** `none linked` (PR cites a comment on
  https://github.com/ggml-org/llama.cpp/pull/4815)
- **Fixing PR link:** https://github.com/ggml-org/llama.cpp/pull/4889
- **Fixing commit:** `f445c0e68cf8e1faca0b2aa8dfb9d48231cec301`
- **Buggy commit:** `326b418b59b6d48d854c4461a2303e8ac0a311e6`
- **Kind of state:** context shift (partial rotary)
- **Symptom:** the K shift uses the head size instead of `n_rot`, so shifted keys are rotated
  wrongly. The comment the PR cites reports Phi-2 gibberish, but with `main` and grouped
  attention, not `llama-server`.
- **Backend, model, flags:** CPU; Phi-1.5, 1.3B (unverified that it has the same partial rotary
  and that a current GGUF loads in this build); `-c 512 -np 1`
- **Steps:** generate past 512 tokens and compare with a run that never shifts.
- **Reachable over HTTP:** yes, the server shifts context during a long completion.
- **Checked:** at the bad commit, `build_phi2` passes `n_embd_head` to `llm_build_k_shift` but
  rotates with `hparams.n_rot`; `server.cpp` calls `llama_kv_cache_seq_shift`.
- **Confidence:** medium.

### Candidate #20: context shift ignores the system prompt's length

- **Issue link:** `none linked`
- **Fixing PR link:** https://github.com/ggml-org/llama.cpp/pull/5195
- **Fixing commit:** `e6f291d15844398f8326940fe5ad7f2e02b5aa56`
- **Buggy commit:** `4003be0e5feef320f3707786f22722b73cff9356`
- **Kind of state:** context shift with a shared system prompt
- **Symptom:** the shift stops at `n_past` instead of system length plus `n_past`, leaving the
  last cells unshifted. No report of wrong text was found (unverified); the PR says
  "probably fixes".
- **Backend, model, flags:** CPU; TinyLlama Q4_K_M (unverified); `-c 512 -np 1 -spf <file>`
  (the file format at this commit is unverified)
- **Steps:** with a system prompt set, generate past the context; compare with the fixed commit.
- **Reachable over HTTP:** yes, `/completion`; the system prompt can also be sent as
  `system_prompt`.
- **Checked:** the range in `llama_kv_cache_seq_shift` in `server.cpp` at the bad commit.
- **Confidence:** low.

## Reproduction results

Scripts in `regressions/<id>/repro.py` use `regressions/common.py` unchanged. Every command runs
3 fresh server sets on CPU. Raw JSON and server logs are in `runs/repro-<id>/` (not in git).
Tables are generated from those JSON files. Divergence counts and the "reproduced" rule follow
`docs/tasks/T6-reproduce-regressions.md`.

### #13 — verdict: **not reproduced on the pre-declared side**; the bug shows at step 2 and step 5b

The verdict side was fixed before running: recipe step 3 (scale 0 cached, then scale 1 with
`cache_prompt: true`) against a fresh server at scale 1 with caching off. It does not diverge on
either commit (0/3 and 0/3), so by the T6 rule #13 is **not reproduced** on that side.

What happened instead, identically in all 6 runs:
- Recipe step 1b (scale 1, `cache_prompt: false`) leaves its scale-1 KV in the slot on the bad
  commit. Step 2 (scale 0, `cache_prompt: true`) then reuses 46 of 47 prompt tokens
  (`cache_n` 46) and diverges at token 0 from the state-free scale-0 run in 3/3; on the fix,
  `cache_n` is 0 and it matches exactly in 3/3.
- Step 3 at scale 1 reuses the same scale-1 cells, so its output is correct even with
  `cache_n` 46. The doc's earlier note that step 3 would fail was wrong.
- Step 5b (scale 1, after a request with `lora` scale 0) diverges in 3/3 on the bad commit and
  0/3 on the fix.
- Steps 2 and 5b would meet the T6 rule (3/3 bad, 0/3 fix), but they were chosen after seeing the
  data, so they are reported here as observations, not as the verdict. Step 2's baseline margin
  is thin (`0.0097`); the fix commit matches it with a difference of `0`.
- The test-exact side (the upstream test's raw request fields and assertions, no `n_probs`)
  fails 5 assertions on the bad commit in 3/3 runs and passes all of them on the fix in 3/3.
  It does not decide the verdict.

Margin sides use `greedy_params()` with `seed` 42 (`n_probs` 5, `samplers: ["temperature"]`,
`return_tokens`, `id_slot` 0) and `n_predict` 16, with the prompt as 47 token ids from
`/tokenize`. Server: `settings(parallel=1, cache_ram=0, cache_prompt=True, ctx_size=2048,
batch_size=1024)` plus `--lora <adapter> --n-predict 64 --temp 0.0 --seed 42`; the full argv is
in each JSON (`argv_template`).

**Bad `5a4afd80779ba51166b59986e61a0bfbb9e1a4c6`** (binary `4cd9ec82898d63c5…`, model `1240dfc1957df9f3…`, LoRA `d1e0617d7e10de96…`)

| Comparison | Divergent runs | First divergent token | Margins (baseline / stateful) | Max same-token logprob diff before divergence |
|---|---|---|---|---|
| **Step 3 vs state-free scale 1 (verdict side)** | `0/3` | — | — | `0.0003905` |
| Step 4 vs state-free scale 1 (healthy control) | `0/3` | — | — | `0.0003905` |
| Step 2 vs state-free scale 0 (post-hoc) | `3/3` | idx `0` (`2296` vs `910`) | `0.0097` / `1.2818` | null |
| Step 5b vs state-free scale 1 (post-hoc) | `3/3` | idx `1` (`11760` vs `1576`) | `1.2122` / `0.2245` | `0.3113` |
| State-free scale 0 vs scale 1 (LoRA has an effect) | `3/3` | idx `0` (`13` vs `2296`) | `2.4257` / `0.0097` | null |

`cache_n` per margin step (1a, 1b, 2, 3, 4, 5a, 5b), all 3 runs: `0, 0, 46, 46, 46, 0, 46`  
Test-exact side: all assertions pass in `0/3` runs; failing assertions: `2_cache_n_0`, `2_content_zero`, `3_cache_n_0`, `5b_cache_n_0`, `5b_content_one`

**Fix `58a4a6b49ccc5a8915da562e8f384760c817d8d9`** (binary `7e233c1ad9d59c37…`, model `1240dfc1957df9f3…`, LoRA `d1e0617d7e10de96…`)

| Comparison | Divergent runs | First divergent token | Margins (baseline / stateful) | Max same-token logprob diff before divergence |
|---|---|---|---|---|
| **Step 3 vs state-free scale 1 (verdict side)** | `0/3` | — | — | `0` |
| Step 4 vs state-free scale 1 (healthy control) | `0/3` | — | — | `0.0003905` |
| Step 2 vs state-free scale 0 (post-hoc) | `0/3` | — | — | `0` |
| Step 5b vs state-free scale 1 (post-hoc) | `0/3` | — | — | `0` |
| State-free scale 0 vs scale 1 (LoRA has an effect) | `3/3` | idx `0` (`13` vs `2296`) | `2.4257` / `0.0097` | null |

`cache_n` per margin step (1a, 1b, 2, 3, 4, 5a, 5b), all 3 runs: `0, 0, 0, 0, 46, 0, 0`  
Test-exact side: all assertions pass in `3/3` runs; failing assertions: none

Commands:

```
uv run python -m regressions.13.repro --server-bin engines/5a4afd80779b/cpu/bin/llama-server --model models/stories15M_MOE-F16.gguf --lora models/moe_shakespeare15M.gguf --out runs/repro-13/buggy.json --runs 3
uv run python -m regressions.13.repro --server-bin engines/58a4a6b49ccc/cpu/bin/llama-server --model models/stories15M_MOE-F16.gguf --lora models/moe_shakespeare15M.gguf --out runs/repro-13/fixed.json --runs 3
```
### #16 — verdict: **not reproduced** by the T6 rule (bad 3/3, fix also 3/3)

Gemma 3 1B Q8_0, ctx 512, one slot. Turn 1 is 480 prompt tokens plus 64 generated
(`ignore_eos`), so the server shifts once during generation. Every run of both commits logged
exactly one shift, `n_keep = 1, n_left = 510, n_discard = 255`. Turn 2 is the 288 kept tokens
plus a 14-token suffix (302), with `cache_prompt: true`. The stateful side is turn 2's 128
tokens; the state-free side is a fresh server given the same 302 ids with caching off.

- Bad: diverges at token 0 in 3/3, with large margins on both sides (`2.9741` / `2.3787`).
- Fix: also diverges in 3/3, at token 5, with thin margins (`0.0695` / `0.2421`) and a largest
  same-token logprob difference of `0.5053` before that.
- Healthy control (the kept tokens sent first with no shift, then the same turn 2 reusing
  unshifted KV): `0/3` on both commits, difference `0`. Cache reuse by itself is exact.
- Why the fix diverges too: after a shift, the kept tokens' K and V were computed while those
  tokens could still see the 255 discarded ones, and a replay cannot reproduce that. So for
  context shift the state-free replay is not equivalent even when the shift is correct, and this
  method cannot separate the bug from a correct shift. The bad commit diverges earlier and with
  far larger margins, but the T6 rule needs 0/3 on the fix, so this is recorded as not reproduced.
- The text on both sides is degenerate (`**\n\n` repeated), so the prompt is a poor test.
  Nothing was changed after seeing the results.
- The server reports no `timings.cache_n` at these commits. Reuse is recorded as
  `cache_n_derived_from_prompt_n` = prompt length − `prompt_n`: 288 of 302 in turn 2, and 289
  in the control.

**Exact argv** (bad commit, run 1; the fix differs only in the binary path; the port and the
temporary slot directory change per run; no `LLAMA_*`/`GGML_*` variables were set, so none were
stripped):

```
engines/be7c30341084/cpu/bin/llama-server --model models/gemma-3-1b-it-Q8_0.gguf --host 127.0.0.1 --port <free port> --parallel 1 --ctx-size 512 --gpu-layers 0 --device none --threads 8 --batch-size 512 --ubatch-size 512 --cache-type-k f16 --cache-type-v f16 --cache-reuse 0 --slot-save-path <tmp dir> --log-verbosity 4
```

**Modern flags dropped** (from `AGENTS.md`'s list; checked against this build's `--help`):

| Flag | Why |
|---|---|
| `--fit` | absent at this commit |
| `--kv-unified / --no-kv-unified` | absent at this commit |
| `--cache-ram` | absent; this build has no RAM prompt cache |
| `--cache-prompt / --no-cache-prompt` | absent; cache_prompt is set per request |
| `--ctx-checkpoints` | absent at this commit |
| `--checkpoint-min-step` | absent at this commit |
| `--cache-idle-slots / --no-cache-idle-slots` | absent at this commit |
| `--context-shift` | absent; context shift is on by default (--no-context-shift not passed) |
| `--swa-full` | absent at this commit |
| `--flash-attn on|off` | takes no value here (-fa enables); omitted, so flash attention is off |

**Bad `be7c3034108473beda214fd1d7c98fd6a7a3bdf5`** (binary `802d3b4014f5118a…`, model `b205840c5dcef550…`)

| Comparison | Divergent runs | First divergent token | Margins (baseline / stateful) | Max same-token logprob diff before divergence |
|---|---|---|---|---|
| **Stateful turn 2 vs state-free (verdict side)** | `3/3` | idx `0` (`236743` vs `1018`) | `2.9741` / `2.3787` | null |
| Healthy control: reuse without shift vs state-free | `0/3` | — | — | `0` |

**Fix `84d547554123a62e9ac77107cb20e4f6cc503af4`** (binary `5c2c9e12c0e252b7…`, model `b205840c5dcef550…`)

| Comparison | Divergent runs | First divergent token | Margins (baseline / stateful) | Max same-token logprob diff before divergence |
|---|---|---|---|---|
| **Stateful turn 2 vs state-free (verdict side)** | `3/3` | idx `5` (`107` vs `108`) | `0.0695` / `0.2421` | `0.5053` |
| Healthy control: reuse without shift vs state-free | `0/3` | — | — | `0` |

Commands:

```
uv run python -m regressions.16.repro --server-bin engines/be7c30341084/cpu/bin/llama-server --model models/gemma-3-1b-it-Q8_0.gguf --out runs/repro-16/buggy.json --runs 3
uv run python -m regressions.16.repro --server-bin engines/84d547554123/cpu/bin/llama-server --model models/gemma-3-1b-it-Q8_0.gguf --out runs/repro-16/fixed.json --runs 3
```
### #17 — verdict: **not reproduced** (rests on attempt 2; attempt 1 gives the same result)

The conversation comes from the script attached to PR #24411 (read, not run; sha256
`bb931f008bb8e46b14b631d74ed25f0fffd81752b6c159956ea1abf98e8be501`). It has the same system
prompt, 35 filler log lines with the secret word "pineapple", 3 growth turns, and then the first
turn sent again. Each turn is rendered with `/apply-template`, tokenized, and sent to
`/completion` as token ids with `greedy_params()` and `n_predict` 512. Gemma 3 1B Q8_0, ctx 8192,
`--ctx-checkpoints 32 --checkpoint-min-step 256` (the defaults of the bad commit's build), no
`--swa-full`.

Both attempts, all 12 runs (bad and fix, 3 each), gave the same numbers:
- Turns (prompt tokens, `cache_n`, generated): `(1634, 0, 3)`, `(3308, 1635, 18)`,
  `(4998, 3325, 15)`, `(6685, 5012, 15)`, and the final re-send `(1634, 1629, 3)`.
- Checkpoints in the stateful log: 8 created, 1 restored, 6 invalidated and erased. So the final
  re-send **did** restore a checkpoint, on both commits. Control: 2 created, 0 restored.
- The final re-send returned `pineapple` on both commits, and it matches the state-free run token
  for token with a logprob difference of `0`. The healthy control also matches with `0`.
- The bug did not show with Gemma 3 1B here. The report used Gemma 4 12B and 26B through
  `/v1/chat/completions`; whether a 1B Gemma 3 can show it at all is unverified.

**Attempt 1** (`--cache-ram 0`; the log says `prompt cache is disabled`). argv of the bad commit,
run 1 (the fix differs only in the binary path):

```
engines/ac4cddeb0dbd/cpu/bin/llama-server --model models/gemma-3-1b-it-Q8_0.gguf --host 127.0.0.1 --port <free port> --flash-attn off --parallel 1 --fit off --no-kv-unified --cache-ram 0 --cache-prompt --no-cache-idle-slots --no-context-shift --cache-reuse 0 --checkpoint-min-step 256 --ctx-checkpoints 32 --ctx-size 8192 --gpu-layers 0 --device none --threads 8 --batch-size 512 --ubatch-size 512 --cache-type-k f16 --cache-type-v f16 --slot-save-path <tmp dir> --log-verbosity 4
```

**Bad `ac4cddeb0dbd778f650bf568f6f08344a06abe3a`** (binary `110d625966952264…`, model `b205840c5dcef550…`)

| Comparison | Divergent runs | First divergent token | Margins (baseline / stateful) | Max same-token logprob diff before divergence |
|---|---|---|---|---|
| **Final first-turn re-send vs state-free (verdict side)** | `0/3` | — | — | `0` |
| Healthy control: immediate re-send vs state-free | `0/3` | — | — | `0` |
| First turn on the stateful server vs state-free | `0/3` | — | — | `0` |

**Fix `db94854ff56549f62b84d2f31608259a9e5e0e9f`** (binary `1fb6c9ba06e2cacd…`, model `b205840c5dcef550…`)

| Comparison | Divergent runs | First divergent token | Margins (baseline / stateful) | Max same-token logprob diff before divergence |
|---|---|---|---|---|
| **Final first-turn re-send vs state-free (verdict side)** | `0/3` | — | — | `0` |
| Healthy control: immediate re-send vs state-free | `0/3` | — | — | `0` |
| First turn on the stateful server vs state-free | `0/3` | — | — | `0` |

**Attempt 2** (`--cache-ram 8192`; the log says `prompt cache is enabled, size limit: 8192 MiB`;
argv otherwise the same). No other prompt-cache line appears in the log: with one slot and one
conversation the slot's own KV always matches first. `--no-cache-idle-slots` (the
`common.settings()` default) was kept, but the reporter's build default enables it, so this
attempt still differs from the reporter's setup.

**Bad `ac4cddeb0dbd778f650bf568f6f08344a06abe3a`** (binary `110d625966952264…`, model `b205840c5dcef550…`)

| Comparison | Divergent runs | First divergent token | Margins (baseline / stateful) | Max same-token logprob diff before divergence |
|---|---|---|---|---|
| **Final first-turn re-send vs state-free (verdict side)** | `0/3` | — | — | `0` |
| Healthy control: immediate re-send vs state-free | `0/3` | — | — | `0` |
| First turn on the stateful server vs state-free | `0/3` | — | — | `0` |

**Fix `db94854ff56549f62b84d2f31608259a9e5e0e9f`** (binary `1fb6c9ba06e2cacd…`, model `b205840c5dcef550…`)

| Comparison | Divergent runs | First divergent token | Margins (baseline / stateful) | Max same-token logprob diff before divergence |
|---|---|---|---|---|
| **Final first-turn re-send vs state-free (verdict side)** | `0/3` | — | — | `0` |
| Healthy control: immediate re-send vs state-free | `0/3` | — | — | `0` |
| First turn on the stateful server vs state-free | `0/3` | — | — | `0` |

No `LLAMA_*` or `GGML_*` variables were set, so none were stripped.

Commands:

```
uv run python -m regressions.17.repro --server-bin engines/ac4cddeb0dbd/cpu/bin/llama-server --model models/gemma-3-1b-it-Q8_0.gguf --out runs/repro-17-a1/buggy.json --runs 3 --cache-ram 0
uv run python -m regressions.17.repro --server-bin engines/db94854ff565/cpu/bin/llama-server --model models/gemma-3-1b-it-Q8_0.gguf --out runs/repro-17-a1/fixed.json --runs 3 --cache-ram 0
uv run python -m regressions.17.repro --server-bin engines/ac4cddeb0dbd/cpu/bin/llama-server --model models/gemma-3-1b-it-Q8_0.gguf --out runs/repro-17-a2/buggy.json --runs 3 --cache-ram 8192
uv run python -m regressions.17.repro --server-bin engines/db94854ff565/cpu/bin/llama-server --model models/gemma-3-1b-it-Q8_0.gguf --out runs/repro-17-a2/fixed.json --runs 3 --cache-ram 8192
```

## Build status

Each commit was built on 2026-12-18 with `SBV_JOBS=2 scripts/build_at_commit.sh <commit> cpu`, one at a
time, on WSL2 (Linux 6.6.87.2). The hashes were extracted from this file by a script.
No llama.cpp source was patched. Order: #13, #16, #17, #18, #14; #15, #19 and #20 come later.

| # | Side | Commit | Result | `binary_sha256` |
|---|---|---|---|---|
| #13 | bad | `5a4afd80779ba51166b59986e61a0bfbb9e1a4c6` | built | `4cd9ec82898d63c52fc7d0b95918f6be8e28686c89f2d60d09824346cb076c0b` |
| #13 | fix | `58a4a6b49ccc5a8915da562e8f384760c817d8d9` | built | `7e233c1ad9d59c37b2fcf5660fe4bf8ea2e22b3f4b4cce5834512afe8d696de2` |
| #16 | bad | `be7c3034108473beda214fd1d7c98fd6a7a3bdf5` | built | `802d3b4014f5118ae294d1b769a086e4f14790fdd52aac710e80901a06e436c7` |
| #16 | fix | `84d547554123a62e9ac77107cb20e4f6cc503af4` | built | `5c2c9e12c0e252b79993f2e0abb4a53c26331efba7066e3f4a5027207d769b77` |
| #17 | bad | `ac4cddeb0dbd778f650bf568f6f08344a06abe3a` | built | `110d62596695226459e9809ec19a25bfc92ab50b50cc7378a3b1fee2de093eb1` |
| #17 | fix | `db94854ff56549f62b84d2f31608259a9e5e0e9f` | built | `1fb6c9ba06e2cacd384807d35e6cce481c6d678270986f073f86641f4066016c` |
| #18 | bad | `a057897ad4e48e3df0354256e0cc80dadcb57595` | built | `71627dbaa4497d4fdf317010b77e188be0620efaec88550c8c14399d5d12e3dd` |
| #18 | fix | `06a92a193a07afe445929607be9d5e4d033956fb` | built | `267450bbf0467d97b9e73f9d9ac4c920e067c0e67d560f33c95a3565c805d7b3` |
| #14 | bad | `e5ca3937c685d6e012ac4db40555d6ec100ff03c` | built | `e712a2d95e0d295cb8443a5894e0a56af23f707d2b000367d203e0b35c40d328` |
| #14 | fix | `7c777fcd5dd4af7079e33390cf6a19c328a2666f` | built | `51e9b3577f35ade6a02c73b7c5eb3afdeb3e3053ae833dca9ce186d728ab2700` |

#13 bad — `engines/5a4afd80779b/cpu/build-info.json`:

```json
{
  "commit": "5a4afd80779ba51166b59986e61a0bfbb9e1a4c6",
  "backend": "cpu",
  "compiler": "c++ (Ubuntu 15.2.0-16ubuntu1) 15.2.0",
  "cmake_args": "-DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=ON -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_OPENSSL=OFF -DGGML_CUDA=OFF -DGGML_VULKAN=OFF",
  "binary_sha256": "4cd9ec82898d63c52fc7d0b95918f6be8e28686c89f2d60d09824346cb076c0b"
}
```

#13 fix — `engines/58a4a6b49ccc/cpu/build-info.json`:

```json
{
  "commit": "58a4a6b49ccc5a8915da562e8f384760c817d8d9",
  "backend": "cpu",
  "compiler": "c++ (Ubuntu 15.2.0-16ubuntu1) 15.2.0",
  "cmake_args": "-DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=ON -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_OPENSSL=OFF -DGGML_CUDA=OFF -DGGML_VULKAN=OFF",
  "binary_sha256": "7e233c1ad9d59c37b2fcf5660fe4bf8ea2e22b3f4b4cce5834512afe8d696de2"
}
```

#16 bad — `engines/be7c30341084/cpu/build-info.json`:

```json
{
  "commit": "be7c3034108473beda214fd1d7c98fd6a7a3bdf5",
  "backend": "cpu",
  "compiler": "c++ (Ubuntu 15.2.0-16ubuntu1) 15.2.0",
  "cmake_args": "-DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=ON -DLLAMA_SERVER_SSL=OFF -DLLAMA_CURL=OFF -DGGML_CUDA=OFF -DGGML_VULKAN=OFF",
  "binary_sha256": "802d3b4014f5118ae294d1b769a086e4f14790fdd52aac710e80901a06e436c7"
}
```

#16 fix — `engines/84d547554123/cpu/build-info.json`:

```json
{
  "commit": "84d547554123a62e9ac77107cb20e4f6cc503af4",
  "backend": "cpu",
  "compiler": "c++ (Ubuntu 15.2.0-16ubuntu1) 15.2.0",
  "cmake_args": "-DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=ON -DLLAMA_SERVER_SSL=OFF -DLLAMA_CURL=OFF -DGGML_CUDA=OFF -DGGML_VULKAN=OFF",
  "binary_sha256": "5c2c9e12c0e252b79993f2e0abb4a53c26331efba7066e3f4a5027207d769b77"
}
```

#17 bad — `engines/ac4cddeb0dbd/cpu/build-info.json`:

```json
{
  "commit": "ac4cddeb0dbd778f650bf568f6f08344a06abe3a",
  "backend": "cpu",
  "compiler": "c++ (Ubuntu 15.2.0-16ubuntu1) 15.2.0",
  "cmake_args": "-DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=ON -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_OPENSSL=OFF -DGGML_CUDA=OFF -DGGML_VULKAN=OFF",
  "binary_sha256": "110d62596695226459e9809ec19a25bfc92ab50b50cc7378a3b1fee2de093eb1"
}
```

#17 fix — `engines/db94854ff565/cpu/build-info.json`:

```json
{
  "commit": "db94854ff56549f62b84d2f31608259a9e5e0e9f",
  "backend": "cpu",
  "compiler": "c++ (Ubuntu 15.2.0-16ubuntu1) 15.2.0",
  "cmake_args": "-DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=ON -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_OPENSSL=OFF -DGGML_CUDA=OFF -DGGML_VULKAN=OFF",
  "binary_sha256": "1fb6c9ba06e2cacd384807d35e6cce481c6d678270986f073f86641f4066016c"
}
```

#18 bad — `engines/a057897ad4e4/cpu/build-info.json`:

```json
{
  "commit": "a057897ad4e48e3df0354256e0cc80dadcb57595",
  "backend": "cpu",
  "compiler": "c++ (Ubuntu 15.2.0-16ubuntu1) 15.2.0",
  "cmake_args": "-DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=ON -DLLAMA_SERVER_SSL=OFF -DLLAMA_CURL=OFF -DGGML_CUDA=OFF -DGGML_VULKAN=OFF",
  "binary_sha256": "71627dbaa4497d4fdf317010b77e188be0620efaec88550c8c14399d5d12e3dd"
}
```

#18 fix — `engines/06a92a193a07/cpu/build-info.json`:

```json
{
  "commit": "06a92a193a07afe445929607be9d5e4d033956fb",
  "backend": "cpu",
  "compiler": "c++ (Ubuntu 15.2.0-16ubuntu1) 15.2.0",
  "cmake_args": "-DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=ON -DLLAMA_SERVER_SSL=OFF -DLLAMA_CURL=OFF -DGGML_CUDA=OFF -DGGML_VULKAN=OFF",
  "binary_sha256": "267450bbf0467d97b9e73f9d9ac4c920e067c0e67d560f33c95a3565c805d7b3"
}
```

#14 bad — `engines/e5ca3937c685/cpu/build-info.json`:

```json
{
  "commit": "e5ca3937c685d6e012ac4db40555d6ec100ff03c",
  "backend": "cpu",
  "compiler": "c++ (Ubuntu 15.2.0-16ubuntu1) 15.2.0",
  "cmake_args": "-DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=ON -DLLAMA_CUBLAS=OFF -DLLAMA_VULKAN=OFF",
  "binary_sha256": "e712a2d95e0d295cb8443a5894e0a56af23f707d2b000367d203e0b35c40d328"
}
```

#14 fix — `engines/7c777fcd5dd4/cpu/build-info.json`:

```json
{
  "commit": "7c777fcd5dd4af7079e33390cf6a19c328a2666f",
  "backend": "cpu",
  "compiler": "c++ (Ubuntu 15.2.0-16ubuntu1) 15.2.0",
  "cmake_args": "-DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=ON -DLLAMA_CUBLAS=OFF -DLLAMA_VULKAN=OFF",
  "binary_sha256": "51e9b3577f35ade6a02c73b7c5eb3afdeb3e3053ae833dca9ce186d728ab2700"
}
```

### `--help` of the 2024 builds

Full output of `engines/<sha12>/cpu/bin/llama-server --help` (stdout and stderr), saved under
`docs/regressions-new/help/`. Each binary exited with status 0. The table checks the flags that
`AGENTS.md` requires (plus `--n-gpu-layers`) against each file; this was computed, not typed.

| File | Lines | Required flags present | Absent |
|---|---|---|---|
| `14-bad.txt` | 46 | `--parallel`, `--ctx-size`, `--threads`, `--batch-size` | `--flash-attn`, `--fit`, `--kv-unified`, `--no-kv-unified`, `--cache-ram`, `--cache-prompt`, `--no-cache-prompt`, `--ctx-checkpoints`, `--gpu-layers`, `--n-gpu-layers`, `--device`, `--ubatch-size`, `--cache-type-k`, `--cache-type-v`, `--cache-idle-slots`, `--no-cache-idle-slots`, `--context-shift`, `--no-context-shift`, `--cache-reuse`, `--checkpoint-min-step`, `--swa-full`, `--log-verbosity` |
| `14-fix.txt` | 46 | `--parallel`, `--ctx-size`, `--threads`, `--batch-size` | `--flash-attn`, `--fit`, `--kv-unified`, `--no-kv-unified`, `--cache-ram`, `--cache-prompt`, `--no-cache-prompt`, `--ctx-checkpoints`, `--gpu-layers`, `--n-gpu-layers`, `--device`, `--ubatch-size`, `--cache-type-k`, `--cache-type-v`, `--cache-idle-slots`, `--no-cache-idle-slots`, `--context-shift`, `--no-context-shift`, `--cache-reuse`, `--checkpoint-min-step`, `--swa-full`, `--log-verbosity` |

`--n-gpu-layers` is likely absent only because this is a CPU build (unverified).

## Models

Downloaded on 2026-12-18 with `curl --fail -L https://huggingface.co/<repo>/resolve/<revision>/<filename>`
into `models/` (not in git). We computed each sha256 with `sha256sum`. `scripts/models.tsv` is unchanged.

| Repo | Revision | Filename | sha256 | Used by |
|---|---|---|---|---|
| ggml-org/stories15M_MOE | `b6dd737497465570b5f5e962dbc9d9454ed1e0eb` | `stories15M_MOE-F16.gguf` | `1240dfc1957df9f3550dd6c1d9e64b466fc2f452d8bc34bd4e45e1a1e2ca6055` | #13 |
| ggml-org/stories15M_MOE | `b6dd737497465570b5f5e962dbc9d9454ed1e0eb` | `moe_shakespeare15M.gguf` (LoRA) | `d1e0617d7e10de960639d18a4620ec8c6bb56343f45692830d3634a1a3e1fe1a` | #13 |
| ggml-org/gemma-3-1b-it-GGUF | `f9c28bcd85737ffc5aef028638d3341d49869c27` | `gemma-3-1b-it-Q8_0.gguf` | `b205840c5dcef55078e37d344677869a714ffd42a4ae448c48dcfb52e4bb10d5` | #16, #17 |
| TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF | `52e7645ba7c309695bec7ac98f4f005b139cf465` | `tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf` | `9fecc3b3cd76bba89d504f29b616eedf7da85b96540e490ca5824d3f7d2776a0` | #14, #18 |

- **stories15M_MOE revision:** the `sha` of `main` that the Hugging Face API returned
  (`https://huggingface.co/api/models/ggml-org/stories15M_MOE`, last modified 2024-08-05). The
  #13 upstream test downloads from `ggml-org-dev/stories15M_MOE` instead (`main`, which was
  `b79d85fd44cb281d525c0f75e79b522b9fdf714b` on 2026-12-18). The API (`?blobs=true`) reports the
  same LFS sha256 for both files in both repos, and our hashes match them.
- **Gemma 3 1B revision:** given by the project lead. Q8_0 was chosen out of Q4_K_M, Q8_0 and
  f16. Our hash matches the LFS sha256 that the API reports at that revision.
- **TinyLlama:** the file was already in `models/`. Its hash matches the row in `scripts/models.tsv`.

## Rejected

Judged from the PR title and description, and from the diff or issue where the reason needs it.

### Near misses (worth a second look if a criterion changes)

| PR | Reason |
|---|---|
| [#31350](https://github.com/ggml-org/llama.cpp/pull/31350) restore spec checkpoint for long drafts | Wrong text is well documented, but reproduced only on Qwen3.5-4B and 27B, with CUDA and an MTP head. No model of 1.5B or less established |
| [#20671](https://github.com/ggml-org/llama.cpp/pull/20671) checkpoint invalidation | Reported symptom is a 500 error. Silent wrong output is plausible but unverified |
| [#13870](https://github.com/ggml-org/llama.cpp/pull/13870) KV shift for Qwen2-VL | Needs an M-RoPE vision model; none of 1.5B or less established |
| [#10641](https://github.com/ggml-org/llama.cpp/pull/10641) speculative decoding with context shift | Issue #10547 reports decode errors and, sometimes, corrupted output. The corruption was not confirmed |

### Crash, abort or error message, not wrong text

[#33777](https://github.com/ggml-org/llama.cpp/pull/33777), [#18391](https://github.com/ggml-org/llama.cpp/pull/18391), [#23280](https://github.com/ggml-org/llama.cpp/pull/23280), [#24786](https://github.com/ggml-org/llama.cpp/pull/24786), [#25676](https://github.com/ggml-org/llama.cpp/pull/25676), [#21107](https://github.com/ggml-org/llama.cpp/pull/21107), [#17982](https://github.com/ggml-org/llama.cpp/pull/17982), [#20273](https://github.com/ggml-org/llama.cpp/pull/20273),
[#19928](https://github.com/ggml-org/llama.cpp/pull/19928), [#19924](https://github.com/ggml-org/llama.cpp/pull/19924), [#16591](https://github.com/ggml-org/llama.cpp/pull/16591), [#14339](https://github.com/ggml-org/llama.cpp/pull/14339), [#14081](https://github.com/ggml-org/llama.cpp/pull/14081), [#13985](https://github.com/ggml-org/llama.cpp/pull/13985), [#15226](https://github.com/ggml-org/llama.cpp/pull/15226), [#13533](https://github.com/ggml-org/llama.cpp/pull/13533),
[#10513](https://github.com/ggml-org/llama.cpp/pull/10513), [#14575](https://github.com/ggml-org/llama.cpp/pull/14575), [#9319](https://github.com/ggml-org/llama.cpp/pull/9319)

### Only speed or cache reuse changes, or only draft quality

[#30580](https://github.com/ggml-org/llama.cpp/pull/30580), [#30514](https://github.com/ggml-org/llama.cpp/pull/30514), [#30574](https://github.com/ggml-org/llama.cpp/pull/30574), [#32828](https://github.com/ggml-org/llama.cpp/pull/32828), [#28302](https://github.com/ggml-org/llama.cpp/pull/28302), [#28992](https://github.com/ggml-org/llama.cpp/pull/28992), [#30997](https://github.com/ggml-org/llama.cpp/pull/30997), [#26004](https://github.com/ggml-org/llama.cpp/pull/26004),
[#24110](https://github.com/ggml-org/llama.cpp/pull/24110), [#21510](https://github.com/ggml-org/llama.cpp/pull/21510), [#22288](https://github.com/ggml-org/llama.cpp/pull/22288), [#19280](https://github.com/ggml-org/llama.cpp/pull/19280), [#29924](https://github.com/ggml-org/llama.cpp/pull/29924), [#28715](https://github.com/ggml-org/llama.cpp/pull/28715), [#30141](https://github.com/ggml-org/llama.cpp/pull/30141), [#32015](https://github.com/ggml-org/llama.cpp/pull/32015),
[#32137](https://github.com/ggml-org/llama.cpp/pull/32137)

### Not reachable here, or model too large

| PR | Reason |
|---|---|
| [#30471](https://github.com/ggml-org/llama.cpp/pull/30471) | OpenCL backend only |
| [#13113](https://github.com/ggml-org/llama.cpp/pull/13113) | Needs a BLAS build |
| [#26756](https://github.com/ggml-org/llama.cpp/pull/26756), [#25588](https://github.com/ggml-org/llama.cpp/pull/25588), [#25521](https://github.com/ggml-org/llama.cpp/pull/25521) | DeepSeek V4 only |
| [#29994](https://github.com/ggml-org/llama.cpp/pull/29994) | GLM and Qwen4 k-pool models only |
| [#23468](https://github.com/ggml-org/llama.cpp/pull/23468) | `llama-completion`, not `llama-server` |

### Other

| PR | Reason |
|---|---|
| [#31913](https://github.com/ggml-org/llama.cpp/pull/31913) | Needs a NaN to appear first; no HTTP trigger |
| [#31406](https://github.com/ggml-org/llama.cpp/pull/31406) | Not state-dependent |
| [#19644](https://github.com/ggml-org/llama.cpp/pull/19644) | No wrong output reported; whether a stale graph was ever reused is unverified |
| [#20279](https://github.com/ggml-org/llama.cpp/pull/20279) | The linked report is a processing loop, not wrong text |
| [#14710](https://github.com/ggml-org/llama.cpp/pull/14710) | No state carried between requests found in the diff |
| [#6835](https://github.com/ggml-org/llama.cpp/pull/6835) | Shared RNG; no effect on greedy decoding |

## Verification output

For each hash: `gh api repos/ggml-org/llama.cpp/commits/<hash> --jq <filter>`, where the filter
prints `sha`, `parents`, committer date and subject. The full JSON is too long to include.

```
# #13 fix
$ gh api repos/ggml-org/llama.cpp/commits/58a4a6b49ccc5a8915da562e8f384760c817d8d9
sha:     58a4a6b49ccc5a8915da562e8f384760c817d8d9
parents: 5a4afd80779ba51166b59986e61a0bfbb9e1a4c6
date:    2026-11-15T08:05:10Z
subject: server : clear slot cache when the global lora config changes (#30367)

# #13 bad
$ gh api repos/ggml-org/llama.cpp/commits/5a4afd80779ba51166b59986e61a0bfbb9e1a4c6
sha:     5a4afd80779ba51166b59986e61a0bfbb9e1a4c6
parents: 6d3568e31d4e4b1e4db4acb8f6ceaad0084932f3
date:    2026-11-15T07:26:23Z
subject: tests: Fail `test-backend-ops` and exit with error status 1 when missing and/or unsupported types and/or unsupported backends are provided in the command line (#30279)

# #14 fix
$ gh api repos/ggml-org/llama.cpp/commits/7c777fcd5dd4af7079e33390cf6a19c328a2666f
sha:     7c777fcd5dd4af7079e33390cf6a19c328a2666f
parents: e5ca3937c685d6e012ac4db40555d6ec100ff03c
date:    2024-02-09T10:49:49Z
subject: server : fix prompt caching for repeated prompts (#5420)

# #14 bad
$ gh api repos/ggml-org/llama.cpp/commits/e5ca3937c685d6e012ac4db40555d6ec100ff03c
sha:     e5ca3937c685d6e012ac4db40555d6ec100ff03c
parents: e4124c24775f2cb5b3d7acc93bf9dc5471c172ef
date:    2024-02-09T10:48:06Z
subject: llama : do not cap thread count when MoE on CPU (#5419)

# #15 fix
$ gh api repos/ggml-org/llama.cpp/commits/0ea069b87bd296c556824e57455433b6c0357340
sha:     0ea069b87bd296c556824e57455433b6c0357340
parents: f172de03f11465dc6c5a0fc3a22f8ec254c6832c
date:    2024-01-13T17:31:26Z
subject: server : fix prompt caching with system prompt (#4914)

# #15 bad
$ gh api repos/ggml-org/llama.cpp/commits/f172de03f11465dc6c5a0fc3a22f8ec254c6832c
sha:     f172de03f11465dc6c5a0fc3a22f8ec254c6832c
parents: 2d57de525541247132e354f561ff48775fba5d85
date:    2024-01-13T16:47:38Z
subject: llama : fix detokenization of non-special added-tokens (#4916)

# #16 fix
$ gh api repos/ggml-org/llama.cpp/commits/84d547554123a62e9ac77107cb20e4f6cc503af4
sha:     84d547554123a62e9ac77107cb20e4f6cc503af4
parents: be7c3034108473beda214fd1d7c98fd6a7a3bdf5
date:    2025-03-13T17:08:07Z
subject: llama : fix Gemma3 SWA KV cache shift (#12373)

# #16 bad
$ gh api repos/ggml-org/llama.cpp/commits/be7c3034108473beda214fd1d7c98fd6a7a3bdf5
sha:     be7c3034108473beda214fd1d7c98fd6a7a3bdf5
parents: e0dbec0bc6cd4b6230cda7a6ed1e9dac08d1600b
date:    2025-03-13T11:34:54Z
subject: arg : no n_predict = -2 for examples except for main and infill (#12364)

# #17 fix
$ gh api repos/ggml-org/llama.cpp/commits/db94854ff56549f62b84d2f31608259a9e5e0e9f
sha:     db94854ff56549f62b84d2f31608259a9e5e0e9f
parents: ac4cddeb0dbd778f650bf568f6f08344a06abe3a
date:    2026-06-11T07:18:12Z
subject: server : skip checkpoints beyond pos_next (#24411)

# #17 bad
$ gh api repos/ggml-org/llama.cpp/commits/ac4cddeb0dbd778f650bf568f6f08344a06abe3a
sha:     ac4cddeb0dbd778f650bf568f6f08344a06abe3a
parents: e95dae18d64ae4471d61a9dc87880a64e0e5c86e
date:    2026-06-10T20:28:03Z
subject: vendor : update LibreSSL to 4.3.2 (#24397)

# #18 fix
$ gh api repos/ggml-org/llama.cpp/commits/06a92a193a07afe445929607be9d5e4d033956fb
sha:     06a92a193a07afe445929607be9d5e4d033956fb
parents: a057897ad4e48e3df0354256e0cc80dadcb57595
date:    2025-03-05T07:25:45Z
subject: server : fix cache reuse logic (#12161)

# #18 bad
$ gh api repos/ggml-org/llama.cpp/commits/a057897ad4e48e3df0354256e0cc80dadcb57595
sha:     a057897ad4e48e3df0354256e0cc80dadcb57595
parents: 5bbe6a9fe9a8796a9389c85accec89dbc4d91e39
date:    2025-03-05T05:30:31Z
subject: llama : add xcframework build script (#11996)

# #19 fix
$ gh api repos/ggml-org/llama.cpp/commits/f445c0e68cf8e1faca0b2aa8dfb9d48231cec301
sha:     f445c0e68cf8e1faca0b2aa8dfb9d48231cec301
parents: 326b418b59b6d48d854c4461a2303e8ac0a311e6
date:    2024-01-12T11:01:56Z
subject: llama : fix llm_build_k_shift to use correct n_rot (#4889)

# #19 bad
$ gh api repos/ggml-org/llama.cpp/commits/326b418b59b6d48d854c4461a2303e8ac0a311e6
sha:     326b418b59b6d48d854c4461a2303e8ac0a311e6
parents: 1d118386fea031f01550f8cd47a5c86296e5333f
date:    2024-01-12T05:59:57Z
subject: Importance Matrix calculation (#4861)

# #20 fix
$ gh api repos/ggml-org/llama.cpp/commits/e6f291d15844398f8326940fe5ad7f2e02b5aa56
sha:     e6f291d15844398f8326940fe5ad7f2e02b5aa56
parents: 4003be0e5feef320f3707786f22722b73cff9356
date:    2024-01-30T18:17:30Z
subject: server : fix context shift (#5195)

# #20 bad
$ gh api repos/ggml-org/llama.cpp/commits/4003be0e5feef320f3707786f22722b73cff9356
sha:     4003be0e5feef320f3707786f22722b73cff9356
parents: fea4fd4ba7f6b754ac795387b275e1a014a77bde
date:    2024-01-30T18:15:05Z
subject: server : change deps.sh xxd files to string literals (#5221)
```
