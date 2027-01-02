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
| 17 | SWA checkpoint | [#24411](https://github.com/ggml-org/llama.cpp/pull/24411) | Gemma 3 1B (parked: not reproduced on 1B; reported on 12B/26B) | yes (on 12B, 26B) | unverified |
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
- **Models outside `scripts/models.tsv`** (#16, #17, #19) have no pinned revision or hash.
  The #13 model and LoRA were added on 2026-12-19 (rows `stories15m-moe` and
  `stories15m-moe-lora-shakespeare`, see Models).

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

### #13 attempt 2 — declared on 2026-12-19, before any attempt-2 run

Attempt 1 above is unchanged. This section was committed and pushed before attempt 2 was run;
its results are added below it afterwards.

- **Verdict side = step 2.** On one fresh server: 1a (scale 0, `cache_prompt: false`), 1b
  (scale 1, `cache_prompt: false`), then step 2 (scale 0, `cache_prompt: true`). Step 2 is
  compared with a state-free run: a fresh server set once to scale 0, same prompt ids, caching
  off. The rest of the sequence (3, 4, 5a, 5b) runs as in attempt 1 and is recorded, but does
  not decide anything.
- **Prompts** (new; none was used in attempt 1; written without running anything). Each one is
  sent as token ids from that commit's `/tokenize` with `add_special: true`:
  - `p1_sonnet18`: `"Shall I compare thee to a summer's day? Thou art more lovely and more temperate: rough winds do shake the darling buds of May, and summer's lease hath all too short a date."`
  - `p2_sonnet73`: `"That time of year thou mayst in me behold when yellow leaves, or none, or few, do hang upon those boughs which shake against the cold, bare ruined choirs, where late the sweet birds sang."`
  - `p3_sonnet116`: `"Let me not to the marriage of true minds admit impediments. Love is not love which alters when it alteration finds, or bends with the remover to remove."`
- **Healthy control:** a fresh server kept at scale 0 the whole time: the prompt with caching
  off, then the same request with `cache_prompt: true`. It is compared with the state-free
  scale-0 run and must not diverge. Step 4 is also recorded, as in attempt 1.
- **Rule:** #13 is `reproduced` only if each of the 3 prompts diverges on the verdict side in
  3/3 bad runs and 0/3 fix runs. Anything else is `partly reproduced` or `not reproduced`, with
  per-prompt numbers. Each prompt's state-free scale 0 vs scale 1 is also recorded, to show
  whether the LoRA changes that prompt's output at all. A prompt where it does not is
  reported, not dropped.
- **Settings:** identical to attempt 1 (same argv template, `greedy_params()` with seed 42,
  `n_predict` 16). There is no test-exact side. Instead, upstream's own test runs separately
  (below).
- **Upstream test:** `tools/server/tests/unit/test_lora.py::test_lora_global_change_clears_slot_cache`
  and its harness files from fix commit `58a4a6b49ccc5a8915da562e8f384760c817d8d9`, unmodified,
  run 3 times against each binary via `LLAMA_SERVER_BIN_PATH`. Expected: bad fails 3/3, fix
  passes 3/3. What actually happens is recorded.

Commands:

```
uv run python -m regressions.13.repro --attempt 2 --server-bin engines/5a4afd80779b/cpu/bin/llama-server --model models/stories15M_MOE-F16.gguf --lora models/moe_shakespeare15M.gguf --out runs/repro-13-a2/buggy.json --runs 3
uv run python -m regressions.13.repro --attempt 2 --server-bin engines/58a4a6b49ccc/cpu/bin/llama-server --model models/stories15M_MOE-F16.gguf --lora models/moe_shakespeare15M.gguf --out runs/repro-13-a2/fixed.json --runs 3
```

### #13 attempt 2 — results: **reproduced** by the declared rule

All 3 prompts meet the rule on the verdict side (step 2): bad diverges in `3/3` runs for each
prompt and fix in `0/3`. The scale-0 healthy control is `0/3` on both commits for every prompt.
On the bad commit, step 2 reuses the KV that step 1b computed at scale 1 (`cache_n` 50 or 36,
one token short of the prompt). On the fix it reuses nothing (`cache_n` 0). The LoRA changes
every prompt's state-free output at token 0. As in attempt 1, step 3 does not diverge on
either commit and step 5b diverges only on bad. The smallest verdict-side margin is `0.0856`
(p2, stateful side). No `LLAMA_*` or `GGML_*` variables were set, so none were stripped. The
argv template is the same as attempt 1 (`argv_template` in each JSON).

#### Bad `5a4afd80779ba51166b59986e61a0bfbb9e1a4c6` (binary `4cd9ec82898d63c5…`, model `1240dfc1957df9f3…`, LoRA `d1e0617d7e10de96…`), 3 runs

`p1_sonnet18` (51 prompt tokens)

| Comparison | Divergent runs | First divergent token | Margins (baseline / stateful) | Max same-token logprob diff before divergence |
|---|---|---|---|---|
| **Step 2 vs state-free scale 0 (verdict side)** | `3/3` | idx `0` (`2296` vs `2688`) | `0.6901` / `0.1511` | `null` |
| Control: scale 0 kept, reuse vs state-free scale 0 | `0/3` | — | — | `6.02e-05` |
| Step 4 vs state-free scale 1 (control, as attempt 1) | `0/3` | — | — | `0.0003333` |
| Step 3 vs state-free scale 1 | `0/3` | — | — | `0.0003333` |
| Step 5b vs state-free scale 1 | `3/3` | idx `1` (`6246` vs `29908`) | `0.7006` / `0.9882` | `0.5367` |
| State-free scale 0 vs scale 1 (LoRA has an effect) | `3/3` | idx `0` (`13` vs `2296`) | `2.379` / `0.6901` | `null` |

`cache_n` per step (1a, 1b, 2, 3, 4, 5a, 5b): [0, 0, 50, 50, 50, 0, 50]; control reuse `cache_n`: [50]

`p2_sonnet73` (51 prompt tokens)

| Comparison | Divergent runs | First divergent token | Margins (baseline / stateful) | Max same-token logprob diff before divergence |
|---|---|---|---|---|
| **Step 2 vs state-free scale 0 (verdict side)** | `3/3` | idx `0` (`1` vs `2193`) | `0.1348` / `0.0856` | `null` |
| Control: scale 0 kept, reuse vs state-free scale 0 | `0/3` | — | — | `3e-05` |
| Step 4 vs state-free scale 1 (control, as attempt 1) | `0/3` | — | — | `0.0006496` |
| Step 3 vs state-free scale 1 | `0/3` | — | — | `0.0006496` |
| Step 5b vs state-free scale 1 | `3/3` | idx `3` (`15409` vs `5360`) | `0.948` / `0.4278` | `0.75` |
| State-free scale 0 vs scale 1 (LoRA has an effect) | `3/3` | idx `0` (`13` vs `1`) | `4.104` / `0.1348` | `null` |

`cache_n` per step (1a, 1b, 2, 3, 4, 5a, 5b): [0, 0, 50, 50, 50, 0, 50]; control reuse `cache_n`: [50]

`p3_sonnet116` (37 prompt tokens)

| Comparison | Divergent runs | First divergent token | Margins (baseline / stateful) | Max same-token logprob diff before divergence |
|---|---|---|---|---|
| **Step 2 vs state-free scale 0 (verdict side)** | `3/3` | idx `0` (`739` vs `13`) | `0.2662` / `0.3302` | `null` |
| Control: scale 0 kept, reuse vs state-free scale 0 | `0/3` | — | — | `2.992e-05` |
| Step 4 vs state-free scale 1 (control, as attempt 1) | `0/3` | — | — | `0.0005181` |
| Step 3 vs state-free scale 1 | `0/3` | — | — | `0.0005181` |
| Step 5b vs state-free scale 1 | `3/3` | idx `1` (`11760` vs `29902`) | `0.05878` / `2.422` | `0.2656` |
| State-free scale 0 vs scale 1 (LoRA has an effect) | `3/3` | idx `0` (`13` vs `739`) | `2.998` / `0.2662` | `null` |

`cache_n` per step (1a, 1b, 2, 3, 4, 5a, 5b): [0, 0, 36, 36, 36, 0, 36]; control reuse `cache_n`: [36]


#### Fix `58a4a6b49ccc5a8915da562e8f384760c817d8d9` (binary `7e233c1ad9d59c37…`, model `1240dfc1957df9f3…`, LoRA `d1e0617d7e10de96…`), 3 runs

`p1_sonnet18` (51 prompt tokens)

| Comparison | Divergent runs | First divergent token | Margins (baseline / stateful) | Max same-token logprob diff before divergence |
|---|---|---|---|---|
| **Step 2 vs state-free scale 0 (verdict side)** | `0/3` | — | — | `0` |
| Control: scale 0 kept, reuse vs state-free scale 0 | `0/3` | — | — | `6.02e-05` |
| Step 4 vs state-free scale 1 (control, as attempt 1) | `0/3` | — | — | `0.0003333` |
| Step 3 vs state-free scale 1 | `0/3` | — | — | `0` |
| Step 5b vs state-free scale 1 | `0/3` | — | — | `0` |
| State-free scale 0 vs scale 1 (LoRA has an effect) | `3/3` | idx `0` (`13` vs `2296`) | `2.379` / `0.6901` | `null` |

`cache_n` per step (1a, 1b, 2, 3, 4, 5a, 5b): [0, 0, 0, 0, 50, 0, 0]; control reuse `cache_n`: [50]

`p2_sonnet73` (51 prompt tokens)

| Comparison | Divergent runs | First divergent token | Margins (baseline / stateful) | Max same-token logprob diff before divergence |
|---|---|---|---|---|
| **Step 2 vs state-free scale 0 (verdict side)** | `0/3` | — | — | `0` |
| Control: scale 0 kept, reuse vs state-free scale 0 | `0/3` | — | — | `3e-05` |
| Step 4 vs state-free scale 1 (control, as attempt 1) | `0/3` | — | — | `0.0006496` |
| Step 3 vs state-free scale 1 | `0/3` | — | — | `0` |
| Step 5b vs state-free scale 1 | `0/3` | — | — | `0` |
| State-free scale 0 vs scale 1 (LoRA has an effect) | `3/3` | idx `0` (`13` vs `1`) | `4.104` / `0.1348` | `null` |

`cache_n` per step (1a, 1b, 2, 3, 4, 5a, 5b): [0, 0, 0, 0, 50, 0, 0]; control reuse `cache_n`: [50]

`p3_sonnet116` (37 prompt tokens)

| Comparison | Divergent runs | First divergent token | Margins (baseline / stateful) | Max same-token logprob diff before divergence |
|---|---|---|---|---|
| **Step 2 vs state-free scale 0 (verdict side)** | `0/3` | — | — | `0` |
| Control: scale 0 kept, reuse vs state-free scale 0 | `0/3` | — | — | `2.992e-05` |
| Step 4 vs state-free scale 1 (control, as attempt 1) | `0/3` | — | — | `0.0005181` |
| Step 3 vs state-free scale 1 | `0/3` | — | — | `0` |
| Step 5b vs state-free scale 1 | `0/3` | — | — | `0` |
| State-free scale 0 vs scale 1 (LoRA has an effect) | `3/3` | idx `0` (`13` vs `739`) | `2.998` / `0.2662` | `null` |

`cache_n` per step (1a, 1b, 2, 3, 4, 5a, 5b): [0, 0, 0, 0, 36, 0, 0]; control reuse `cache_n`: [36]


**Upstream test, not run to its assertions.** The command was run 3 times per binary from the
exported `tools/server/tests` of `58a4a6b49ccc5a8915da562e8f384760c817d8d9`, unmodified:
`LLAMA_SERVER_BIN_PATH=<bin> python -m pytest -x unit/test_lora.py::test_lora_global_change_clears_slot_cache`
(pytest 8.3, Python 3.11, versions from its `requirements.txt`). All 6 runs ended
`1 error in 0.05s`, during setup and not in the test. The session fixture
`ServerPreset.load_all()` first starts every preset with `--hf-repo`, so the server downloads
the models itself. Our builds have `-DLLAMA_OPENSSL=OFF` and the server exits:

```
E get_repo_commit: error: HTTPS is not supported. Please rebuild with one of:
...
E srv  server_run_i: exiting due to model loading error
RuntimeError: Server process died with return code 1
```

So the expected "bad fails 3/3, fix passes 3/3" was **not checked**. Running the test would need
either a TLS-enabled build (a different binary from the one above) or a change to the harness.
Neither was done; that choice is open. Raw output is in `runs/repro-13-a2/upstream-test-*.txt`.

**Choice (2026-12-19, with the project lead away):** recorded as **blocked**, with no
workaround. This is the conservative option. A TLS build would be a different binary from the
one every #13 number above comes from. Editing the harness, for example to skip `load_all()` or
point it at local files, would stop it being upstream's test unmodified. Either is left to the
project lead.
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

### #16 attempt 2 — redesign with a no-shift reference, declared on 2026-12-19 before running

Attempt 1 above is unchanged. Script: `regressions/16/noshift.py`.

- **Reference:** a run that never shifts, not a state-free replay. Each run starts two fresh
  servers of the same binary and argv (attempt 1's commit-compatible argv), with the same prompt
  token ids, `greedy_params()` (`ignore_eos`, caching off) and `n_predict` 640:
  - shifted side, `--ctx-size 512`: the server must log exactly one context shift during
    generation;
  - reference side, `--ctx-size 2048`: it must log none.
- **Recorded for each side:** the first departing token index, the top-1 minus top-2 margin
  there on both sides, the largest same-token logprob difference before it, and the shift line.
- **Verdict:** the T6 rule only. Departure in 3/3 bad runs and 0/3 fix runs is `reproduced`;
  anything else is `partly` or `not reproduced`, with the numbers. A correct shift also drops
  255 tokens of context, so the fix side is expected to be able to depart too. No other
  threshold is added.
- **Prompt choice, on the pinned v1.1.1 only** (`engines/1579b0254527/cpu`, argv from
  `common.settings(context_shift=True, ctx_size=2048)`), never on bad or fix:
  - Candidates are tried in this order on the no-shift side, and the first that passes is
    kept. Each is a Gemma 3 chat turn, `<start_of_turn>user\n{msg}<end_of_turn>\n<start_of_turn>model\n`,
    tokenized by `/tokenize` with `add_special: true`:
    - `c1_lighthouse`, `c2_river`, `c3_market`. The texts are in `CANDIDATES` in the script.
  - **Degeneracy rule:** the 640 generated tokens fail if any 8-token sequence occurs more than
    3 times.
  - Every candidate tried and its result is recorded below. The chosen key is set in `CHOSEN`
    and committed and pushed before bad and fix are run.

**Prompt selection result** (v1.1.1 `1579b02545274244eb159d204218d8dfab37baf0`, binary `3007766350647562…`, model
`b205840c5dcef550…`; `runs/repro-16-a2/select-v1.1.1.json`):

| Candidate | Prompt tokens | Generated | Max repeats of one 8-gram | Rule |
|---|---|---|---|---|
| `c1_lighthouse` | 55 | 640 | 1 | pass |

Not tried: `c2_river`, `c3_market`. **Chosen: `c1_lighthouse`.** The no-shift output on v1.1.1 is
continuous prose (it opens "The salt spray clung to Elara’s eyelashes…"). Command:
`uv run python -m regressions.16.noshift select --server-bin engines/1579b0254527/cpu/bin/llama-server --model models/gemma-3-1b-it-Q8_0.gguf --out runs/repro-16-a2/select-v1.1.1.json`

### #16 attempt 2 — results: **not reproduced** by the T6 rule (bad 3/3, fix also 3/3)

Both commits depart from the no-shift reference in 3/3 runs, so by the declared rule #16 is not
reproduced. The departures still differ:
- **Bad** departs at token `457`, the first token generated after the shift (456 generated tokens
  were in the KV when it happened). The reference margin is large there (`4.606`), and the
  shifted output then degenerates into repeated phrases ("and the small and the small …"; one
  8-gram occurs 18 times).
- **Fix** departs 11 tokens later, at token `468`. The margins are thin (`0.8304` / `0.1194`) and
  same-token logprobs drift by up to `0.268` before that. The text stays coherent prose
  (repeats 1).
- Before the shift, the two context sizes produce identical tokens with a logprob difference of
  `0` on both commits.
- All 3 runs per commit are identical. The prompt ids (55 tokens) are identical on both commits.
  Every run logged exactly one shift `(1, 510, 255)` on the shifted side and none on the
  reference. No `LLAMA_*` or `GGML_*` variables were set.

As noted before the run, a correct shift also drops context, so the fix departing too is not a
fault of the rule. Attempt 2 shows the same pattern as attempt 1 (bad earlier, with a large
margin; fix later, with a thin one), now with coherent text on the fix side.

**Bad `be7c3034108473beda214fd1d7c98fd6a7a3bdf5`** (binary `802d3b4014f5118a…`, model `b205840c5dcef550…`)

| Run | Shift logged (n_keep, n_left, n_discard) | Generated tokens in KV at the shift | Departs | First departing token (reference vs shifted) | Margins (reference / shifted) | Max same-token logprob diff before | Max 8-gram repeats (reference / shifted) |
|---|---|---|---|---|---|---|---|
| 1 | `[[1, 510, 255]]` | 456 | yes | idx `457` (`12978` vs `6573`) | `4.606` / `1.063` | `0` | 1 / 18 |
| 2 | `[[1, 510, 255]]` | 456 | yes | idx `457` (`12978` vs `6573`) | `4.606` / `1.063` | `0` | 1 / 18 |
| 3 | `[[1, 510, 255]]` | 456 | yes | idx `457` (`12978` vs `6573`) | `4.606` / `1.063` | `0` | 1 / 18 |

**Fix `84d547554123a62e9ac77107cb20e4f6cc503af4`** (binary `5c2c9e12c0e252b7…`, model `b205840c5dcef550…`)

| Run | Shift logged (n_keep, n_left, n_discard) | Generated tokens in KV at the shift | Departs | First departing token (reference vs shifted) | Margins (reference / shifted) | Max same-token logprob diff before | Max 8-gram repeats (reference / shifted) |
|---|---|---|---|---|---|---|---|
| 1 | `[[1, 510, 255]]` | 456 | yes | idx `468` (`88268` vs `213467`) | `0.8304` / `0.1194` | `0.268` | 1 / 1 |
| 2 | `[[1, 510, 255]]` | 456 | yes | idx `468` (`88268` vs `213467`) | `0.8304` / `0.1194` | `0.268` | 1 / 1 |
| 3 | `[[1, 510, 255]]` | 456 | yes | idx `468` (`88268` vs `213467`) | `0.8304` / `0.1194` | `0.268` | 1 / 1 |

Commands:

```
uv run python -m regressions.16.noshift run --server-bin engines/be7c30341084/cpu/bin/llama-server --model models/gemma-3-1b-it-Q8_0.gguf --out runs/repro-16-a2/buggy.json --runs 3
uv run python -m regressions.16.noshift run --server-bin engines/84d547554123/cpu/bin/llama-server --model models/gemma-3-1b-it-Q8_0.gguf --out runs/repro-16-a2/fixed.json --runs 3
```
### #17 — **parked**: not reproduced on 1B; reported on 12B/26B. Verdict: **not reproduced** (rests on attempt 2; attempt 1 gives the same result)

Parked on 2026-12-19 by the project lead's decision. No further attempt is planned with
Gemma 3 1B. The record below is unchanged.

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

### #18 — declared on 2026-12-19, before any run

Script: `regressions/18/repro.py`. TinyLlama Q4_K_M (`scripts/models.tsv`), CPU, one slot,
ctx 4096, `--no-context-shift`.

- **Mechanism, from the code at the bad commit** (`examples/server/server.cpp`, the reuse loop
  after `common_lcp`): a reused chunk is moved with
  `llama_kv_cache_seq_add(ctx, slot.id, head_c, -1, kv_shift)`, which moves every cell from
  `head_c` to the end. The fix limits that to `head_c + n_match`. With one moved chunk, the
  extra cells are removed later anyway. With two, the second chunk's
  `seq_rm(head_p, head_c)` runs on positions that were already shifted, so it removes the
  first `len(B)` cells of E. The remaining E cells end up `len(B)` positions too low, while
  `cache_tokens` still counts all of E as present.
- **Prompt:** five distinct paragraphs A–E and a question F (`SEGMENTS` and `SUFFIX` in the
  script). Each is tokenized separately (BOS only on A) and sent as concatenated token ids,
  so the cache matches whole segments exactly.
- **`--cache-reuse 32`** (the entry above suggested 1). With 1, any single token of the
  generated tail that matches the new prompt would also count as a chunk. The script refuses
  to run if any segment is shorter than 64 tokens.
- **Verdict side:** on one server, A B C D E (`n_predict` 1, `cache_prompt: true`), then
  A C E F (`cache_prompt: true`, `n_predict` 64). The second request is compared with a fresh
  server given A C E F, caching off. `greedy_params()`, seed 0. The T6 rule applies: 3/3 on
  bad and 0/3 on fix is `reproduced`.
- **Healthy control:** A B C (`n_predict` 1), then A C F with `cache_prompt` (one chunk moved),
  compared with a fresh server given A C F. Moving one chunk shifts K by RoPE, which is not
  bit-identical to computing it fresh. The control shows how large that difference is.
- **Recorded:** every `reusing chunk …` log line (two are expected on the verdict side and one
  on the control), and `cache_n` derived from `prompt_n`, because this build has no
  `timings.cache_n`.
- **Flags:** from `docs/regressions-new/help/18-{bad,fix}.txt` (338 lines each, saved on
  2026-12-19). Of `AGENTS.md`'s list, these are absent: `--fit`, `--kv-unified`/`--no-kv-unified`,
  `--cache-ram`, `--cache-prompt`/`--no-cache-prompt`, `--ctx-checkpoints`,
  `--checkpoint-min-step`, `--cache-idle-slots`/`--no-cache-idle-slots`, `--context-shift` (only
  `--no-context-shift` exists, and it is passed) and `--swa-full`. `--flash-attn` takes no value
  (`-fa` enables it) and is omitted, so flash attention is off.

Commands:

```
uv run python -m regressions.18.repro --server-bin engines/a057897ad4e4/cpu/bin/llama-server --model models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf --out runs/repro-18/buggy.json --runs 3
uv run python -m regressions.18.repro --server-bin engines/06a92a193a07/cpu/bin/llama-server --model models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf --out runs/repro-18/fixed.json --runs 3
```

### #18 — results: **not reproduced** by the T6 rule (bad 3/3, fix also 3/3)

Segment token counts: A 74, B 76, C 79, D 80, E 67, F 21. The verdict side logged the
two expected chunk moves (C, then E) on both commits, and the control logged one (C). All 3 runs
of each commit are identical. No `LLAMA_*` or `GGML_*` variables were set.

- Bad and fix both diverge from the state-free run at token `0` in 3/3. The state-free run's
  margin there is thin (`0.1633`). The stateful margin is `0.4174` on bad and `0.08403` on fix,
  and the two commits continue with different text (bad: " He brought watches that had
  stopped, … and once a clock that played only one note."; fix: " He brought watches that had
  stopped, … and a traveling clockmaker who repaired them all in the square."). So the bug does
  change the output, but the fix is not exact either.
- The healthy control (one chunk moved) matches in 0/3 on both commits. Its same-token logprobs
  still differ by up to `0.3291`, so KV moved by RoPE shifting is not bit-identical to KV
  computed in place at this commit. That is the likely reason the fix also flips the thin
  token-0 choice; it was not tested further.
- Recorded as not reproduced. Nothing was changed after the results.

**Bad `a057897ad4e48e3df0354256e0cc80dadcb57595`** (binary `71627dbaa4497d4f…`, model `9fecc3b3cd76bba8…`)

| Comparison | Divergent runs | First divergent token | Margins (baseline / stateful) | Max same-token logprob diff before divergence | Chunks reused (size, from, to, new from, new to) | `cache_n` derived |
|---|---|---|---|---|---|---|
| **A C E F after A B C D E vs state-free (verdict side)** | `3/3` | idx `0` (`319` vs `940`) | `0.1633` / `0.4174` | `null` | 2: `[[79, 150, 229, 74, 153], [67, 309, 376, 153, 220]]` | 220 |
| Healthy control: A C F after A B C vs state-free | `0/3` | — | — | `0.3291` | 1: `[[79, 150, 229, 74, 153]]` | 153 |

**Fix `06a92a193a07afe445929607be9d5e4d033956fb`** (binary `267450bbf0467d97…`, model `9fecc3b3cd76bba8…`)

| Comparison | Divergent runs | First divergent token | Margins (baseline / stateful) | Max same-token logprob diff before divergence | Chunks reused (size, from, to, new from, new to) | `cache_n` derived |
|---|---|---|---|---|---|---|
| **A C E F after A B C D E vs state-free (verdict side)** | `3/3` | idx `0` (`319` vs `940`) | `0.1633` / `0.08403` | `null` | 2: `[[79, 150, 229, 74, 153], [67, 309, 376, 153, 220]]` | 220 |
| Healthy control: A C F after A B C vs state-free | `0/3` | — | — | `0.3291` | 1: `[[79, 150, 229, 74, 153]]` | 153 |

### #14 — declared on 2026-12-19, before any run

Scripts: `regressions/14/repro.py` on the new `regressions/legacy.py` (`common.py` unchanged).
TinyLlama Q4_K_M, CPU.

- **Mechanism, from the code at the bad commit** (`examples/server/server.cpp`): for a prompt
  already in the slot, `common_part` gives `n_past` = prompt length. Then
  `llama_kv_cache_seq_rm(…, n_past, -1)` runs, and only after it `n_past--`. So the last prompt
  token is decoded again at a position whose old cell is still there.
- **Old API (`regressions/legacy.py`):**
  - the slot field is `slot_id`;
  - there is no `id_slot`, `samplers`, `return_tokens` or `timings.cache_n`;
  - `completion_probabilities` gives probabilities with token strings and no ids. With
    `temperature` 0 and `n_probs` > 0 the server applies a full softmax, so `log(prob)` is used
    as the log-probability;
  - **token identity is the token string.** Two different ids with the same string would
    count as equal; that is a known limit of this API;
  - `/tokenize` has no `add_special`, so prompts are sent as strings and the server adds BOS.
    `sbv.server.Server` starts the process (this build has `/health`).
- **Flags:** only those in `help/14-*.txt`: `--model --host 127.0.0.1 --port --parallel 1
  --ctx-size 2048 --threads 8 --batch-size 512`. Every other flag in `AGENTS.md`'s list is
  absent, including `--log-verbosity`, and is listed in each record. `--cont-batching` and
  `--verbose` exist but are not passed, so their defaults (off) apply.
- **Requests:** `n_predict` 64, `temperature` 0, `seed` 0, `n_probs` 5. The entry above said 16;
  64 was chosen so a divergence later in the text is also seen. The T6 rule does not depend on
  the length.
- **Verdict side:** on one server, P with `cache_prompt: true`, then the identical request again.
  The second reply is compared with a fresh server given P with caching off. T6 rule: 3/3 on
  bad and 0/3 on fix is `reproduced`. If only log-probabilities differ, that is stated and it is
  not `reproduced`.
- **Healthy control:** P, then P + SUFFIX with `cache_prompt: true` (a prefix hit, so `n_past`
  stays below the prompt length), compared with a fresh server given P + SUFFIX.
- **Recorded:** the `slot 0 : in cache: N tokens | to process: M tokens` log lines,
  `tokens_cached`, `tokens_evaluated` and `timings.prompt_n`. The first request is also
  compared with the state-free run as a sanity check.

Commands:

```
uv run python -m regressions.14.repro --server-bin engines/e5ca3937c685/cpu/bin/llama-server --model models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf --out runs/repro-14/buggy.json --runs 3
uv run python -m regressions.14.repro --server-bin engines/7c777fcd5dd4/cpu/bin/llama-server --model models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf --out runs/repro-14/fixed.json --runs 3
```

### #14 attempt 1 — results: **not reproduced**; the declared baseline is not equivalent at this build

Run as declared above. By the T6 rule it is not reproduced (bad 3/3, fix also 3/3). That is not a
statement about the bug: **the state-free baseline itself differs from a fresh request with
`cache_prompt: true`**. The first request on each fresh server, with an empty cache, already
diverges from it at token 7 in 3/3 on both commits, and so does the healthy control (3/3, idx 17).

Cause, from `common/sampling.cpp` and `server.cpp` at the bad commit: before the greedy pick,
the sampler applies the default repetition penalty (`repeat_last_n` 64, `repeat_penalty` 1.1)
over the tokens it has accepted. With `cache_prompt: true` the server pushes the prompt tokens
into that window first; with `false` it calls `llama_sampling_reset`, and the prompt is not
penalised. The current server's `samplers: ["temperature"]` (used for all other candidates) has
no such step, and this build does not accept it. The probabilities it reports are after the
penalty.

Post-hoc, not the verdict: on the same server, the repeated request differs from the first
request in 3/3 on bad (idx 7) and 0/3 on fix (difference `0`). Both requests pass through the
same penalty path, so this side is not affected by the cause above. It was chosen after the
data, so it is reported here only.

The `in cache` log lines read `in cache: 79 | to process: 0` for the repeated request on both
commits. That line is printed before the bad commit's `n_past--`, so it does not show the
re-decode. The reply has `prompt_n` 0 on both.

**Bad `e5ca3937c685d6e012ac4db40555d6ec100ff03c`** (binary `e712a2d95e0d295c…`, model `9fecc3b3cd76bba8…`)

| Comparison | Divergent runs | First divergent token | Margins (baseline / stateful) | Max same-token logprob diff before divergence |
|---|---|---|---|---|
| **Repeated request vs state-free (verdict side)** | `3/3` | idx `16` | `0.0152` / `0.082` | `0.8367` |
| Healthy control: P + SUFFIX after P vs state-free | `3/3` | idx `17` | `0.1092` / `0.01965` | `0.6738` |
| First request (empty cache) vs state-free | `3/3` | idx `7` | `0.9554` / `0.09865` | `0.3891` |
| Repeated request vs first request, same server (post-hoc) | `3/3` | idx `7` | `0.09865` / `0.04503` | `0.1172` |

`in cache / to process` log lines (stateful; control): [[[0, 0, 79], [0, 79, 0]], [[0, 0, 79], [0, 79, 17]]]; repeated request `tokens_evaluated` 79, `prompt_n` 0


**Fix `7c777fcd5dd4af7079e33390cf6a19c328a2666f`** (binary `51e9b3577f35ade6…`, model `9fecc3b3cd76bba8…`)

| Comparison | Divergent runs | First divergent token | Margins (baseline / stateful) | Max same-token logprob diff before divergence |
|---|---|---|---|---|
| **Repeated request vs state-free (verdict side)** | `3/3` | idx `7` | `0.9554` / `0.09865` | `0.3891` |
| Healthy control: P + SUFFIX after P vs state-free | `3/3` | idx `17` | `0.1092` / `0.01965` | `0.6738` |
| First request (empty cache) vs state-free | `3/3` | idx `7` | `0.9554` / `0.09865` | `0.3891` |
| Repeated request vs first request, same server (post-hoc) | `0/3` | — | — | `0` |

`in cache / to process` log lines (stateful; control): [[[0, 0, 79], [0, 79, 0]], [[0, 0, 79], [0, 79, 17]]]; repeated request `tokens_evaluated` 79, `prompt_n` 0


### #14 attempt 2 — declared on 2026-12-19, before any attempt-2 run

**Choice (project lead away), and why:** attempt 1's baseline is invalid for the reason above.
The conservative fix changes only the sampler. Every request (stateful, state-free and control)
also sends `repeat_last_n` 0, `repeat_penalty` 1.0, `frequency_penalty` 0 and
`presence_penalty` 0 (`legacy.NEUTRAL_PENALTIES`). With these, the penalty code is skipped
(`penalty_tokens_used_size` 0), so both paths see raw logits. Everything else is unchanged from
the declaration above: the prompt, suffix, verdict side, control, rule and flags. The
first-request-vs-state-free side must now match. If it does not, the baseline is still not
equivalent, and that is recorded.

```
uv run python -m regressions.14.repro --attempt 2 --server-bin engines/e5ca3937c685/cpu/bin/llama-server --model models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf --out runs/repro-14-a2/buggy.json --runs 3
uv run python -m regressions.14.repro --attempt 2 --server-bin engines/7c777fcd5dd4/cpu/bin/llama-server --model models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf --out runs/repro-14-a2/fixed.json --runs 3
```

### #14 attempt 2 — results: **reproduced** by the declared rule

- With the penalties off, the baseline is equivalent. On both commits, the first request (empty
  cache, `cache_prompt: true`) matches the state-free run token for token with a logprob
  difference of `0`, and the healthy control (prefix hit) also matches with `0`, in 3/3.
- **Verdict side:** the repeated identical request diverges in **3/3 on bad** (idx `10`) and
  **0/3 on fix** (difference `0`). All 3 runs of each commit are identical.
- The token-10 margin is thin (`0.01313` / `0.04518`). The bad commit's log-probabilities
  differ from the start, though (up to `0.1905` before token 10), while the fix's are exactly
  equal. The bad commit continues " The museum's director, Dr. John H. Hunt, said: 'We are
  delighted …"; state-free and fix continue " … Dr. John Hunt, said: "We have a lot of
  visitors …".
- Token identity is by string (this API returns no ids), so it rests on the 2024 API's
  `completion_probabilities` strings.
- No `LLAMA_*` or `GGML_*` variables were set. The argv is the one declared above (`argv` in
  each JSON).

**Bad `e5ca3937c685d6e012ac4db40555d6ec100ff03c`** (binary `e712a2d95e0d295c…`, model `9fecc3b3cd76bba8…`)

| Comparison | Divergent runs | First divergent token | Margins (baseline / stateful) | Max same-token logprob diff before divergence |
|---|---|---|---|---|
| **Repeated request vs state-free (verdict side)** | `3/3` | idx `10` | `0.01313` / `0.04518` | `0.1905` |
| Healthy control: P + SUFFIX after P vs state-free | `0/3` | — | — | `0` |
| First request (empty cache) vs state-free | `0/3` | — | — | `0` |
| Repeated request vs first request, same server (post-hoc) | `3/3` | idx `10` | `0.01313` / `0.04518` | `0.1905` |

`in cache / to process` log lines (stateful; control): [[[0, 0, 79], [0, 79, 0]], [[0, 0, 79], [0, 79, 17]]]; repeated request `tokens_evaluated` 79, `prompt_n` 0


**Fix `7c777fcd5dd4af7079e33390cf6a19c328a2666f`** (binary `51e9b3577f35ade6…`, model `9fecc3b3cd76bba8…`)

| Comparison | Divergent runs | First divergent token | Margins (baseline / stateful) | Max same-token logprob diff before divergence |
|---|---|---|---|---|
| **Repeated request vs state-free (verdict side)** | `0/3` | — | — | `0` |
| Healthy control: P + SUFFIX after P vs state-free | `0/3` | — | — | `0` |
| First request (empty cache) vs state-free | `0/3` | — | — | `0` |
| Repeated request vs first request, same server (post-hoc) | `0/3` | — | — | `0` |

`in cache / to process` log lines (stateful; control): [[[0, 0, 79], [0, 79, 0]], [[0, 0, 79], [0, 79, 17]]]; repeated request `tokens_evaluated` 79, `prompt_n` 0


### T8 round 2 calibration prompts for #13 and #14 — declared on 2026-12-30, before any run

For T8 round 2 ("T7 candidates" in `docs/tasks/T8-regression-evaluation.md`). Committed and
pushed on their own, before the code that reads them. **No run has been made with these
prompts**, and no server or tokenizer was started to write them.

- **Files:** `regressions/13/calib_prompts.jsonl` (`id`, `group`, `prompt`; SHA-256
  `5c0db4ea83ac7b95b4f7e5fb582099905e2be01b5559bed9a88e76f45f7710a4`) and
  `regressions/14/calib_prompts.jsonl` (`id`, `group`, `prompt`, `suffix`; SHA-256
  `a72085b2fcf9cf7ca4673af0d0890beee90e377686b4b282767d38000dcb5339`). 48 prompts each.
- **New:** none is a prompt or suffix from #13 attempt 1 or 2, #14 attempts 1 and 2, or the
  `calib_prompts.jsonl` files on PR #17. No two share an opening word, and no opening word is
  one those texts start with. #13: original English verse in the style of the attempt-2
  sonnets (28–36 words), not quotations. #14: an original narrative paragraph in the style of
  its `PROMPT` (58–70 words), plus a one-sentence `suffix` for the healthy control.
- **Halves (T4 rule):** `fitting` when the first hex digit of SHA-256 of the id is even, else
  `held_out`. Every id started as `c13-NNa` / `c14-NNa`. While the halves differed, the
  highest-numbered id of the larger half moved its last letter forward to the first letter
  that put it in the other half. Result: 24 `fitting` and 24 `held_out` in each file.
- **Bug arm, #13:** step 2 (scale 0 with `cache_prompt: true`, after 1a at scale 0 and 1b at
  scale 1 with caching off, on one fresh server) against the state-free scale-0 run, as in
  attempt 2.
- **Bug arm, #14:** the repeated identical request (P with `cache_prompt: true`, then the same
  request again on the same server) against a fresh state-free server given P, as in attempt 2.
- **Settings:** attempt 2 for both, unchanged. #13: the attempt-2 argv template,
  `greedy_params()` with seed 42, `n_predict` 16, prompt sent as token ids from that commit's
  `/tokenize` with `add_special: true`. #14: the 2024 argv, `n_predict` 64,
  `legacy.NEUTRAL_PENALTIES` on every request. Control arms are recorded as in attempt 2 (for
  #14 with each prompt's own `suffix`) and never decide D8.

### #14 round 2 token ids — lead's decision, 2026-12-30, before any #14 round-2 run

- **One interning table:** the buggy and fixed runs of #14 share a single interning table, so
  the same token string always gets the same id in both.
- **Prompt identity:** the 2024 server's `/tokenize` ids. Both builds have `POST /tokenize`
  (`examples/server/server.cpp` line 2896 at `e5ca3937c685` and at `7c777fcd5dd4`). It
  calls `llama.tokenize(content, false)`, i.e. `add_bos=false`, so the ids leave out the BOS
  that `/completion` adds. They are recorded as returned.
- **Limitation:** two vocabulary ids that render the same string become one id, which can
  hide a divergence.
- **Status:** no #14 round-2 run has been made. The code for this comes later, with the
  round-2 wiring.
- **Withdrawn (note added 2026-12-30):** #14 was withdrawn from T8 round 2 on 2026-12-30,
  before any round-2 run (`docs/tasks/T8-regression-evaluation.md`, "#14 withdrawn"). It is
  reported only as reproduced under the T6 rule and is not counted for D8. The token-id
  decision above and the 48 #14 prompts in `regressions/14/calib_prompts.jsonl` are
  therefore unused; they and the #14 code are kept as they are.

### #13 round 2 planned arms — declared on 2026-12-30, before any #13 round-2 run

Variant `attempt2` of #13 has exactly two planned arms, so the Bonferroni k is **2** (k
counts planned arms; a failed arm never lowers it):

1. **Bug arm `step2_vs_state_free_scale0`:** step 2 (`2_scale0_cache`: scale 0 with
   `cache_prompt: true`, after 1a at scale 0 and 1b at scale 1 with caching off, on one
   fresh server) against the state-free scale-0 run.
2. **Healthy control `control_scale0_vs_state_free_scale0`:** `control_scale0` (scale 0, one
   uncached request, then the same request with `cache_prompt: true`, on one fresh server)
   against the same state-free scale-0 run.

- **Not arms:** the record's other comparisons (`step3_vs_state_free_scale1`,
  `step5b_vs_state_free_scale1`, `control_step4_vs_state_free_scale1` and the non-replay
  `lora_effect_scale0_vs_scale1`) are converted to nothing and listed as skipped.
- **Evidence:** each side's request is taken from the record's request trace and its prompt
  from `prompt_token_ids`. A side without `alignment`, or a request without `seed` or
  `n_probs`, is excluded as `missing_evidence`; nothing is filled in.
  Decided on 2027-01-02, before any #13 round-2 run: an arm is also excluded as
  `missing_evidence` when `null_indexes`, `ambiguous_indexes` or `non_finite_indexes` is
  absent or null on either of its sides (an empty list is valid; a gap in the state-free
  scale-0 run excludes both arms).
- **Server:** the attempt-2 settings (`parallel` 1, `cache_ram` 0, `cache_prompt` on,
  `ctx_size` 2048, `batch_size` 1024). The step list cannot express the LoRA scale changes or
  the per-request `cache_prompt`; the converter records both as normalizations.
- **Runs:** `--attempt 2 --runs 1`, fixed commit `58a4a6b49ccc5a8915da562e8f384760c817d8d9`
  on all 48 prompts, bad commit `5a4afd80779ba51166b59986e61a0bfbb9e1a4c6` on `held_out`.
  #14 is on hold and not part of this. (It has since been withdrawn from round 2: see the
  "Withdrawn" note under "#14 round 2 token ids" above.)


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
into `models/` (not in git). We computed each sha256 with `sha256sum`. On 2026-12-19 the two
stories15M_MOE rows were added to `scripts/models.tsv` with these revisions and hashes (copied
from `sha256sum` output). TinyLlama Q4_K_M was already there; Gemma 3 1B Q8_0 is not (only its
Q4_K_M is).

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
