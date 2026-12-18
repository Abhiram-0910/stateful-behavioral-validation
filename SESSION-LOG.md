# SESSION-LOG.md

Newest entry first. Add one entry per session and name the agent that did the work.

## 2026-12-18 — T7 step 5, repro #13, #16 and #17 — *Claude Code (Opus 5.5)*

**Done**
- Merged `upstream/main` (`f23fdff`, PR #6) into `feat/new-regressions`; `SESSION-LOG.md`
  conflict resolved keeping every line of both sides, ours on top.
- `regressions/13/repro.py`: the recipe from upstream's `test_lora.py`, on `common.py`
  unchanged; margin side with `greedy_params()` and seed 42, state-free baselines, step-4
  healthy control, and a separate test-exact side. 3 runs each on bad and fix.
- `regressions/16/repro.py`: context shift on Gemma 3 1B Q8_0 with a commit-compatible argv
  (10 modern flags dropped; listed in the doc). Turn 2 reuses the kept tokens after one logged
  shift; state-free replay; healthy control reusing unshifted KV.
- `regressions/17/repro.py`: the conversation from the script attached to PR #24411, sent as
  token ids via `/apply-template` and `/tokenize`; attempt 1 `--cache-ram 0`, attempt 2
  `--cache-ram 8192`, 3 runs each on bad and fix.

**Found**
- #13 is **not reproduced** on the pre-declared side (step 3): 0/3 bad, 0/3 fix.
- Step 2 diverges 3/3 on bad (`cache_n` 46, scale-1 KV reused at scale 0) and 0/3 on fix;
  step 5b likewise. Both are post-hoc, not the verdict. The upstream test fails 5 assertions
  on bad and passes on fix (3/3 each).
- #16 is **not reproduced** by the T6 rule: bad 3/3 (idx 0, margins 2.97/2.38) but fix also 3/3
  (idx 5, margins 0.07/0.24, pre-divergence diff 0.51). Control 0/3 on both. A state-free replay
  is not equivalent after any context shift, so this method cannot separate the bug from a
  correct shift. Both sides generate degenerate text.
- The 2025-03 server reports no `timings.cache_n`; reuse recorded as derived from `prompt_n`.
- #17 is **not reproduced** in either attempt: 0/3 bad, 0/3 fix, difference `0`. A checkpoint
  was restored on the final re-send on both commits (`cache_n` 1629 of 1634) and both returned
  "pineapple". In attempt 2 the RAM cache was enabled but never used (one slot, one
  conversation, `--no-cache-idle-slots`).
- None of the three meets the T6 rule. #13 does at steps 2 and 5b, but those were chosen
  after seeing the data.

**Next** — Rohan decides whether to run a new attempt for #13 with step 2 declared in
advance, a different design for #16, and a larger or Gemma 4 model for #17; then #14, #18.

## 2026-12-18 — T7 step 4, builds and models — *Claude Code (Opus 5.5)*

**Done**
- Builds with `SBV_JOBS=2 scripts/build_at_commit.sh <commit> cpu`, one at a time; hashes
  extracted from `docs/regressions-new.md` by script. All 10 commits of #13, #16, #17, #18
  and #14 built; none failed. Results and every `build-info.json` are in "Build status".
- #13 recipe from `tools/server/tests/unit/test_lora.py::test_lora_global_change_clears_slot_cache`
  at the fix commit, added to the #13 entry.
- Models downloaded to `models/` and hashed with `sha256sum`: stories15M_MOE F16 and its LoRA,
  Gemma 3 1B Q8_0; TinyLlama Q4_K_M re-hashed. Table in "Models". `scripts/models.tsv` unchanged.

**Found**
- The upstream #13 test uses `ggml-org-dev/stories15M_MOE` and no `--lora-init-without-apply`;
  the doc had `ggml-org/stories15M_MOE`. Both repos report identical LFS hashes.
- All downloaded hashes match the LFS sha256 that Hugging Face reports.
- #14 (2024) builds CMake target `server`; the script installs it as `bin/llama-server`. Its
  `--help` (`docs/regressions-new/help/14-*.txt`) accepts only `--parallel`, `--ctx-size`,
  `--threads` and `--batch-size` of the flags `AGENTS.md` requires.
- Shiva's PR #6 is merged upstream (`f23fdff`); this branch is not rebased on it.
- `gh pr edit` fails with a Projects (classic) GraphQL error; the PR body was set with
  `gh api -X PATCH .../pulls/15 -F body=@<file>` instead.

**Next** — builds of #15, #19, #20; then repro scripts on top of the merged PR #6.

## 2026-12-18 — T7 steps 1–3, new regression candidates — *Claude Code (Sonnet 5.5)*

**Done**
- `docs/regressions-new.md`: 8 candidates (#13–#20) and the rejected PRs with reasons, from
  `gh` searches of merged PRs, closed issues and file history. Nothing built or reproduced.
- Checked against GitHub: every 40-character hash resolves, each fix is its PR's merge commit,
  each bad commit is its only parent, and no PR repeats one of #1–#12.

**Found**
- All 8 fixes are already in `v1.1.1`.
- No model is confirmed for 7 of the 8; only #13 has a report with a small model.
- #18 and #20 have no report of wrong text, only the code path. Four candidates are from
  2024, so their HTTP API differs from the one `sbv` uses.

**Next** — Rohan reviews the list, then a draft PR (T7 says stop here) and builds, starting
with #13, #14, #16 and #18.

## 2026-12-18 — T6 wrap-up (`#6` clean control, `#1` Gemma 3 1B, `#9` LoRA scale 64, `docs/regression-results.md`) — *Antigravity*

**Done**
- Candidate `#6` (`PR #14742`): Documented from `01612b74090d:src/llama-kv-cache-unified.cpp:1255-1267` why stream-0 `(b)` also diverged (empty `s=1` overwrote `data[0..255]` with `0`), added a no-shift multi-stream control (`parallel=2, ctx_size=1024, id_slot=1` vs `parallel=1, ctx_size=512, id_slot=0`, `0` context shifts logged), and ran `runs/repro-6-v2/` (3/3 buggy diverge on `(a)` and `(b)` while clean control is `0/3` at `0.0`; 3/3 fixed match `0.0` across `(a)`, `(b)`, and control).
- Candidate `#1` (`PR #30666`): Verified ungated `ggml-org/gemma-3-1b-it-GGUF` (`gemma-3-1b-it-Q4_K_M.gguf`, `806058240` bytes, rev `f9c28bcd85737ffc5aef028638d3341d49869c27`, SHA-256 `8ccc5cd1f1b3602548715ae25a66ed73fd5dc68a210412eea643eb20eb75a135`), reverted `scripts/models.tsv` in PR #6 for CI (exact row in `docs/regression-results.md`), updated `regressions/1/repro.py` (with `add_special=False` default + healthy checkpoint control `(b)` + `n_swa` and checkpoint log counts), confirmed `n_swa = 512` and checkpoint creation/restoration/erasure in logs, and ran `runs/repro-1-gemma3/` (`3/3` idx-0 divergence `108` vs `67107` on buggy `7951f601e894`; `0/3` at `0.0` on fixed `f174553e1621`; healthy control `0/3` on both).
- Candidate `#9` (`PR #32434`): Preserved Attempt 1 (`runs/repro-9/`, `"not reproduced at output level; fix visible in cache_n"`), added `--lora-scale` and `--ignore-eos` (default unchanged), swept `1.0..64.0` on `3574df84b776`, and ran Attempt 2 at `--lora-scale 64.0 --ignore-eos` (`runs/repro-9-v2/`: `3/3` idx-1 divergence `29966` vs `13` on buggy `3574df84b776`; `0/3` token divergence on fixed `52975342ff6b` and `0/3` on control `(b)`).
- Added `docs/regression-results.md` covering all runs, commands, margins, provenance hashes, and noting new candidates moved to T7 (Rohan).
- Left `scripts/models.tsv` and protected `tests/unit/test_models_manifest.py` unchanged so CI stays green; previously, `test_manifest_row_is_pinned[gemma-3-1b-it-Q4_K_M]` passes while `test_manifest_covers_every_model_at_every_quantization` fails until the project lead updates the allowed model list in `tests/unit/test_models_manifest.py`.

## 2026-12-18 — T6 Candidate #6 reproduction (`regressions/6/repro.py`) — *Antigravity*

**Done**
- Added `regressions/6/repro.py` reproducing Candidate #6 (`PR #14742`: multi-stream K-shift overwrites stream 0 and leaves streams > 0 unshifted) using commit-compatible 2025 server flags (`LLAMA_SET_ROWS=1`, `--parallel 2 --ctx-size 512` with `--kv-unified` and `--no-context-shift` omitted) against single-stream `--parallel 1 --ctx-size 256` control `(c)`.
- Triggered 1 context shift (`n_keep=1, n_discard=127`) on Turn 1 (`253 -> 256` tokens) and ran a multi-token suffix continuation on Turn 2 (`n_predict=128`, forcing fresh compute graph allocation past `#14482` graph-reuse) across 3 fresh runs on buggy `01612b74090d` and 3 fresh runs on fixed `d6fb3f6b49b2`:
  - Buggy `01612b74090d`: both multi-stream slot 1 `(a_vs_c)` and multi-stream slot 0 `(b_vs_c)` diverged 3/3 at token `0` (`450` vs `305`, `baseline_top1_minus_top2_margin=1.996336` for `(a)`; `450` vs `13`, `baseline_top1_minus_top2_margin=1.996336` for `(b)`).
  - Fixed `d6fb3f6b49b2`: both `(a_vs_c)` and `(b_vs_c)` matched 3/3 bit-for-bit across all 128 tokens (`tokens_match=true`, `max_same_token_logprob_diff_before_divergence=0.0`).

## 2026-12-18 — T6 Candidate #1 check (`regressions/1/repro.py`, not reproduced on TinyLlama) — *Antigravity*

**Done**
- Added `regressions/1/repro.py` testing Candidate #1 (`PR #30666`: SWA checkpoint invalidation logic) with `--ctx-checkpoints 8 --checkpoint-min-step 1 --cache-ram 0` and the 4-step `P[:2]` / `U[:5]` / `P[:1]` / `P[:2]` prompt sequence on TinyLlama-1.1B Q4_K_M across 3 fresh runs on buggy `7951f601e894` and 3 fresh runs on fixed `f174553e1621`.
- Recorded **not reproduced** on TinyLlama (`reproduced=false`, `checkpoints_created_in_log=0`, `tokens_match=true`, `max_same_token_logprob_diff_before_divergence=0.0` across all 3 buggy and 3 fixed runs): confirmed in `tools/server/server-context.cpp` lines 3993-3996 at `7951f601e894` that `do_checkpoint` requires `ctx_tgt_seq_rm_type == FULL/RS || n_swa > 0`, whereas TinyLlama has `n_swa=0` and partial `seq_rm` support, and `scripts/models.tsv` contains no SWA/hybrid model.

## 2026-12-18 — T6 Candidate #3 reproduction (`regressions/3/repro.py`) — *Antigravity*

**Done**
- Added `regressions/3/repro.py` reproducing Candidate #3 (`PR #27530`: failed slot restore leaves dirty K/V data that corrupts subsequent inference) with `--kv-unified --flash-attn off --parallel 2 --ctx-size 1024`, overwriting `[4096 : len - len // 4]` of `slot0.bin` with `0xff`, verifying `POST /slots/0?action=restore` HTTP 400 failure and comparing subsequent `id_slot=1` completions against clean restore `(b)` and state-free `(c)` controls.
- Ran 3 fresh trials each on buggy `a1de614ba37d` and fixed `08618ff8e735`:
  - Buggy `a1de614ba37d`: `(a)` corrupted restore returned HTTP 400 and diverged 3/3 vs `(c)` at token `0` (`788` vs `12613`, `baseline_top1_minus_top2_margin=0.303756`, `baseline_token_logprob_on_stateful=null`); `(b)` clean restore returned HTTP 200 and matched `(c)` 3/3 (`0.0`).
  - Fixed `08618ff8e735`: `(a)` corrupted restore returned HTTP 400 and matched `(c)` 3/3 (`max_same_token_logprob_diff_before_divergence=0.0`); `(b)` clean restore returned HTTP 200 and matched `(c)` 3/3 (`0.0`).

## 2026-12-18 — T6 Candidate #9 reproduction (`regressions/9/repro.py`) — *Antigravity*

**Done**
- Added `regressions/9/repro.py` reproducing Candidate #9 (`PR #32434`: RAM prompt cache restores KV computed under mismatched LoRA scale) using TinyLlama-1.1B Q4_K_M and a deterministic minimal valid GGUF v3 LoRA adapter (`blk.{0,4,10,16}.attn_q.weight`, rank 4) generated via Python `struct` with `--lora --lora-init-without-apply`.
- Verified active LoRA effect (`lora_effect_scale0_vs_scale1`: diverges at token `35`, `29881` vs `299`) and ran 3 fresh trials each on buggy `3574df84b776` and fixed `52975342ff6b`:
  - Buggy `3574df84b776`: case `(a)` restored mismatched `scale=0` RAM cache (`a_cache_n=139`) while running `scale=1`, diverging 3/3 vs `(c)` at token `35` (`29881` vs `299`, `baseline_top1_minus_top2_margin=0.032409`, `max_same_token_logprob_diff_before_divergence=0.082838`); case `(b)` control had `b_cache_n=0` and matched `(c)` 3/3 (`0.0`).
  - Fixed `52975342ff6b`: rejected the mismatched RAM cache entry (`a_cache_n=1`, BOS only) and kept matching `(b)` cache (`b_cache_n=139`); under `cache_prompt` batch-size/BOS split on TinyLlama `Q4_K_M`, `(a)` still diverged 3/3 at token `17` (`414` vs `269`, `baseline_top1_minus_top2_margin=0.477373`) and `(b)` diverged 3/3 at token `35` (`29881` vs `299`, `baseline_top1_minus_top2_margin=0.032409`).

## 2026-12-17 — T6 Candidate #5 reproduction (`extra_env` + `regressions/5/repro.py`) — *Antigravity*

**Done**
- Added optional `extra_env: Mapping[str, str] | None = None` to `Server.__init__` in `src/sbv/server.py` (merged over `child_env(os.environ)` only when provided) and unit test `test_extra_env_reaches_subprocess_and_preserves_existing_env` in `tests/unit/test_server.py`.
- Added `regressions/5/repro.py` testing Candidate #5 (`PR #28498`: KV cache rotation mismatch on slot save/restore with `-ctk q8_0 -ctv q8_0 -fa on` and `LLAMA_ATTN_ROT_DISABLE=1`), capturing raw restore HTTP status/body, `timings.cache_n`, `a_vs_c` and `b_vs_c` comparisons via `regressions.common.compare_runs`, persistent server logs, and SHA-256/`build-info.json` provenance.
- Verified in server logs that TinyLlama 1.1B (`head_dim = 64`) activates KV rotation cleanly (`attn_rot_k = 1, attn_rot_v = 1` on `e5983d67043b`; `n_rot_k = 64, n_rot_v = 64` on `210791069bf5`) and disables it (`0`) when `LLAMA_ATTN_ROT_DISABLE=1`.
- Ran 3 fresh trials on buggy `e5983d67043b` (`a` restore HTTP 200, `cache_n=242`, `a_vs_c` diverged 3/3 at token `0`: `4709` vs `29881`, `baseline_top1_minus_top2_margin=1.345601`, `baseline_token_logprob_on_stateful=null`; `b` control diverged 3/3 at token `8`: `29906` vs `29889`, `baseline_top1_minus_top2_margin=0.028332` under `cache_n=242` vs `0` batch split) and 3 fresh trials on fixed `210791069bf5` (`a` restore HTTP 400 with `incompatible key rotation (64 instead of 0)`, `cache_n=0`, `a_vs_c` matched 3/3 with `max_same_token_logprob_diff_before_divergence=0.0`; `b` control diverged 3/3 identically at token `8` with `baseline_top1_minus_top2_margin=0.028332`).

## 2026-12-17 — PR #6 review fixes for Candidate #10 — *Antigravity*

**Done**
- Extracted shared reproduction helpers into `regressions/common.py` (`settings`, `greedy_params`, `completion_to_dict`, `extract_chunk_top_logprobs`, `compare_runs`, `load_provenance`, `run_fresh_trials`) and refactored `regressions/10/repro.py` to run via `uv run python -m regressions.10.repro` with `--runs` and `--bos-prompts`.
- Replaced cross-token log-prob differences with `max_same_token_logprob_diff_before_divergence`, cross-side token log-probs, and top-1 minus top-2 margins at `first_divergence`.
- Added strict SSE error / HTTP / token-count (`>= 128`) assertions, `threading.Lock` mid-generation timing proof (`stream_tokens_when_pin_sent`, `pin_sent_at < last_stream_token_at`), persistent baseline/stateful server logs next to `--out`, and SHA-256/`build-info.json` provenance verification.
- Reran 12 fresh trials (4 commands x 3 runs): default no-shared-BOS gave 3/3 token-2 divergence on `69f201a2051e` and 0/3 on `23b0202a189c` (`max_same_token_logprob_diff_before_divergence=0.0`); `--bos-prompts` gave 3/3 token-2 divergence on `69f201a2051e` and 3/3 token-50 divergence (`349` vs `350`, `baseline_top1_minus_top2_margin=0.002254`) on `23b0202a189c` due to the 1-token shared `BOS` cache entry.

## 2026-12-17 — T6 Candidate #10 reproduction — *Antigravity*

**Done**
- Downloaded `tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf` via `scripts/download_models.sh`.
- Added `regressions/10/repro.py` reproducing Candidate #10 (PR #30295, busy pinned `id_slot` overwritten from RAM prompt cache) on CPU with `sbv.server.Server` and `sbv.client.Client`.
- Ran 3 fresh runs on buggy `69f201a2051e` (3/3 diverged at token 2: `964` vs `1431`, `logprob_diff=0.764645`) and 3 fresh runs on fixed `23b0202a189c` (0/3 diverged, `max_logprob_diff=0.0`).

**Decided**
- Initial run with `add_special=True` on both `story` and `bread` hit a 1-token shared `BOS` cache entry (`cached n_tokens = 1`) that flipped a `0.0195` logprob near-tie at token 50 even on fixed `23b0202a189c`; switched `story`/`followup` tokenization to `add_special=False` (keeping `bread` at `add_special=True`) so the fixed commit isolates PR #30295 cleanly without changing prompt strings.

**Not tested**
- Candidates #5, #9, #3, #1, #6, and new T6 candidates (scoped to #10 only in this step).

## 2026-12-18 — T3 commit 11, scripted replies — *Claude Code (Opus 5.5)*

**Done**
- A complete step may have a `reply`. The next turn's prompt is then the previous prompt ids,
  the reply and the new text, each tokenized without BOS; generated tokens are never
  re-tokenized. A reply on the last turn is refused.
- `cache_n_expected` is the common prefix of the slot tokens and the new prompt, less one
  when it is the whole prompt (`server-context.cpp:4106`, `:4292`). The slot is the last
  prompt and its generated ids less one, empty after a restart, erase or refused restore,
  and the saved tokens after an accepted restore. The existing tests pass unchanged.
- Every turn but the last in `t3-p1-*` and `t3-p4-*` has a reply of 29–36 tokens (real
  `/tokenize`). Each turn records its `reply_text`.
- Reran P1 and P4 on CPU and CUDA, twice each (`runs/t3r-*`), from the working tree that
  became this commit; earlier `runs/t3-*` are kept.

**Found**
- Cross-config `prompt ids differ: 0` in every run (P1 16 comparable turns, P4 8 per pair),
  and `cache_n mismatches: 0`, `not_exercised: 0` everywhere. Each `a`/`b` pair is identical
  in tokens, logprobs and top-k.
- Stateful vs replay, identical pairs: P1 5/18 on CPU and 9/18 on CUDA; P4 5/20 and 10/20.
- With shared prompts the turn after the accepted payload fault diverges from its replay
  exactly as `p5-erase` and `p5-restart` do, on CPU and CUDA. The token-0 divergence seen
  on CUDA without replies is not seen here. No claim is made about the cause.

**Next** — PR #4 marked ready for review; Abhiram reviews.

## 2026-12-17 — T3 commits 6–10 and acceptance — *Claude Code (Opus 5.5)*

**Done**
- Merged `origin/main` (`3393fa7`, no rebase). `f4407cb` refuses a save between a corrupt step
  and its restore. `a2e797a` slot-file corruption, `1b337c7` evidence from the server log,
  `4c011a7` stateful-vs-replay and cross-config report sections, `4f529a2` the six
  `configs/t3-*.toml` files with unit and engine tests. CI green on each commit.
- Changes from the plan's file lists: token comparison moved to `src/sbv/tally.py` to keep
  `report.py` under 400 lines; `tests/fixtures/` holds the real log excerpts.
- P2 sized with the real `/tokenize`: 234, 165 and 38 new tokens; `p5-fault-partial` has a
  6-token prompt, so its offset is −3084.
- The `t3-*-a`/`-b` runs were made at `4c011a7` with the commit-9 configs in the working tree;
  `sbv_source_sha256` is the same as at `4f529a2`.

**Found** — TinyLlama Q4_K_M, CPU and CUDA (RTX 4050, 23/23 layers offloaded)
- All 12 runs (`p1 p2 p4` × `cpu cuda` × `a b`) complete with no error record. Each `a`/`b`
  pair is identical in tokens, logprobs and top-k (P1 2306 and 2402, P2 896 and 896, P4 2271
  and 2656 tokens on CPU and CUDA).
- Every expected mechanism was exercised: `not_exercised: 0` and `cache_n mismatches: 0` in
  every run. P2 split the batch on turn 1 and shifted context on turn 2 in both K types; the
  replays logged the same shift.
- Stateful vs replay, identical pairs: P1 6/18 on CPU and 14/18 on CUDA; P2 3/4 on both; P4
  4/20 on CPU and 14/20 on CUDA. All first-divergence margins are below 0.3. No claim is
  made about the cause.
- Slot faults, the same on CPU and CUDA under both FA values: the header fault (offset 0,
  113 → 142) and the partial fault (offset 132760, 1 → 254) are refused with
  `Unable to restore slot: No available space in KV cache or invalid slot save file`; the
  payload fault (last byte, offset 293651, 185 → 70) is accepted. On CUDA its following turn
  diverges from its replay at token 0, while the uncorrupted `p5-erase` and `p5-restart`
  replays are identical.
- T1 still gives identical 1776/1776 (CPU) and 1840/1840 (CUDA) against `runs/cpu-a` and
  `runs/cuda-a`.
- `sbv` killed with SIGKILL after the save in `p5-erase`: no `llama-server` left, the resume
  completed 32/32 with no torn line and is identical to `runs/t3-p1-cpu-a`.

**Next** — Abhiram reviews draft PR #4.

## 2026-12-16 — T3 commits 2–5, stopped at the review checkpoint — *Claude Code (Opus 5.5)*

**Done**
- Draft PR #4. `245fe2e` case steps, `e18b164` prompt timings with `n_keep`/`n_discard`,
  `d6369b6` steps with token-id continuation, `697e1b8` state-free replay and `kind` in the
  report. CI green on each commit.
- Changes from the plan's file lists: `src/sbv/errors.py` holds `ConfigError` and `ProbeError`,
  so `cases.py` and `config.py` do not import each other; client slot calls return both counts
  (`n_written`, `n_read`), which the events need. `corrupt` raises `ProbeError` until commit 6.

**Found** — CPU, TinyLlama Q4_K_M, `p1-chat` with flash attention off and on, from a scratch
config that is not committed (`runs/t3-smoke-p1`)
- `cache_n == cache_n_expected` on turns 1 and 2: 44 and 132 in both configurations. Turn 1
  with flash attention off ended on `eos` at its 64th token, and turn 2 still matched.
- Replay of turn 1 diverges from its stateful turn at token 2 (FA off) and token 4 (FA on).
  Turn 2 has identical tokens in both; logprobs differ at 62/64 and 16/16. No claim is made
  about the cause.
- `sbv report runs/cpu-a --compare runs/cpu-b` still gives identical 1776/1776.

**Next** — Abhiram reviews the checkpoint; commit 6 waits for the go-ahead.

## 2026-12-16 — PR #2 review fixes — *Antigravity*

**Done**
- Updated `scripts/build_at_commit.sh` to fail early when an unsupported GPU backend (`cuda` or `vulkan`) is requested at an older commit and to record full `opt_args` + `backend_args` + `extra_args` in `build-info.json` (`cmake_args`).
- Updated `docs/regressions.md` for all PR #2 review items: added `Reachable through llama-server` column and code-verified reasons across all 12 entries, marked Candidate #4 (`LLAMA_STATE_SEQ_FLAGS_ON_DEVICE`) and Candidate #11 (`q->ne[3] > mask->ne[3]`) as not reachable via `llama-server`, updated Candidate #6 flags (`LLAMA_SET_ROWS=1`, default context shift) and verified 40-char hash (`d6fb3f6b49b27ef1c0f4cf5128e041f7e7dc03af`), noted Candidate #11 is still present in `v1.1.1`, and replaced `unverified` with `none linked` for PRs without linked issues.

## 2026-12-16 — T1 commits 9–11 and acceptance — *Claude Code (Sonnet 5.5)*

**Done**
- `aa9b060` `sbv report` with run comparison, `c4935d2` CPU and CUDA configs and engine-marked
  tests, `197c74f` Vulkan removed from the T1 spec and plan.
- Built the CUDA engine (`-DCMAKE_CUDA_ARCHITECTURES=89`, toolkit 13.3.73) and ran every
  acceptance command from clean commit `197c74f`. Output is in PR #1.

**Found** on this laptop, TinyLlama Q4_K_M, 8 cases, flash attention off and on, 2 repeats
- CPU run twice: identical 1776/1776 tokens, logprobs and top-k identical.
- CUDA run twice: identical 1840/1840 tokens, logprobs and top-k identical.
- A CPU run killed with SIGKILL after its first record and resumed is identical to the
  uninterrupted run.
- CPU against CUDA: 18 of 32 pairs diverge in tokens. No claim is made about the cause.
- 0 greedy violations, 0 non-finite logprobs and 0 truncated turns in both backends. 4
  ambiguous tokens, in the CPU flash-attention-on configuration.
- `tokens_cached` in the `/completion` reply is `slot.prompt.n_tokens()`
  (server-context.cpp:2432), the size of the slot after generation. It is 69 for a 6-token
  prompt and 64 generated tokens in a fresh process with `--no-cache-prompt`. It does not
  measure prompt-cache reuse.

**Limitation** — no usable Vulkan device under WSL, so no Vulkan engine was built or run.
`vulkaninfo --summary`, devices section:

```
Devices:
========
GPU0:
	apiVersion         = 1.4.354
	driverVersion      = 26.2.4
	vendorID           = 0x10005
	deviceID           = 0x0000
	deviceType         = PHYSICAL_DEVICE_TYPE_CPU
	deviceName         = llvmpipe (LLVM 22.1.2, 256 bits)
	driverID           = DRIVER_ID_MESA_LLVMPIPE
	driverName         = llvmpipe
	driverInfo         = Mesa 26.2.4-1ubuntu1~26.04.1 (LLVM 22.1.2)
	conformanceVersion = 1.3.1.1
	deviceUUID         = 6d657361-3236-2e32-2e34-2d3175627500
	driverUUID         = 6c6c766d-7069-7065-5555-494400000000
```

## 2026-12-16 — T1 pre-runner fixes and commit 8 — *Claude Code (Sonnet 5.5)*

**Done** (each pushed with CI green)
- `d965a39` non-finite logprobs kept as null, with `non_finite_indexes`
- `078a13b` resume refused on changed `sbv_source_sha256`, `sbv_git_commit`, `sbv_git_dirty`
- `8a29901` `flock` on the run directory
- `4407f6c` raw body of a `MalformedResponse` saved under `logs/`
- `e8979b5` `truncated` recorded per turn
- `c63d6d4` runner and `sbv run` (commit 8)

**Checked, not acceptance evidence**
- CPU engine built. A two-case smoke run of `c63d6d4` on it (TinyLlama Q4_K_M, 16 tokens)
  wrote two ok records: `capital` exact, `japanese` utf8_gaps at indexes 1 and 2.
- No conflict between plan and engine found so far.

**Limitation**
- `vulkaninfo --summary` shows one device: `llvmpipe (LLVM 22.1.2, 256 bits)`,
  `PHYSICAL_DEVICE_TYPE_CPU`, Mesa 26.2.4-1ubuntu1~26.04.1. No Vulkan engine was built or run.

**Incomplete** — stopped at a usage limit. Remaining work is listed in `TODO.md`. A CUDA build
was started in the background and had not reported a result when the session stopped.

## 2026-12-16 — T1 commits 6–7 — *Claude Code (Sonnet 5.5)*

**Done**
- Rejected server settings that llama-server would choose for itself; `--log-verbosity 4` as
  a fixed argument; HTTP client with token/probability alignment; append-only run store with
  resume. Stopped before the runner, as planned.

**Decided** (approved by Abhiram)
- Alignment follows llama.cpp's own `validate_utf8`, ported, not UTF-8 validity. A missing
  `completion_probabilities` key and trailing tokens without an entry are accepted only when
  `content` contains U+FFFD.

**Verified beyond the unit tests** (one-off scripts, not committed)
- The port matched the compiled v1.1.1 function on 467,844 inputs, and alignment matched a
  brute-force enumeration of assignments on 300,000 random replies.
- The client ran against an unmodified v1.1.1 CPU build with TinyLlama Q4_K_M: completion,
  the missing-key case, and slot save, erase and restore.
- A process appending records was sent SIGKILL 40 times and resumed each time with no gap,
  duplicate or digest failure.

**Incomplete** — two open questions, see `TODO.md`. CUDA and Vulkan are still untested.

## 2026-12-16 — T1 commits 1–5 — *Claude Code (Sonnet 5.5)*

**Done**
- Model manifest and download script (TinyLlama Q4_K_M downloaded and hash-checked), typed
  configuration, provenance, fake server, llama-server lifecycle. Draft PR #1.
- SIGINT handler and `git_state()` for `sbv_git_dirty`. The manifest field, `generated_text`
  and the report's LIMITATION line belong to later commits and are not written yet.

**Hit** — two places where the T1 plan conflicts with llama.cpp `1579b02`. Stopped before
commit 6 for a decision; neither has been worked around.
- Alignment rule 2 requires a completing entry's `bytes` to be valid UTF-8. The server's
  `validate_utf8` (server-common.cpp:1121) does not check continuation bytes: compiled and
  run on the pieces `E3`, `61`, `62`, it skips two tokens and emits bytes `E3 61 62`.
  Separately, the reply has no `completion_probabilities` key when every token was skipped
  (server-task.cpp:351): reproduced on a CPU build with `n_predict` 1 and a logit bias onto
  `<0xE3>`. The plan would record both as `MalformedResponse`.
- `LLAMA_LOG_INFO` maps to TRACE (common/log.cpp:551), above the default verbosity, so the
  planned grep for `using device` and `offloaded` cannot match. On a CPU build, another line
  from the same macro (`model buffer size`) appeared 0 times by default and 46 times with
  `--log-verbosity 4`.

**Not tested**
- CUDA and Vulkan builds. `nvcc` is not installed.

## 2026-12-16 — T2 regression catalogue and historical build script — *Antigravity*

**Done**
- Catalogued and verified 12 state-dependent `llama.cpp` regressions across all 6 state categories in `docs/regressions.md` (`gh issue view`, `gh pr view`, and `git show --stat` for every fixing and buggy parent commit).
- Extended `scripts/build_at_commit.sh` to detect available CMake options (`GGML_CUDA`/`LLAMA_CUDA`/`LLAMA_CUBLAS`, `GGML_VULKAN`/`LLAMA_VULKAN`, `LLAMA_BUILD_TESTS`, `LLAMA_BUILD_SERVER`/`LLAMA_SERVER`, `LLAMA_USE_PREBUILT_UI`, `LLAMA_OPENSSL`/`LLAMA_SERVER_SSL`, `LLAMA_CURL`) and server binary targets (`llama-server` vs `server`, `bin/` vs root).
- Verified `SBV_JOBS=2 scripts/build_at_commit.sh v1.1.1 cpu` and ran CPU build trials (both buggy parent and fixing commit) for Candidates #1 (PR #30666), #3 (PR #27530), and #6 (PR #14742); all 7 builds succeeded cleanly without patching `llama.cpp`.

**Decided**
- Selected 10 wrong/divergent-output candidates and 2 error/halt-only candidates (#2 / PR #32309 and #8 / PR #17000) to stay within the <= 2 crash/error limit while covering all 6 state categories.
- Rejected single-prompt / non-stateful bugs (e.g., #30580 perf-only SWA reprocessing threshold without output divergence, and #29314 single-call kernel unit failure) in favor of multi-turn, slot-state, and multi-sequence regressions.

**Hit**
- `v1.1.1` Vulkan built (`llvmpipe (LLVM 22.1.2, 256 bits)` software driver in WSL2; recorded as a limitation per `SETUP.md`).
- `cuda-toolkit-12-8` apt install timed out on the 464 MB `libcublas-12-8` package over slow network (`nvcc` not yet installed); deferred so T2 PR is not blocked.

**Not tested**
- CUDA `v1.1.1` build and historical commit trials on CUDA/Vulkan (`cpu` backend used for all 3 historical commit pairs).

## 2026-12-16 — Repository foundation — *Claude (chat)*

**Done**
- Package skeleton, CI, pull request template, project documents, engine build script.

**Decided**
- Pin llama.cpp `v1.1.1`, because a named release is easier to cite than a nightly build.
- TOML configuration, because `tomllib` avoids a YAML dependency.

**Not tested**
- CUDA and Vulkan engine builds. Only the CPU build was run.

<!-- Template

## YYYY-MM-DD — goal — *agent*

**Done** · **Decided** (with the reason) · **Hit** (problems) · **Incomplete**
-->
