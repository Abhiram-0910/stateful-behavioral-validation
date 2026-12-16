# SESSION-LOG.md

Newest entry first. Add one entry per session and name the agent that did the work.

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
