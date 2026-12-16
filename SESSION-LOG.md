# SESSION-LOG.md

Newest entry first. Add one entry per session and name the agent that did the work.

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
