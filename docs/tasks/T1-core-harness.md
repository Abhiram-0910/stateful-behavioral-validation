# T1: Core harness

**Owner:** Abhiram · **Branch:** `feat/core-harness`

## Goal

`sbv run` starts an unmodified `llama-server` from a config file, sends greedy requests and
records every token with its top-k log-probabilities. Probes, statistics and paper results
all read these records.

## Build

1. **Engines.** Build llama.cpp `v1.1.1` for CPU and CUDA with
   `scripts/build_at_commit.sh`. Do not extend the script for old commits; T2 owns that.
   Vulkan is out of this task: on the acceptance laptop the only Vulkan device is
   `llvmpipe`, a CPU renderer, so a Vulkan run would not test a GPU backend.
2. **Models.** `scripts/download_models.sh`, driven by a manifest of model, quantization,
   Hugging Face repo, pinned revision, filename and SHA-256. Cover TinyLlama-1.1B-Chat,
   Qwen2.5-1.5B-Instruct and Llama-3.2-3B-Instruct at F16, Q8_0 and Q4_K_M. Open each
   source before listing it. Where no F16 file exists, document the conversion. Download
   only TinyLlama Q4_K_M for this task.
3. **Configuration.** Typed, immutable, loaded from TOML and expanded into a matrix. Every
   setting under "Engine rules" in `AGENTS.md` is explicit. Missing or unknown keys are
   errors. Each configuration has a stable ID derived from its content.
4. **Engine runner.** Free local port, start, health wait, clean stop on success, error and
   Ctrl+C. Completion, tokenize, and slot save, restore and erase. Timeouts everywhere.
   Server logs kept per run.
5. **Run store.** Append-only JSONL. Each record holds configuration ID, prompt token IDs,
   generated token IDs, top-k log-probabilities, state events, seed, engine commit, binary
   and model SHA-256, full server arguments and a record digest. Interrupted runs resume
   without duplicates or gaps; a half-written last line is detected.
6. **CLI.** `sbv run <config.toml>`, with `--dry-run` to print the exact server commands,
   and `sbv report <run>` for a plain summary. No verdicts yet.
7. **Tests.** Against a fake HTTP server: health delay, timeout, crash during a request,
   malformed reply, resume after interruption, process cleanup.

## Acceptance criteria

- [ ] CI is green
- [ ] TinyLlama Q4_K_M runs on CPU and CUDA; both write traces with top-k log-probabilities
- [ ] The server log proves the CUDA run used the RTX 4050
- [ ] The `vulkaninfo` device list is recorded, and `llvmpipe` is reported as a limitation.
      No Vulkan engine is built or run
- [ ] The same configuration run twice is compared token by token and reported as found
- [ ] Killing and restarting a run yields one complete record set
- [ ] No `llama-server` process remains after success, failure or Ctrl+C
- [ ] Every result traces to commit, flags, model hash and seed

## Not in this task

Probes, fault injection, statistics, verdicts and old-commit builds.
