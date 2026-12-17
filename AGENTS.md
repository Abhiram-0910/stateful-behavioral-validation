# AGENTS.md

Rules for every person and coding agent on this project. This file is self-contained: it
assumes no other skills or global rules. Session history belongs in `SESSION-LOG.md`.

## Project

`sbv` starts unmodified `llama-server` processes, sends them identical greedy requests
under different configurations and conversation states, and decides whether any divergence
exceeds measured numerical noise. The results go into a research paper, so a wrong number
is worse than a missing one.

## Stack

Python 3.11 managed by `uv`, the standard library first, Bash for build scripts,
llama.cpp driven over HTTP. No web framework, database, frontend or Python bindings for
llama.cpp.

## Commands

```bash
uv sync                          # install
uv run ruff format .             # format
uv run ruff check --fix .        # lint
uv run mypy                      # typecheck (strict)
uv run pytest                    # unit tests, no engine needed
uv run pytest -m engine          # needs a built llama-server and a model
shellcheck scripts/*.sh          # shell lint
scripts/build_at_commit.sh v1.1.1 cpu
```

Full check before every push:

```bash
uv run ruff format --check . && uv run ruff check . && uv run mypy && uv run pytest && shellcheck scripts/*.sh
```

## Research integrity

- Never invent a result, commit hash, issue number, link or quotation. Open the source and
  copy the value. Write `unverified` when you could not check something.
- Record failures as carefully as successes. A failed build or a negative result is data.
- Never change a threshold, probe or expected value to make a result look better.
- Never fake an engine response outside `tests/`.
- Every stored result carries the engine commit, build flags, model SHA-256, full server
  arguments and seed.

## Engine rules

- The pinned engine is llama.cpp `v1.1.1`
  (`1579b02545274244eb159d204218d8dfab37baf0`). Changing it needs its own pull request.
- Never patch llama.cpp. Fault injection changes input files, never engine source.
- Engine output path: `engines/<first 12 characters of commit>/<backend>/bin/llama-server`,
  with `build-info.json` beside `bin/`. Other code depends on this path.
- Always pass these explicitly, because the pinned server otherwise chooses them itself or
  enables them by default: `--flash-attn on|off`, `--parallel`, `--fit off`,
  `--kv-unified` or `--no-kv-unified`, `--cache-ram`, `--cache-prompt` or
  `--no-cache-prompt`, `--ctx-checkpoints`, `--ctx-size`, `--gpu-layers`, `--device`,
  `--threads`, `--batch-size`, `--ubatch-size`, `--cache-type-k`, `--cache-type-v`,
  `--cache-idle-slots` or `--no-cache-idle-slots`, `--context-shift` or `--no-context-shift`,
  `--cache-reuse`, `--checkpoint-min-step`. `--swa-full` has no negative form at the pinned
  commit: pass it when enabled, and record the value either way.
- Always pass `--log-verbosity 4`. The pinned server logs device selection and layer offload
  at that level and prints neither at its default of 3. It is a fixed argument, not a
  configuration key, and is not part of the configuration ID.
- Start servers with every `LLAMA_*` and `GGML_*` environment variable removed, because
  `LLAMA_ARG_*` fills any flag not given on the command line and `GGML_*` changes kernel
  behaviour. Record the names that were removed, never their values.
- Requests always set `n_predict`, `temperature`, `samplers`, `seed`, `n_probs`,
  `cache_prompt`, `id_slot` and `return_tokens`. With `n_probs` above 0 the server does not
  use its greedy sampler, so greedy decoding is `temperature` 0 with
  `samplers: ["temperature"]`.
- Older engine commits may lack these flags or spell them differently. Check that build's
  `--help`; do not assume.
- Bind servers to `127.0.0.1` on a free port, and stop every process you start.

## Code standards

- Package code in `src/sbv/`, tests in `tests/`, scripts in `scripts/`, documents in `docs/`.
- Type hints on everything; `mypy --strict` passes without `# type: ignore` unless a comment
  gives the reason.
- Functions under about 50 lines, files under about 400. One responsibility per module.
- Standard library before a dependency. A new dependency needs a reason in the PR.
- Raise specific exceptions with a message that names the failing value. Never swallow one.
- Use `logging` in the package; only the CLI prints.
- Comments explain why, not what. No dead code and no commented-out code.
- Tests check behaviour through public functions. Unit tests use no network, GPU or model.
- Bash scripts start with `set -euo pipefail`, quote variables and pass `shellcheck`.

## Git

- `main` is protected. All work arrives by pull request with the `ci` check passing.
- `git pull` before starting. One agent per working tree; a second agent uses its own
  `git worktree`.
- Branches: `feat/…`, `fix/…`, `docs/…`, `chore/…`.
- Conventional commits, imperative mood: `feat: add slot restore to engine runner`.
- Pull requests are squash-merged, so the PR title is also a conventional commit.
- Finished work belongs to the project lead. In a contributor's pull request, do not change
  existing files under `src/`, `tests/`, `configs/`, `docs/tasks/` or `.github/`, unless your
  task's specification names the file. Never edit or remove another person's entry in
  `SESSION-LOG.md`, including when you resolve a conflict. CI checks this.
- Never force-push `main`. Never add AI-attribution trailers to commits.

## Never commit

- `engines/`, `models/`, `runs/` or any GGUF file
- `.env`, tokens, keys, or paths containing a personal username
- Edits to `uv.lock` made by hand

## Definition of done

1. The task's acceptance criteria are met, with pasted command output as evidence.
2. The full check passes.
3. `SESSION-LOG.md` has a new entry at the top naming the agent, and `TODO.md` is current.
4. The author has read the whole diff and can explain it.
