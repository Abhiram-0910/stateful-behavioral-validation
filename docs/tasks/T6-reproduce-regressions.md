# T6: Reproduce historical regressions

**Owner:** Shiva · **Branch:** `feat/regression-repros` · **Starts after T2 is merged**

## Goal

Show that known bugs really produce wrong output on the buggy commit and not on the fixed one.
The paper needs at least 5 of these from at least 2 kinds of state. Five known candidates are
thought to give wrong output through `llama-server` with a small model, so there is no slack yet.

## Build

1. **Reproduction scripts.** `regressions/<id>/repro.py` for each candidate, standard library
   plus the merged `sbv` package (`sbv.server.Server`, `sbv.client.Client`). Arguments:
   `--server-bin`, `--model`, `--out`. Each writes the raw requests and replies as JSON.
2. **The test inside each script.** On the same binary, compare the stateful sequence with a
   state-free run: a fresh server given the same prompt token IDs in one request, with prompt
   caching off. Greedy decoding, fixed seed. Report the first divergent token and the
   log-probability difference.
3. **Order of work.** #10 busy slot, #1 SWA checkpoint, #9 LoRA prompt cache, #3 failed restore,
   then #6 K-shift.
4. **Runs.** Buggy and fixed commit, 3 fresh runs each, on CPU.
5. **More candidates.** Find at least 3 more regressions that give wrong output, are reachable
   over HTTP and work with a model of about 1.5B parameters or less. Add them to
   `docs/regressions.md` and build both commits.
6. **Results.** `docs/regression-results.md`: one row per candidate and commit with divergent
   runs out of 3, first divergent token, and the exact command.

## Rules for calling something reproduced

- `reproduced`: the buggy commit diverges from its own state-free run in 3 of 3 runs, and the
  fixed commit in 0 of 3.
- Anything else is `partly reproduced` or `not reproduced`, with the numbers. Both are valid
  results. Never change a prompt until it "works" without recording every attempt.
- If tokens match and only log-probabilities differ, say so. That is not `reproduced`.

## Known traps

- #1 needs a model with sliding-window attention, such as Gemma 3 1B. TinyLlama cannot show it.
  Add the model to `scripts/models.tsv` with its pinned revision and SHA-256.
- #6: at commit `01612b74090d` there is no `--no-kv-unified` flag, and the server forces a
  unified cache unless the environment variable `LLAMA_SET_ROWS=1` is set. `sbv` removes
  `LLAMA_*` variables on purpose. Add an explicit `extra_env` argument to `sbv.server.Server`,
  with a test, and record what was set. This is the only change allowed under `src/`.
- Old commits accept fewer flags. Read that build's `--help`.

## Acceptance criteria

- [ ] All 5 candidates attempted, with raw output kept outside git and summarised in the results
- [ ] Every `reproduced` claim meets the rule above and can be rerun with one command
- [ ] At least 3 new candidates, both commits built, every hash 40 characters and checked
- [ ] CI is green

If the total falls short of 5, report that plainly. It decides what the paper can claim.
