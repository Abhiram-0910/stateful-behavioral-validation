# T7: Find and reproduce new regressions

**Owner:** Rohan · **Branch:** `feat/new-regressions` in Rohan's fork · **Starts now**

## Why

The paper needs at least 5 historical regressions that our method catches on the buggy commit
and not on the fixed one (decision D8). T2 found 12 candidates, and only about 6 of them fit.
If even one of those fails, the paper misses its target. This task finds more, independently of
T6, so the result does not depend on one list.

## Build

1. **Search.** Look through merged llama.cpp pull requests and issues (github.com/ggml-org/llama.cpp)
   for bugs where the server returned **wrong text, not a crash or an error message**. Good search
   words: KV cache, prompt cache, slot, context shift, save/restore, checkpoint, n_past,
   wrong output, garbage, regression. Look first at fixes in `tools/server/` and
   `src/llama-kv-cache*`.
2. **Filter.** Keep a candidate only if all of these hold, and write down how you checked each:
   - The fix is merged, and its fixing commit and the parent of that commit are both known as
     40-character hashes, copied from GitHub, never typed.
   - It can be triggered through `llama-server` over HTTP, with no code change and no
     special build.
   - It shows with a model of about 1.5B parameters or less on CPU, or on a 6 GB GPU. The models
     in `scripts/models.tsv` come first.
   - It is not already one of #1 to #12 in `docs/regressions.md`.
3. **Record.** Put each kept candidate in a new file, `docs/regressions-new.md`, numbered from
   #13, with the same fields as `docs/regressions.md` (issue, fixing PR, both commits, kind of
   state, symptom, flags, steps, reachability, confidence). Do not edit `docs/regressions.md`;
   Shiva's branch changes it. Also list the candidates you rejected, with the reason.
4. **Build.** Build the buggy and fixed commit of each kept candidate with
   `scripts/build_at_commit.sh <commit> cpu`. Record failures with the exact error.
5. **Reproduce.** When Shiva's PR #6 is merged, write `regressions/<id>/repro.py` with the shared
   `regressions/common.py`, exactly as in `docs/tasks/T6-reproduce-regressions.md`: same rules for
   "reproduced", 3 fresh runs per commit, a healthy-state control, margins at every divergence,
   both sides saved in full.

## Rules

- Same research rules as everyone: `AGENTS.md`, section "Research integrity". `unverified` is
  a valid answer; an invented hash is not.
- A pull request from you must not change existing files under `src/`, `tests/`, `configs/`,
  `docs/tasks/` or `.github/`, or remove any line of `SESSION-LOG.md`. CI checks this.
- Stop after step 3 with a draft PR, so the list can be checked before you spend time building.

## Acceptance criteria

- [ ] At least 6 kept candidates in `docs/regressions-new.md`, every hash checked
- [ ] Both commits of each built, or the build error recorded
- [ ] At least 3 attempted with `repro.py`, with results stated plainly whatever they are
- [ ] CI green
