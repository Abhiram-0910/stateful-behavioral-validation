# T8: One-command regression runs and their verdicts

**Owner:** Shiva · **Branch:** `feat/regression-eval` in Shiva's fork · **Starts after T6 (PR #6) is
merged.** Steps 3 and 4 also need T4's verdict code (PR #13) on main.

## Why

T6 reproduced the regressions on Shiva's laptop. Decision D16 says every number in the paper
comes from one laptop, Abhiram's, so each reproduction must be rerun there with one command. And
D8 counts a regression only when **our method** calls the buggy commit ANOMALOUS and the fixed
commit not. T6's own divergence checks do not decide that; T4's verdict code does.

## Build

1. **Runner.** `scripts/run_regressions.sh <out-dir> [candidate ...]`: builds any missing engine with
   `scripts/build_at_commit.sh`, downloads any missing model with `scripts/download_models.sh`, then
   runs every `regressions/<id>/repro.py` variant that `docs/regression-results.md` reports, on the
   buggy and fixed commit, `--runs 3`, exactly as listed there. It writes one manifest
   (`<out-dir>/manifest.json`) with each command, its exit code, start and end time, and the
   output paths. A failed candidate is recorded and the script moves on.
2. **Check against T6.** Rerun it on your laptop and compare every first divergence and divergent
   count with `docs/regression-results.md`. Any difference is a finding: report it, do not edit
   the old table.
3. **Adapter.** `regressions/to_pairs.py <manifest> <out.jsonl>`: turns each comparison in the T6
   JSON files into the pair records that `sbv verdict` reads (PR #13 defines them). Kind `replay`
   for a stateful run against its state-free run. Both sides in full: token ids, log-probs,
   top log-probs, the prompt ids and the request. Never fill a missing value.
4. **Calibration and verdicts (state calibration, D25).** Give every `repro.py` a
   `--prompts FILE` option. For each candidate, write 48 fresh prompts (not the T6 ones), balanced
   into halves by the rule in `docs/tasks/T4-verdicts.md`, and commit them **before** running. Run
   the same repro on the **fixed** commit with those prompts: its healthy pairs are the
   calibration. Then judge the T6 buggy and fixed pairs against it with `sbv verdict`, and report
   the held-out false-positive rate with its 95% upper bound (D24). Results go into
   `docs/regression-verdicts.md`: one row per candidate and commit with the outcome counts, and a
   final line stating how many candidates meet D8.

## Rules

- `AGENTS.md` research rules. A candidate that does not meet D8 is reported as such.
- Never change a T6 prompt, scale or flag to get a different verdict. A new variant needs a new
  row and every earlier attempt kept.
- Do not change existing files under `src/`, `tests/`, `configs/`, `docs/tasks/` or `.github/`.

## Acceptance criteria

- [ ] `scripts/run_regressions.sh` reruns all T6 rows with one command; manifest pasted
- [ ] Rerun on your laptop matches `docs/regression-results.md`, or every difference is listed
- [ ] Adapter output loads in `sbv verdict`
- [ ] `docs/regression-verdicts.md` with outcome counts per candidate and commit, and the D8 count
- [ ] CI green
