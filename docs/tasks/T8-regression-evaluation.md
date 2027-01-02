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

## Round 2

Pre-registered on 2026-12-19, before any round-2 data exists. Written by the lead (Claude).

- **Round 1 stands.** On Shiva's laptop, every divergent buggy arm scored EXPECTED and none
  ANOMALOUS, so 0 candidates met D8. These are development numbers (D16). The cause is in the
  design, not something to tune away. A T6 repro judges one prompt three times, so the rate
  test's smallest p-value against a 0/24 calibration is 1/25 = 0.04, above 0.01. A divergence at
  the first token has no prefix distance, so the delta band cannot fire. `delta_mu` stays
  uncalibrated below 20 fitting divergences. Round 1 could not call a single-prompt repro
  ANOMALOUS.
- **Prompts.** Each candidate keeps its committed 48 calibration prompts and halves. Exception:
  #1 (Gemma 3). Its judged turn is a 2-token prefix, which leaves 6 distinct prompts, so it gets
  48 new prompts with distinct first two tokens, committed before any run.
- **Runs.** On Abhiram's laptop (D16), CPU, with the same repro variants, flags and arms as T6.
  Run the fixed commit on all 48 prompts (the calibration) and the buggy commit on the 24
  held-out prompts, one run per prompt. Shiva may run the same protocol on his laptop first as a
  pipeline dry run. That dry run is development data and never counts.
- **Bug arm.** For each candidate, the arm that carries the bug is the one
  `docs/regression-results.md` reports as divergent on the buggy commit. Control arms are
  reported but never decide D8.
- **Verdict per commit and arm.** ANOMALOUS when the arm's rate test is significant at the
  Bonferroni level (0.01 divided by the number of groups in that run), or when any pair is
  non-finite. The buggy side is `sbv verdict BUGGY --reference-engine FIXED_CAL`. The fixed side
  is the fixed calibration's held-out half judged against its fitting half (`--heldout`).
  Pair-level band exceedances are reported for both commits but do not decide D8.
- **D8.** A candidate counts when its bug arm is ANOMALOUS on the buggy commit and not ANOMALOUS
  on the fixed commit.
- **Negative control (D24).** Pooled over every candidate's fixed held-out half. A single
  calibration cannot pass alone: 0/24 already gives an upper bound of 11.7%. Disclosure: the
  round-1 pooled figure (5/312, upper bound 3.34%) was seen before this choice.
- **T7 candidates.** #13 (attempt 2) and #14 (attempt 2), as recorded in
  `docs/regressions-new.md` on PR #15, join round 2 under the same rules. Each gets 48 fresh
  prompts, balanced into halves by the T4 rule and committed before any run. The bug arm is the
  one that file reports as divergent on the buggy commit. #13's upstream test is not used,
  because our builds have no TLS. Added on 2026-12-30, before any round-2 run of any candidate.
- **Bonferroni scope (clarified 2026-12-30, before any paper run).** The runner judges each arm in
  its own `sbv verdict` call, so each call has one group and uses 0.01. For D8, an arm's rate test
  counts as significant only if `p <= 0.01 / k`, where `k` is the number of arms planned for that
  candidate variant, control arms included. An arm whose call fails is reported as ERROR and still
  counts in `k`, so a failure never makes the test less strict. The round-2 summary states `k` and the threshold
  next to each arm.
- **Missing evidence is never a signal.** A missing log-prob, alignment, seed or `n_probs` value is
  missing evidence (excluded, reason `missing_evidence`), never non-finite and never a default.
  Only a value that the engine actually returned as NaN or Inf counts as non-finite (D18). An
  early-EOS record keeps its generation, so a non-finite value in it is still seen.
- **#14 withdrawn (2026-12-30, before any round-2 run of it).** The 2024 server returns no token
  ids, byte strings, log-probs or `stop_type`, so `sbv.client.parse_completion` cannot read its
  replies. A translation layer would need interned ids and derived fields that sbv cannot check.
  #14 is reported only as reproduced under the T6 rule and is not counted for D8.
- **Evidence audit (added 2027-01-02, before any #13 round-2 run).** A review of PR #15 showed that
  the round-2 summary does not print a non-finite value on the fixed side, and that the runner does
  not check the hash of a model file that is already on disk. No rule and no scoring code changes.
  `scripts/audit_round2.py OUT_DIR` lists every missing index list, every non-finite value and every
  hash mismatch in the raw records. It runs on the #13 batch and, unchanged, on the finished batch of
  the other six. Before the #13 run, `scripts/download_models.sh` checks both model files.
  - A non-finite value on a held-out fixed pair, in a position the verdict uses (the shared prefix or
    the first divergence, `docs/tasks/T4-verdicts.md`), makes that fixed arm ANOMALOUS, as the rule
    above already says. The candidate then does not count.
  - A non-finite value after the first divergence is outside the comparison. It is reported and
    decides nothing.
  - A record with a wrong model or LoRA hash is invalid, and its batch is run again.
- **No changes after data.** No prompt, flag, arm or rule changes once any round-2 run has
  started.
