# T5: suites, determinism map and paper results

T5 turns finished experiments into what the paper reports. It adds **no new paper experiment**.
Everything in parts A and C uses runs that exist already, and part B is a tool for maintainers
that yields no paper number. D8, D23 and D24 are unchanged: no rule, band, prompt or verdict
changes here, and no result of T5 can change the D8 outcome.

## Working rules for T5

- Parts A, B and C run in parallel. Each one owns the files listed for it and touches no others.
- `main` is frozen until PR #15 (regression #13) is merged. T5 pull requests may be opened but not
  merged before that.
- Exception to `AGENTS.md`, to avoid conflicts between parallel branches: do **not** edit
  `SESSION-LOG.md` or `TODO.md`. Put the log entry in the pull request description. The lead adds
  the entries when merging.
- On Abhiram's laptop, no engine run may overlap the #13 round-2 run. That run comes first.

| Part | Owner | Branch | Files it owns |
|---|---|---|---|
| A. Determinism map | Codex | `feat/determinism-map` | `scripts/determinism_map.py`, `tests/unit/test_determinism_map.py`, `docs/results/determinism-map.md`, `docs/results/determinism-map/` |
| B. Quick suite | Claude Code | `feat/quick-suite` | `configs/quick-ref-cpu.toml`, `configs/quick-probe-cpu.toml`, `scripts/quick_suite.sh`, `scripts/quick_gate.py`, `tests/unit/test_quick_suite.py` |
| C. Full suite and reproduction guide | Shiva | `docs/reproduce` | `docs/reproduce.md`, `README.md` |
| D. Paper text, sections IV and V | Lead | outside the repository | none |

## Part A: determinism map (D11)

**Question.** On a healthy engine, how often does greedy output change when only one thing about
the execution changes, and how far do the log-probabilities move?

**Status of the analysis.** Descriptive. The comparisons below were chosen on 2027-01-02, after
rounds 1 to 4, the controls and the fault population had been scored. The document must say so,
and must report no significance test and no verdict.

**Input.** Existing run directories on Abhiram's laptop, opened read-only. Round 4 is under
`~/sbv-r4-logs`. The state-free calibrations `t4-calib-*` and the T1 runs `cpu-a`, `cpu-b`,
`cuda-a` and `cuda-b` are under `runs/` in the main checkout. First list each directory found,
with its record count and manifest commit. If one is missing or incomplete, report that cell as
missing; do not run anything again.

**Comparisons.**

| Id | What changes | Pairs |
|---|---|---|
| M1 | Nothing (same configuration, run twice) | T1 `cpu-a` vs `cpu-b` and `cuda-a` vs `cuda-b`; T3 and T3r repeats from `docs/results/controls/identity/` |
| M2 | Backend, CPU vs CUDA | Round-4 **replay** records with the same case, turn and server settings apart from `gpu_layers` and `device`. T1 `cpu-a` vs `cuda-a` is reported separately |
| M3 | Batch partition | `t4-calib-p1`, `-p2` and `-p4`: `ubatch_size` 512 against each other value (for p2: 32 against each other value), same FA and cache types |
| M4 | Cached state | Round-4 stateful turn vs its state-free replay, per probe, step pattern, turn and configuration |
| M5 | Flash attention, or K or V cache type | Round-4 **replay** records of two configurations of one run that differ in exactly one of `flash_attn`, `cache_type_k` and `cache_type_v` |

M2 and M5 use replay records so that cached state does not mix with the factor being measured. A
pair whose prompt token ids differ is not comparable: count it and leave it out.

**Cell.** One comparison, backend (both for M2), probe, step pattern, turn, `n_predict`, and the two
full endpoint settings. Never pool cells with different `n_predict`: longer outputs diverge more.
Never pool probes or configurations into one headline rate. A range over cells is allowed.

**Columns for each cell.**
- distinct texts compared, and texts excluded by sbv's early-EOS rule, by an error, or by prompt
  mismatch;
- texts that diverge in tokens, the rate, and its exact two-sided 95% Clopper-Pearson interval;
- texts whose tokens agree but whose recorded log-probabilities differ;
- first divergent token: median, lower and upper quartile, and count at token 0;
- `d` (largest log-probability difference before the divergence): median, 95th percentile, maximum;
- `mu` (the larger top-1 minus top-2 margin at the divergence): median, 95th percentile, maximum.

`d`, `mu`, divergence and eligibility come from sbv's own functions (`src/sbv/verdict.py`), not from a
second implementation. The unit is the distinct text, never the repeat. M4 uses both calibration
halves, because nothing is fitted or judged.

For M4, also give `delta` and `delta_mu` as sbv fits them on the fitting half, labelled as bands.

**Checks that must pass before the table is believed.** On the fitting half only, the M4 erase
pattern of `t4-statecal4-p5` at turn 1 (`sc4-p5e` and `sc4-p5p` together, as sbv matches them) must reproduce the counts in `docs/results/controls-diagnosis.md`:

| Backend | FA | Divergent / texts | delta | delta_mu |
|---|---|---|---|---|
| CPU | off | 173 / 227 | 0.4078 | 0.2911 |
| CPU | on | 161 / 229 | 0.3410 | 0.2565 |
| CUDA | off | 110 / 227 | 0.1710 | 0.2184 |
| CUDA | on | 116 / 231 | 0.2255 | 0.1598 |

M1 must reproduce 1776/1776 identical tokens for `cpu-a` vs `cpu-b`. If a check fails, stop and
report it. Do not adjust the definition until it fits.

**Output.** `docs/results/determinism-map/cells.csv` (one row per cell, full precision),
`docs/results/determinism-map.md` (the tables, the provenance of every input run, the checks, the
disclosure above, and one plain sentence per comparison), and the exact command. Paths are written
as `~/`. The same input gives byte-identical output.

**Done when** the checks pass on the real data, unit tests on small synthetic runs cover each
comparison, every exclusion and the interval (against known values), and the full check passes.

## Part B: quick suite (D7)

**Purpose.** A maintainer asks: does candidate engine commit B handle cached state worse than
reference commit A on this machine? It is the T8 protocol on two generic probes, on CPU, in at
most 15 minutes for both engines together on Abhiram's laptop, builds excluded.

**Not claimed.** Quick is not evidence for the paper, was not used for D8, and has not been shown
to catch any historical regression.

**Design, fixed before its first run.**
- Model TinyLlama 1.1B Chat Q4_K_M, CPU, FA off, f16 K and V, one configuration, other server
  settings as in `configs/t4-statecal4-p1-cpu.toml`. `n_predict` is **16** on every judged turn.
- Two step patterns: prompt-cache reuse on turn 1, and save, restart, restore, then turn 1. Replies
  are scripted (D22).
- `quick-ref-cpu.toml`: the 48 fitting texts per pattern, run on the reference. Ids are chosen so that
  sbv's hash rule puts all of them in the fitting half.
- `quick-probe-cpu.toml`: 48 other texts per pattern, run on the candidate. Case ids start with `p1-`
  and `p5-`, so that sbv makes one group of each pattern.
- **Changed on 2027-01-02, after the first smoke run.** The reference first ran 96 texts per pattern,
  and its 48 held-out texts were never used by the gate. The run took 22 min 58 s, so they were
  dropped for speed. The gate, threshold and every text it judges are unchanged, so its counts must
  be the same as in the first run.
- The texts come from round 3. Round-4 texts are reserved by `scripts/check_statecal4.py`.
- **Why 48 and why 16.** With 24 against 24 texts and the threshold 0.01 / 2 = 0.005, the rate test
  cannot fire once 18 of 24 reference texts diverge, even if every candidate text does. CPU replays
  at `n_predict` 64 diverge about that often (173 of 227). With 48 against 48 it can fire up to 40
  of 48, and shorter outputs should diverge less. If the reference still diverges on more than 40
  of 48 texts in a pattern, the script reports `NO POWER` for it, not a pass.

**Interface.** `scripts/quick_suite.sh <out-dir> <candidate-commit> [reference-commit]`. The reference
defaults to the pinned commit. The script uses existing builds and names the build command when one
is missing. It writes both configs with the right `[engine] commit` into the output directory, runs
both, calls `sbv verdict RUN --reference-engine REF`, then `quick_gate.py` on `verdicts.jsonl`.

**Gate**, the T8 rule:

| Result | Condition | Exit code |
|---|---|---|
| `FAIL` | a pattern's rate test has `p <= 0.005`, or a pair is non-finite | 1 |
| `INCOMPLETE` | no `FAIL`, but a run error, an `ERROR`, `INPUT_MISMATCH`, `UNSTABLE` or `UNATTRIBUTED` pair, a turn that did not exercise its state, or `NO POWER` | 2 |
| `PASS` | none of these | 0 |

Single pairs outside a band are printed but never fail the gate: each band is exceeded by healthy
data about once per (n + 1) samples (D24). The output gives, per pattern, the divergence counts of
both sides, p, the threshold, and the smallest candidate count that would have fired.

**CI.** Unit tests only. No engine run is added to GitHub Actions: runs compare only on the same
machine (D16), and CI has no model. This is how D7's "quick, for CI" is met, and the paper says so:
the suite is built to be run by a CI job on a maintainer's own fixed machine.

**Done when** unit tests cover every row of the gate table, and one real run of the pinned commit
against itself is pasted with its wall time and exit code. That run is a smoke test, whatever it
says. If it misses 15 minutes, report the time; do not cut prompts without the lead.

## Part C: full suite and reproduction guide (D7)

The `full` suite is the ordered list of commands behind every number in `docs/results/` and
`docs/regression-verdicts.md`. `docs/reproduce.md` holds:

1. Requirements: hardware, disk, tools, and how each engine and model is obtained, with hashes.
2. One row per experiment: purpose, rule (link to the section in `docs/tasks/`), configs, exact run
   command, exact scoring command, result file, backend, and wall time where a result file records
   one (`unverified` otherwise). Cover T1 identity, T3 and T3r, calibrations, round 4, T8 round 2, the
   controls and the fault population. #13 is listed as pending.
3. What must match on another machine and what need not: runs compare only within one machine
   (D16), so absolute counts can differ. Say which outcome would contradict the paper and which
   would not.
4. Known limits: one laptop, one main model, CPU and CUDA only, and D8 **not met** because injected
   faults were missed.

`README.md`: replace "there are no results yet" with a short, accurate status that includes what
failed, and link the guide.

Copy every command from a result file, a spec or a script; never write one from memory. Check each
with `--dry-run`, `--help` or `bash -n` where that works, and mark those that were not checked.
**No experiment is run for part C.**

**Done when** every result file has a row, every command names its source, all links resolve, and
the full check passes.

## Part D: paper, sections IV and V

Written by the lead from merged result files only.

- **IV, experimental setup:** machine, engine, models, probes, calibration, the pre-registered rules
  with their dates, and the round-by-round history, with the misses of rounds 1 to 3.
- **V, results:** negative control (round 4); historical regressions (T8 round 2, with #13 when it is
  done); controls and fault population, stating plainly that faults caught, and so D8 in full, is
  not met; the determinism map; threats to validity.

Every number in the text cites its result file. Codex checks all of them, read-only, before
submission.

## Acceptance

- [ ] A, B and C merged, each meeting its own "done when".
- [ ] #13 merged, run once under the existing T8 round-2 rules, and recorded.
- [ ] Sections IV and V drafted, every number checked against its result file.
