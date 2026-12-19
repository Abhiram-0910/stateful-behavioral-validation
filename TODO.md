# TODO.md — Stateful Behavioral Validation

## Now

Full specifications are in `docs/tasks/`.

- [ ] T3 (Abhiram): stateful probes P1–P5 and state-free replay — built and accepted in
      draft PR #4, awaiting review
- [x] T2 (Shiva): catalogue of historical state-dependent llama.cpp regressions, with at
      least two buggy/fixed commit pairs built

## Next

- [ ] T6 (Shiva, after T2): reproduce historical regressions on buggy and fixed commits
- [ ] T4: baseline statistics, discriminator, report generator, negative controls, model bit
      flips
  - [x] Calibration configs, round 2 run (Claude Code, PR #12)
  - [ ] Decide on the misses (Abhiram, Codex): H2 is no on CPU (4/32 healthy replay pairs
        outside), and the held-out target is missed (overall pooled 2.33%, 34/508 sets >10%)
  - [x] Round 3 state-calibration configs and runs, held-out report and T3r verdicts
        (Claude Code, PR #18, with Codex's PR #19)
  - [x] Decide on round 3: it fails D24 and is not re-scored (PR #18 body)
  - [ ] Round 4 spec in `docs/tasks/T4-verdicts.md` (Codex), saying whether D24 is judged per
        run or pooled
  - [ ] Round 4 runs, CPU then CUDA (Claude Code, `feat/statecal4`), after the spec merges
  - [ ] Controls (Claude Code, when asked): fault sweep, bit flips, T3 repeats
  - [x] Codex step 1: pure verdict and calibration functions with synthetic tests.
  - [x] Codex step 2: wire `sbv verdict` to T3 records and model comparisons.
  - [ ] Run the verdict CLI on the full probe data once matching calibration runs are available.

## Later

- [ ] T5: full suite, determinism map, regression evaluation, paper results

## Bugs

None known in merged code.

## Notes for T3 and T4

- `tokens_cached` is the number of tokens in the slot after generation
  (server-context.cpp:2432), not the number reused from the prompt cache. A probe that needs
  cache hits must read them from somewhere else.
- `sbv report --compare` pairs configurations by their position in the matrix, because a
  configuration id includes the backend.
- T3 runs are deterministic per configuration (every `a`/`b` pair identical), so a
  stateful/replay divergence repeats exactly. T4 must count distinct inputs, not repeats.
- A one-byte change at the end of a slot file is accepted by restore (`p5-fault-payload`).

## Done

- [x] T1 (Abhiram): core harness — 2026-12-16, PR #1

## Cut

- Database, frontend and dashboard — the tool is a CLI that writes files.
- Malicious-quantization detection — it needs a different method and evaluation.
