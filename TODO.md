# TODO.md — Stateful Behavioral Validation

## Now

Full specifications are in `docs/tasks/`.

- [ ] T3 (Abhiram): stateful probes P1–P5 and state-free replay — built and accepted in
      draft PR #4, awaiting review
- [ ] T7 (Rohan): new regressions — 8 candidates in `docs/regressions-new.md`, list approved;
      #13, #16, #17, #18, #14 built (status in that file); #15, #19, #20 next;
      repro (numbers in that file): #13 attempt 2 and #14 attempt 2 reproduced; #16, #18 not
      reproduced; #17 parked; upstream #13 test blocked (no TLS in our builds);
      T8 round 2: #13 and #14 calibration prompts committed and `--prompts` added, not run;
      #14 token-id decision recorded; #13 wired into `--round2` (to_pairs, runner, k = 2),
      run once on 2027-01-02, detected; #14 withdrawn from round 2 on 2026-12-30 before any run (2024 replies do not
      parse with `parse_completion`), reported as reproduced under T6 only, not counted for D8
- [x] T2 (Shiva): catalogue of historical state-dependent llama.cpp regressions, with at
      least two buggy/fixed commit pairs built

## Next

- [ ] T6 (Shiva, after T2): reproduce historical regressions on buggy and fixed commits
- [ ] T4: baseline statistics, discriminator, report generator, negative controls, model bit
      flips
  - [x] Calibration configs, round 2 run (Claude Code, PR #12)
  - [x] Record the round-2 misses (D23): H2 is no on CPU (4/32 healthy replay pairs
        outside), and the held-out target is missed (overall pooled 2.33%, 34/508 sets >10%).
  - [x] Implement round-3 state calibration matching and exact held-out bounds (Codex).
  - [x] Declare the fixed reference engine for T8 replay verdicts and report D24 per run and pooled.
  - [x] Round 3 state-calibration configs and runs, held-out report and T3r verdicts
        (Claude Code, PR #18). Round 3 does not demonstrate D24 and is not re-scored.
  - [x] Round 4 runs, CPU then CUDA (Claude Code): all 8 exit 0, 0 error records.
  - [x] Controls (Claude Code): fault sweep, bit flips, T3 repeats, T1 identity, run and scored
        (`docs/results/controls.md`). Faults caught: NOT MET (34/40 sweep faults missed);
        repeats: 12 healthy ANOMALOUS (cross pairs), target zero not met.
  - [ ] Lead: decide what the control results mean for full D8 and for the detector.
  - [x] Fault population experiment (Claude Code): rate test fires for CPU 3/20 and CUDA 5/20
        faults, V only (`docs/results/fault-population.md`).
  - [x] Codex step 1: pure verdict and calibration functions with synthetic tests.
  - [x] Codex step 2: wire `sbv verdict` to T3 records and model comparisons.
  - [ ] Run the verdict CLI on the full probe data once matching calibration runs are available.
  - [x] Implement Round 4 maximum bands, finite early-EOS exclusions and the overall D24 status.
  - [x] Run the pre-registered Round 4 protocol and report per-run and pooled D24 results:
        Round 4 PASS, pooled upper 1.35% (`docs/results/round4.md`).

## Later

- [ ] T5: full suite, determinism map, regression evaluation, paper results (`docs/tasks/T5-suites-and-paper.md`)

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
