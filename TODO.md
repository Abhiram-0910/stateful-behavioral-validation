# TODO.md — Stateful Behavioral Validation

## Now

Full specifications are in `docs/tasks/`.

- [ ] T3 (Abhiram): stateful probes P1–P5 and state-free replay — built and accepted in
      draft PR #4, awaiting review
- [ ] T7 (Rohan): new regressions — 8 candidates in `docs/regressions-new.md`, list approved;
      #13, #16, #17, #18, #14 built (status in that file); #15, #19, #20 next;
      repro: #13, #16, #17 not reproduced (numbers in that file); #14, #18 next
- [x] T2 (Shiva): catalogue of historical state-dependent llama.cpp regressions, with at
      least two buggy/fixed commit pairs built

## Next

- [ ] T6 (Shiva, after T2): reproduce historical regressions on buggy and fixed commits
- [ ] T4: baseline statistics, discriminator, report generator, negative controls, model bit
      flips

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
