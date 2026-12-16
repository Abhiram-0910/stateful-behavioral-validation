# TODO.md — Stateful Behavioral Validation

## Now

Full specifications are in `docs/tasks/`.

- [ ] T1 (Abhiram): core harness — implemented, acceptance evidence in PR #1, awaiting review and merge
- [ ] T2 (Shiva): catalogue of historical state-dependent llama.cpp regressions, with at
      least two buggy/fixed commit pairs built

## Next

- [ ] T3: probes P1–P5 and fault injection
- [ ] T4: baseline statistics, discriminator, report generator, negative controls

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

## Cut

- Database, frontend and dashboard — the tool is a CLI that writes files.
- Malicious-quantization detection — it needs a different method and evaluation.
