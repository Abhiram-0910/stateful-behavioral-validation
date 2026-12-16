# TODO.md — Stateful Behavioral Validation

## Now

Full specifications are in `docs/tasks/`.

- [ ] T1 (Abhiram): core harness — configuration, engine runner, run store, `sbv run`
- [ ] T2 (Shiva): catalogue of historical state-dependent llama.cpp regressions, with at
      least two buggy/fixed commit pairs built

## Next

- [ ] T3: probes P1–P5 and fault injection
- [ ] T4: baseline statistics, discriminator, report generator, negative controls

## Later

- [ ] T5: full suite, determinism map, regression evaluation, paper results

## Bugs

None known in merged code.

## Open questions (T1)

- A NaN probability reaches the client as `"logprob": null` (checked with v1.1.1's vendored
  JSON library), so it is currently recorded as `MalformedResponse`. Decide whether it should
  be its own outcome before the runner writes error records.
- Resume does not compare `sbv_git_commit` or `sbv_git_dirty`, so a run started from a clean
  checkout and resumed from a dirty one keeps a manifest that says clean. Decide before
  `sbv run` lands.

## Cut

- Database, frontend and dashboard — the tool is a CLI that writes files.
- Malicious-quantization detection — it needs a different method and evaluation.
