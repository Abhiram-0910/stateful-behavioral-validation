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

## T1 remaining (in order, on feat/core-harness, PR #1 stays draft until the end)

- [ ] Commit 9: `sbv report` and `--compare`; per config print null, ambiguous and non-finite
      counts, truncated turns and greedy violations (logprob below the top candidate's)
- [ ] Commit 10: `configs/t1-cpu.toml`, `configs/t1-cuda.toml`, engine-marked tests. No Vulkan config
- [ ] Remove Vulkan from the T1 spec and plan; put the vulkaninfo limitation in the PR
- [ ] Confirm the CUDA build finished (`engines/1579b0254527/cuda/build-info.json`), else rebuild
- [ ] Run every acceptance command from a clean commit; paste real output in the PR
- [ ] Commit 11: architecture, session log, todo. Mark PR #1 ready for review. Do not merge

## Cut

- Database, frontend and dashboard — the tool is a CLI that writes files.
- Malicious-quantization detection — it needs a different method and evaluation.
