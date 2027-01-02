# Stateful Behavioral Validation

`sbv` runs one quantized GGUF model through several llama.cpp configurations and
conversation states, then reports output divergence that floating-point noise does not
explain. It needs no full-precision reference model and never modifies the engine.

**Status:** Paper experiments are complete on one laptop (CPU and CUDA, pinned llama.cpp
`v1.1.1` plus historical T8 commits). **D8 in full is not met** because injected faults were
missed:

- **Round 4 state calibration (negative control, D24):** `pooled 97/8489 (1.14%, 95% upper 1.3513%) target <= 5% PASS` ([`docs/results/round4.md`](docs/results/round4.md)).
- **T8 Round 2 historical regressions:** **7 regressions counted** (`#10`, `#5`, `#3`, `#6`, `#1` Gemma 3, `#9` attempt 2, and `#13`) over 5 kinds of state; pooled fixed held-out `5/408 (1.23%, 95% upper 2.5593%) target <= 5% PASS` ([`docs/regression-verdicts.md`](docs/regression-verdicts.md), [`docs/results/t8-round2-summary.txt`](docs/results/t8-round2-summary.txt), [`docs/results/t8-round2-c13-summary.txt`](docs/results/t8-round2-c13-summary.txt)).
- **T4 controls (missed targets):** `t4-calib-p2-cpu` missed D24 (`4.85%`, 95% upper `5.9592%`); repeats had `12/254` `ANOMALOUS` on calibrated `cross_config` pairs (`0/236` on replay); fault sweep caught `6/40`; T3 payload faults caught `0/8` effective (`32/48` refused); bit flips caught `2/282` ([`docs/results/controls.md`](docs/results/controls.md), [`docs/results/controls-diagnosis.md`](docs/results/controls-diagnosis.md)).
- **T4 fault population:** Rate test fired on `3/20` faults on CPU and `5/20` on CUDA (`0/10` K faults on either backend) ([`docs/results/fault-population.md`](docs/results/fault-population.md)).
- **Determinism map (D11):** Descriptive analysis across M1–M5 completed with 0 missing cells ([`docs/results/determinism-map.md`](docs/results/determinism-map.md)).

Recorded hardware on the run laptop: `NVIDIA GeForce RTX 4050 Laptop GPU` (`6140 MiB`), CUDA
`13.3.73` (`-DCMAKE_CUDA_ARCHITECTURES=89`), `--threads 8`, WSL Ubuntu; CPU model, RAM, disk, and driver version are
`unverified` ([`docs/reproduce.md#hardware-and-build-environment`](docs/reproduce.md#hardware-and-build-environment)).

See [`docs/reproduce.md`](docs/reproduce.md) for the full suite, requirements, hashes, exact
commands (including T1/T3 from `T1-plan.md`/`T3-plan.md`), and known limits.

## Method

1. **Null baseline.** Repeat each configuration against itself, and run every compared pair
   on stateless prompts, to measure how much they normally differ.
2. **Stateful probes.** Exercise KV-cache reuse, context growth, flash attention, KV-cache
   quantization and session save/restore.
3. **Discrimination.** Compare probe divergence with the baseline and locate the first
   divergent token.

A `CONSISTENT` verdict means the compared paths agreed. It does not mean the model is
correct or safe.

## Development setup

Linux or WSL Ubuntu, with [uv](https://docs.astral.sh/uv/) installed.

```bash
uv sync
uv run sbv --version
uv run pytest
```

Build the pinned engine (CPU shown; `cuda` and `vulkan` need their own SDKs):

```bash
scripts/build_at_commit.sh v1.1.1 cpu
```

Note: run the regression runner through `uv run bash scripts/run_regressions.sh ...` until
Rohan's environment fix is merged; outside `uv`, system Python lacks `sbv`
([`docs/regression-verdicts.md`](docs/regression-verdicts.md)).

See [ARCHITECTURE.md](ARCHITECTURE.md) for the design, [AGENTS.md](AGENTS.md) for the
contribution rules, and [docs/reproduce.md](docs/reproduce.md) for reproduction steps.

## License

MIT
