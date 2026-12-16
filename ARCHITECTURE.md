# ARCHITECTURE.md — Stateful Behavioral Validation

## Stack

| Layer | Choice | Why |
|---|---|---|
| Interface | Python CLI (`argparse`) | Used from terminals and CI; no UI needed |
| Engine | Unmodified `llama-server` over HTTP | Tests what users run; bindings can hide state |
| Configuration | TOML (`tomllib`) | In the standard library, so no dependency |
| Storage | Append-only JSONL | Readable, resumable and easy to archive with the paper |
| Statistics | NumPy and SciPy (added with Stage 3) | Fisher exact test and quantiles |

## Data flow

1. The configuration manager expands a TOML file into explicit engine configurations.
2. The engine runner starts one server per configuration and sends greedy requests.
3. The output collector writes tokens, top-k log-probabilities and state events to JSONL.
4. The baseline estimator measures normal divergence from stateless runs (Stage 1).
5. Probes drive the server through stateful sequences (Stage 2).
6. The discriminator assigns a verdict to each compared pair (Stage 3), and the report
   generator writes JSON and Markdown.

Steps 1–3 exist today (T1): `sbv run` executes a configuration on the CPU or CUDA build and
`sbv report` summarises a run or compares two runs token by token, without verdicts. Steps
4–6 are T3 and T4. The module layout is in `docs/tasks/T1-plan.md`.

## Decisions

- **Two kinds of comparison:** one probe under two configurations, and a stateful run
  against a state-free replay in a fresh process. The second needs no reference model.
- **Rate test against the same pair's stateless calibration rate**, not its
  self-divergence, so expected FP16 cache divergence is not reported as a fault.
- **Seven outcomes:** `CONSISTENT`, `EXPECTED`, `ANOMALOUS`, `ERROR` (crash, out of memory
  or timeout), `UNSTABLE` (a configuration disagrees with itself), `INPUT_MISMATCH` (prompt
  token ids differ) and `UNATTRIBUTED` (divergence began before the state event).
- **Two suites, one method:** `quick` on CPU for CI, and `full` across backends, models and
  quantizations for the paper.
- **Out of scope:** detecting maliciously quantized models, judging answer quality, and
  fuzzing multi-user servers.

## Open questions

- Repeating a deterministic run adds no independent evidence. The rate test should count
  distinct probe inputs, not repeats. Settle this before Stage 3 is written.

## Overrides of the general engineering standards

- `main` plus short-lived branches; no `develop` or release branches.
- Single code owner. No required approvals, because the owner cannot approve his own PRs.
