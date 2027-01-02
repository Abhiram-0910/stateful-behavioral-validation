# Determinism map

The comparisons were chosen on 2027-01-02, after rounds 1 to 4, the controls and the fault
population had been scored. The analysis is descriptive.

| Comparison | Cells | Pairs excluded for prompt mismatch | Missing cells |
|---|---:|---:|---:|
| M1 · Same configuration twice | 96 | 0 | 0 |
| M2 · CPU versus CUDA | 26 | 1,033 | 0 |
| M3 · Batch partition | 72 | 0 | 0 |
| M4 · Cached state versus replay | 48 | 0 | 0 |
| M5 · Flash attention, K cache or V cache | 36 | 855 | 0 |

All planned cells had data. Every prompt mismatch was in P2. The mismatch counts apply to
pairs within comparisons. A stored turn can appear in more than one comparison.

## Input runs

[The inventory](determinism-map/inputs.csv) lists all 70 run directories found under
`~/sbv-r4-logs` and `~/NewProjects/stateful-behavioral-validation/runs`. It gives each directory's
record count, its manifest's sbv and engine commits, and the number of records in the manifest
plan. All eight Round 4 runs, the 24 runs in the M1 pairs, and the six partition calibration
runs matched their plans. The same T1 runs supply the separate CPU-versus-CUDA comparison.

The archive contains an earlier p1 CPU run with 524 of 2,880 planned records. The inventory
also includes three incomplete runs outside the comparison set, `ctrl-c`, `lock` and
`timeout`. [Round 4](round4.md) documents the restart, and the [identity logs](controls/identity/)
name the T1, T3 and T3r repeat pairs.

[The cell CSV](determinism-map/cells.csv) identifies both runs and configurations for each
cell. For each record kind, the endpoint includes the server settings and a sample record
key with its engine commit, build flags, model SHA-256, seed and full server arguments.
The referenced records retain per-record arguments such as assigned ports.

## M1 · Same configuration, run twice

Every eligible T1, T3 and T3r text had identical tokens and recorded log-probabilities on
its two runs.

| Repeat series | Pairs of runs | Cells |
|---|---:|---:|
| T1 | 2 | 4 |
| T3 | 6 | 52 |
| T3r | 4 | 40 |

M1 groups by run pair, backend, configuration, turn and `n_predict`. The CSV lists the step
patterns and record kinds present in each cell. The `cpu-a` vs `cpu-b` check reproduced
**1,776 of 1,776 identical tokens**. That check uses the raw token count, including both
repeats and early endings. The cell statistics apply sbv's eligibility rules to distinct texts.

## M2 · CPU versus CUDA

Changing backend changed some greedy outputs on every Round 4 probe among replays with
matching prompt IDs and otherwise matching server settings.

| Probe | `n_predict` | Cells | Eligible texts per cell | Divergence rate across cells | Prompt-mismatch pairs |
| --- | --- | --- | --- | --- | --- |
| P1 | 64 | 4 | 448–467 | 71.6%–78.9% | 0 |
| P2 | 16 | 2 | 330–347 | 29.4%–37.0% | 403 |
| P2 | 200 | 2 | 206–217 | 70.9%–72.4% | 630 |
| P4 | 64 | 12 | 222–238 | 72.6%–82.4% | 0 |
| P5 | 64 | 4 | 454–462 | 73.4%–75.5% | 0 |

P2 replies are not scripted, so a later P2 prompt contains the earlier generated text. Its M2 and
M5 cells keep only the pairs whose earlier replies were identical on both sides. Those texts are a
selected subset, so the P2 rates in M2 and M5 do not describe all P2 texts. M4 is not affected,
because each replay gets the prompt of its own stateful turn.

The separate T1 `cpu-a` vs `cuda-a` comparison uses the original state-free completions.
At `n_predict` 64, 3 of 5 eligible texts diverged with flash attention off and 1 of 5 with
it on. Neither cell had a prompt mismatch.

## M3 · Batch partition

Changing `ubatch_size` alone produced different tokens on both backends, with the observed
rate varying across the partition contrasts.

Each comparison uses 512 as the anchor, except P2, which uses 32. The other values in the
stored runs were 64, 16 and 1.

| Probe | Backend | `n_predict` | Cells | Eligible texts per cell | Divergence rate across cells |
| --- | --- | --- | --- | --- | --- |
| P1 | CPU | 64 | 12 | 45–47 | 0.0%–83.0% |
| P1 | CUDA | 64 | 12 | 46–48 | 19.1%–72.3% |
| P2 | CPU | 16 | 6 | 48 | 0.0%–50.0% |
| P2 | CPU | 200 | 6 | 45–47 | 0.0%–89.1% |
| P2 | CUDA | 16 | 6 | 48 | 4.2%–25.0% |
| P2 | CUDA | 200 | 6 | 46 | 0.0%–80.4% |
| P4 | CPU | 64 | 12 | 45–48 | 0.0%–83.0% |
| P4 | CUDA | 64 | 12 | 47–48 | 40.4%–72.3% |

## M4 · Cached state versus state-free replay

Cached-state turns diverged from their replay on each Round 4 probe, including the P2 cells
that generated up to 16 tokens.

| Probe | Backend | `n_predict` | Cells | Eligible texts per cell | Divergence rate across cells |
| --- | --- | --- | --- | --- | --- |
| P1 | CPU | 64 | 4 | 452–464 | 56.9%–75.0% |
| P1 | CUDA | 64 | 4 | 449–469 | 24.3%–48.9% |
| P2 | CPU | 16 | 2 | 538–539 | 34.4%–38.4% |
| P2 | CPU | 200 | 2 | 493–497 | 68.2%–71.0% |
| P2 | CUDA | 16 | 2 | 539 | 18.7%–19.5% |
| P2 | CUDA | 200 | 2 | 507–514 | 45.9%–55.0% |
| P4 | CPU | 64 | 12 | 222–238 | 56.2%–78.3% |
| P4 | CUDA | 64 | 12 | 224–238 | 46.8%–60.9% |
| P5 | CPU | 64 | 4 | 454–459 | 71.8%–77.2% |
| P5 | CUDA | 64 | 4 | 453–466 | 47.9%–52.8% |

The cells cover both halves. The fitting-half check combines the `sc4-p5e` and `sc4-p5p`
turn-1 samples by sbv's erase-pattern matching key. The observed counts and bands matched
[the controls diagnosis](controls-diagnosis.md#1-fault-sweep-40-faults) at the reported precision.

| Backend | Flash attention | Fitting-half divergent / texts | Band `delta` | Band `delta_mu` |
|---|---|---:|---:|---:|
| CPU | off | 173 / 227 | 0.4078 | 0.2911 |
| CPU | on | 161 / 229 | 0.3410 | 0.2565 |
| CUDA | off | 110 / 227 | 0.1710 | 0.2184 |
| CUDA | on | 116 / 231 | 0.2255 | 0.1598 |

## M5 · Flash attention, K cache or V cache

Changing any one of flash attention, the K cache type or the V cache type changed greedy
output in the Round 4 replays where that contrast was available.

| Probe | Backend | `n_predict` | Changed setting | Cells | Eligible texts per cell | Divergence rate across cells | Prompt-mismatch pairs |
| --- | --- | --- | --- | --- | --- | --- | --- |
| P1 | CPU | 64 | Flash attention | 2 | 451–467 | 73.8%–76.0% | 0 |
| P1 | CUDA | 64 | Flash attention | 2 | 451–467 | 44.6%–49.9% | 0 |
| P2 | CPU | 16 | K cache | 1 | 329 | 32.2% | 211 |
| P2 | CPU | 200 | K cache | 1 | 201 | 73.6% | 320 |
| P2 | CUDA | 16 | K cache | 1 | 409 | 21.5% | 131 |
| P2 | CUDA | 200 | K cache | 1 | 333 | 52.6% | 193 |
| P4 | CPU | 64 | K cache | 6 | 223–239 | 71.4%–80.2% | 0 |
| P4 | CPU | 64 | V cache | 6 | 224–238 | 73.7%–79.9% | 0 |
| P4 | CUDA | 64 | K cache | 6 | 223–238 | 53.6%–59.2% | 0 |
| P4 | CUDA | 64 | V cache | 6 | 222–238 | 44.8%–57.6% | 0 |
| P5 | CPU | 64 | Flash attention | 2 | 456–461 | 73.8%–78.3% | 0 |
| P5 | CUDA | 64 | Flash attention | 2 | 456–462 | 51.7%–52.0% | 0 |

## Reading a cell

Each row fixes a comparison, run pair, backend, probe, turn, `n_predict` and the endpoint
configurations. M2 through M5 also fix one step pattern. Within a cell, the first eligible
pair supplies the measurement for a distinct prompt-token sequence. A text counts as
excluded only when none of its pairs are eligible. If neither side has prompt tokens,
the script uses prompt tokens from another pair for that case when available, or the case
ID. The error column includes missing evidence and record errors. The log-probability-only
column compares chosen-token log-probabilities and recorded top-k entries on equal token
sequences.

The divergence rate divides divergent texts by eligible texts. The CSV gives exact
two-sided 95% Clopper–Pearson intervals and uses linear interpolation for sample quantiles.
The range tables use the smallest and largest observed cell rates. Token positions start
at zero. For `d`, sbv measures the shared prefix, which is the whole sequence when the
tokens agree. For `mu`, sbv takes the larger of the two top-1 minus top-2 margins at the
first divergent position. An empty statistic is unavailable or inapplicable.

## Reproduction

Run this from the repository root with the project environment installed.

```bash
UV_CACHE_DIR=/tmp/sbv-map-uv uv run --no-sync python scripts/determinism_map.py
```
