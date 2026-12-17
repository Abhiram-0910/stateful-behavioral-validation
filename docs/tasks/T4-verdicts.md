# T4: Verdicts, calibration and controls

**Owners:** Codex builds the statistics and verdicts on `feat/verdicts`. Claude Code builds the
calibration runs and controls on `feat/controls`. **Starts after T3 (PR #4) is merged.** Each
agent reviews the other's pull request before merge. Either agent can finish the other's half
from this file alone.

## Goal

Turn stored pairs into one outcome per pair (decision D9 in the paper plan), with every number a
reader needs to check the outcome. A divergence is not a bug by itself. The job is to separate
divergence that normal arithmetic noise explains from divergence it does not.

## What T3 already showed (TinyLlama Q4_K_M, healthy pinned engine)

- Repeated runs are bit-identical. Reruns of one configuration therefore measure no noise and
  cannot calibrate anything.
- Stateful turns and their state-free replays diverge on a healthy engine: 12 of 18 pairs on CPU,
  4 of 18 on CUDA. At every first divergence, the top-1 minus top-2 log-prob margin was at most
  0.29 on both sides. A likely cause is that a cached prompt is computed in different batches
  than the same prompt in one request. That is a hypothesis; calibration below tests it.
- Faults look different so far. Regression #5 on its buggy commit diverged at token 0 with a
  margin of 1.35, and neither token was in the other side's top 5. The accepted slot-payload
  fault on CUDA diverged at token 0 with margins 0.14 and 0.07, which is inside the healthy
  range. So a margin test alone misses some faults, and a rate test is needed as well.

## Definitions

- **Pair:** two generations from the same prompt token ids and `n_predict`: side A and side B.
  Kinds: `replay` (stateful turn vs its replay) and `cross_config` (a configuration vs the first
  configuration of its run, same case, repeat and turn).
- **First divergence `t*`:** the first index where the token ids differ. The shared prefix is every
  index before it.
- **Margin `mu`:** at `t*`, top-1 minus top-2 log-prob on each side; `mu = max(mu_A, mu_B)`.
- **Cross-rank:** the rank of B's token in A's top-k list, and the reverse; `null` when absent.
- **Same-token difference:** `|logprob_A - logprob_B|` at an index where both sides chose the same
  token.
- **Noise band `delta`:** the 99th percentile of same-token differences over the shared prefixes
  of the calibration pairs that match the pair (below).
- **Calibration rate `r0`:** the fraction of matching calibration prompts whose pair diverges.

## Calibration (Claude Code)

State-free runs with the existing harness and new configs, no code change:

- `configs/t4-calib-replay-<b>.toml`: single-turn cases with the P1 and P5 prompts and lengths,
  cache off, `ubatch_size` axis `[512, 64, 16]`, one config set per FA and K/V type used in T3.
  These pairs differ only in batch partitioning. If replay divergence is partition noise, its
  margins should fall inside this distribution. Report whether they do.
- `configs/t4-calib-cross-<b>.toml`: single-turn state-free cases with the T3 prompts, with the
  same server fields that T3's cross-config pairs vary (FA off/on, K and V `f16`/`q8_0`).
- At least 40 distinct prompts per calibration set. Every `delta` is computed from one half of
  the prompts and checked on the other half, so the band is never tested on the data that set it.

Matching rule: a pair's calibration pairs come from the same backend and differ in the same
server fields as the pair does. For a `replay` pair that means pairs differing only in
`ubatch_size`, with the probe configuration's FA and cache types. No match is an error, never a
default band.

## Verdicts (Codex)

`src/sbv/verdict.py`, pure functions with no I/O, plus `sbv verdict RUN --calibration CALRUN`
in `cli.py`, which writes `RUN/verdicts.jsonl` and prints a summary per probe and pair kind.
Reuse `tally.py` for divergence finding. Standard library only, including the Fisher test
(`math.comb`).

Per pair, in this order:

1. `ERROR`: either record has an error or a missing side.
2. `INPUT_MISMATCH`: prompt token ids differ.
3. `UNSTABLE`: repeats of the same record disagree. They are deterministic, so this is a finding.
4. `CONSISTENT`: same tokens and every same-token difference `<= delta`.
5. `EXPECTED`: a divergence with `mu <= delta`, or same tokens with a same-token difference above
   `delta` that calibration also shows (report which).
6. `ANOMALOUS`: a divergence with `mu > delta`, or a same-token difference above `delta` that the
   calibration does not show. Mark `logprob_only` when the tokens are the same.
7. `UNATTRIBUTED`: would be `ANOMALOUS`, but the stateful turn is `not_exercised`, so no state
   event explains it.

Per group (probe, pair kind, configuration pair): a one-sided Fisher exact test of the group's
divergent-prompt count against the calibration count. Count distinct prompts, never repeats.
`alpha = 0.01`, Bonferroni over the number of groups. A significant group turns its `EXPECTED`
pairs into `ANOMALOUS (rate)`.

Every verdict line stores: the pair keys, kind, `t*`, both token ids, `mu_A`, `mu_B`, both
cross-ranks, the largest same-token difference before `t*`, `delta`, how many calibration
prompts set it, and the group's p-value.

Unit tests use synthetic pairs only, one test per outcome and per boundary (`mu` equal to
`delta`, an empty calibration set, a pair whose repeats disagree).

## Controls (Claude Code)

Negative controls must give zero `ANOMALOUS`:
- every T3 run against its `-b` repeat, and `runs/cpu-a` against `runs/cpu-b`;
- the held-out half of each calibration set.

Positive controls, reported as detection rates, never tuned until they pass:
- slot-payload faults at 10 offsets spread over K and V and over layers, CPU and CUDA;
- `scripts/flip_model_bits.py`: flip k bits (k = 1, 8, 64) of one named tensor in a copy of the
  model, standard library GGUF parsing, recording tensor, byte offsets and SHA-256 before and
  after; compare against the original model state-free.

## Acceptance criteria

- [ ] Negative controls: zero `ANOMALOUS`, pasted output.
- [ ] A table of positive-control detection rates, with the misses listed.
- [ ] A verdict for every pair in the T3 runs, and a per-outcome count per probe.
- [ ] The partition hypothesis stated as supported or not, with the numbers.
- [ ] The T6 records of #10 and #5 judged with the same functions through a small adapter, buggy
      and fixed, with the result stated plainly whatever it is.
- [ ] CI green; the full check passes.
