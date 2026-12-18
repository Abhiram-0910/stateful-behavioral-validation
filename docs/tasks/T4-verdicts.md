# T4: Verdicts, calibration and controls

**Owners:** Codex builds the statistics and verdicts on `feat/verdicts`. Claude Code builds the
calibration runs and controls on `feat/controls`. **Starts after T3 (PR #4) is merged.** Each
agent reviews the other's pull request before merge. Either agent can finish the other's half
from this file alone.

## Goal

Turn stored pairs into one outcome per pair (D9 in `docs/decisions.md`), with every number a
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
  Kinds: `replay` (stateful turn vs its replay), `cross_config` (a configuration vs the first
  configuration of its run, same case, repeat and turn) and `model` (the same configuration and
  prompts with an original and a changed model file, for the bit-flip control).
- **First divergence `t*`:** the first index where the token ids differ. The shared prefix is every
  index before it.
- **Margin `mu`:** at `t*`, top-1 minus top-2 log-prob on each side; `mu = max(mu_A, mu_B)`.
  If either side's top-1 or top-2 log-prob is missing or not finite, that margin is unknown. The
  report shows it as `unknown`. `tally.py` and `verdict.py` share the margin calculation. The
  verdict distinguishes a missing value from a recorded non-finite value under D18.
- **Cross-rank:** the rank of B's token in A's top-k list, and the reverse; `null` when absent.
- **Same-token difference:** `|logprob_A - logprob_B|` at an index where both sides chose the same
  token.
- **Pair maximum `d`:** the largest same-token difference over a pair's shared prefix (the whole
  sequence when the tokens are the same).
- **Noise band `delta`:** the nearest-rank 99th percentile of `d` over the matching calibration
  samples: sort the values and take the `ceil(0.99 * n)`-th smallest. One value per sample, not
  per token, so a 64-token pair is not tested 64 times.
- **Calibration rate `r0`:** the fraction of matching calibration prompts whose pair diverges.

## Calibration (Claude Code)

State-free runs with the existing harness and new configs, no code change:

- `configs/t4-calib-replay-<b>.toml`: single-turn cases with the P1 and P5 prompts and lengths,
  cache off, `ubatch_size` axis `[512, 64, 16]`, one config set per FA and K/V type used in T3.
  These pairs differ only in batch partitioning. If replay divergence is partition noise, its
  margins should fall inside this distribution. Report whether they do.
- `configs/t4-calib-cross-<b>.toml`: single-turn state-free cases with the T3 prompts, with the
  same server fields that T3's cross-config pairs vary (FA off/on, K and V `f16`/`q8_0`).
- `configs/t4-calib-short-<b>.toml`: the same matrices as the probe calibration files, with 48
  prompts of 6 to 40 tokens and `n_predict = 8`, for the T3 first turns. Pairs with `n_predict = 1`
  (the setup turn of the fault cases) have no calibration. The command writes each unmatched
  setup turn as `ERROR` with `no_matching_calibration`, a `null` `delta` and a `null` p-value,
  lists it in the summary, and continues judging the remaining turns.
- At least 40 distinct prompts per calibration set. Every `delta` is computed from one half of
  the prompts and checked on the other half, so the band is never tested on the data that set it.

Matching rule: a pair's calibration pairs come from the same backend, use the same `n_predict`,
and have the same two endpoints on the differing fields, taken together and in either order. For
a pair (K `f16`, V `f16`) vs (K `q8_0`, V `q8_0`), only that contrast matches, never the other
diagonal (K `f16`, V `q8_0`) vs (K `q8_0`, V `f16`). Each sample is stored under its prompt and its
exact pair of configurations, so no sample can replace another. A calibration run's pairs are every two configurations of that run, for each case,
repeat and turn, not only pairs with its first configuration. For a `replay` pair, they are the pairs differing only in `ubatch_size`, with the probe
configuration's FA and cache types. All `ubatch_size` contrasts are pooled: each prompt and
contrast is one sample for `delta`, and a prompt counts as divergent for `r0` if any of its
contrasts diverges. That makes `r0` higher and the rate test harder to fail, and the report says
so. A `model` pair uses the `ubatch_size` contrasts of its own configuration: the smallest
numerical change the engine makes on a healthy model. No match is an error, never a default band.

Halves: a prompt goes to the fitting half when the first hex digit of the SHA-256 of its case id
is even, otherwise to the held-out half. `delta` and `r0` come from the fitting half only. The
held-out half is a negative control.

Calibration samples:
- A sample that diverges at token 0 has no shared prefix. It gives no value to `delta` and counts
  as divergent for `r0`. A probe pair that diverges at token 0 is judged on `mu` alone; store `d`
  as `null`.
- A calibration sample that would be `ERROR`, `INPUT_MISMATCH` or `UNSTABLE` is left out of both
  `delta` and `r0`. Every excluded sample is listed in the output with its reason. Calibration
  fails with that list if the fitting half keeps fewer than 20 distinct prompts.

## Verdicts (Codex)

`src/sbv/verdict.py`, pure functions with no I/O, plus `sbv verdict RUN --calibration CALRUN`
in `cli.py`, which writes `RUN/verdicts.jsonl` and prints a summary per probe and pair kind.
Reuse `tally.py` for divergence finding. Standard library only, including the Fisher test
(`math.comb`).

Per pair, in this order:

1. `ERROR`: either record has an error or a side is missing. With both records present, a
   non-finite chosen-token log-prob used in the comparison (including the shared prefix or an
   exact repeat check), or a non-finite top-1 or top-2 log-prob at `t*`, gives `ANOMALOUS` with
   `reason = non_finite` under D18, regardless of state evidence. An absent required value gives
   `ERROR` with `reason = missing_evidence`. In T3 records `non_finite_indexes` marks `null`
   values from the engine. An unassigned probability entry is missing evidence.
2. `INPUT_MISMATCH`: prompt token ids or request parameters other than `cache_prompt` differ,
   including `n_predict`.
3. `UNSTABLE`: repeats of the same record differ in a token id or a chosen-token log-prob, compared
   exactly. They are deterministic, so this is a finding. Top-k lists are not compared.
4. `CONSISTENT`: same tokens and `d <= delta`.
5. `EXPECTED`: a divergence with `mu <= delta` and `d <= delta`.
6. `ANOMALOUS`: a divergence with `mu > delta` or `d > delta`, or same tokens with `d > delta`.
   Mark `logprob_only` when the tokens are the same.
7. `UNATTRIBUTED`: would be `ANOMALOUS`, but the stateful turn is `not_exercised`, so no state
   event explains it.

Unequal lengths: compare up to the shorter sequence. If its tokens all match and one side stopped
on end-of-sequence while the other went on, `t*` is the shorter length and the stopping side's
token is end-of-sequence. Use that side's top list at `t*` if the record has it; otherwise
`ERROR` with `missing_evidence`.

Per group (probe, pair kind, configuration pair, `n_predict`), use a one-sided Fisher exact test
of the group's divergent-prompt count against its own matching calibration count. Count distinct
prompts, never repeats. `alpha = 0.01`, with Bonferroni over every tested group.
Eligible means `CONSISTENT`, `EXPECTED` or `ANOMALOUS`; a prompt is divergent if any of its eligible
pairs has a token divergence. Groups with no eligible prompt are listed and not tested. A
significant group turns its `EXPECTED` pairs into `ANOMALOUS (rate)`.

Every verdict line stores: the pair keys, kind, `n_predict`, `t*`, both token ids, `mu_A`, `mu_B`, both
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
