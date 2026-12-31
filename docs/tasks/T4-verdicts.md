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
- **Margin band `delta_mu`:** the nearest-rank 99th percentile of `mu` over the matching
  calibration samples that diverge (fitting half only). It needs at least 20 such samples. With
  fewer, the margin test is not applied: the row says `margin_uncalibrated`, and the pair is judged
  on `d` and the rate test only. `delta` is never used for `mu`, because it is fitted on a
  different quantity.
- **Calibration rate `r0`:** the fraction of matching calibration prompts whose pair diverges.

## Calibration (Claude Code)

State-free runs with the existing harness and new configs, no code change:

- `configs/t4-calib-replay-<b>.toml`: single-turn cases with the P1 and P5 prompts and lengths,
  cache off, `ubatch_size` axis `[512, 64, 16, 1]`, one config set per FA and K/V type used in T3.
  Result of the first round (without `1`): on CPU, `ubatch_size` 512, 64 and 16 give bit-identical
  output for five of six FA/K/V combinations, so batch partitioning does not explain the healthy
  CPU replay divergence. A stateful turn's cached tokens were partly computed one token at a time
  (generated tokens), while its replay computes them all in one batch; `ubatch_size = 1` forces
  the one-token path. Hypothesis H2: the contrasts with `ubatch_size = 1` cover the healthy CPU
  replay margins. Report whether they do. If they do not, CPU replay verdicts are reported as
  uncalibrated, never judged against a band that does not fit them.
- `configs/t4-calib-p2-<b>.toml`: P2's server settings (context 512, context shift on, FA off,
  K `f16`/`q8_0`), single-turn prompts of P2's lengths, with `n_predict` 16 and 200, and the same
  `ubatch_size` axis.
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

Development data: the T3 runs were used to find the problems above and to choose these
calibrations. Their verdicts are development results and are never reported as evidence that the
method is specific. The evidence is the held-out halves, the controls and the T8 regressions.

Halves: a prompt goes to the fitting half when the first hex digit of the SHA-256 of its case id
is even, otherwise to the held-out half. `delta`, `delta_mu`, and `r0` come from the fitting half
only. The held-out half is a negative control.

Calibration samples:
- A sample that diverges at token 0 has no shared prefix. It gives no value to `delta` and counts
  as divergent for `r0`. A probe pair that diverges at token 0 uses the rate test and the margin
  test when `delta_mu` is calibrated. Store `d` as `null`.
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
5. `EXPECTED`: a divergence with `mu <= delta_mu` (or `margin_uncalibrated`) and `d <= delta`.
6. `ANOMALOUS`: a divergence with `mu > delta_mu` or `d > delta`, or same tokens with `d > delta`.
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
prompts set it, `delta_mu`, `delta_mu_samples`, whether the margin is uncalibrated, and the group's
p-value.

Unit tests use synthetic pairs only, one test per outcome and per boundary (`mu` equal to
`delta_mu`, an empty calibration set, a pair whose repeats disagree).

## Round 3: state calibration (D23 to D25)

Written on 2026-12-18, before any round-3 data exists.

- **Round 2 stands.** Its results are reported as recorded. CPU replay verdicts from the
  `ubatch_size` calibration are uncalibrated (H2 failed: 4 of 32 healthy CPU replay pairs fell
  outside their bands).
- **State calibration (Claude Code: configs; Codex: matching).** For each probe's step pattern,
  `configs/t4-statecal-<probe>-<b>.toml` runs the same steps on 48 fresh multi-turn cases on the
  reference engine, with replays. Case ids are balanced into halves before any run. Its replay
  pairs are the calibration samples for that probe's replay pairs. They match on backend,
  server settings, step pattern, turn index and `n_predict`. The step pattern is the ordered list
  of step kinds in the case, omitting `corrupt` because it alters a file. Case IDs decide the
  fitting split. For example, `p5-fault-payload` and healthy `p5-erase` both have the pattern
  `complete, save, erase, restore, complete`. Use the matching pattern and requested turn length
  for `p5-fault-partial` as well. Test replay rates separately for each step pattern and turn index.
  Bands, `delta_mu`, `r0` and the rate test are computed as before. Supply a separate state-free
  calibration run for cross-configuration pairs.
- **Regressions (T8).** The reference engine is each regression's fixed commit: the same repro
  script on 48 fresh prompts gives the healthy pairs. The buggy commit's pairs are judged against
  them with `sbv verdict BUGGY_RUN --reference-engine FIXED_CALRUN`. This explicitly permits a
  different engine commit for replay calibration on the same machine and model. Each verdict row
  records `judged_engine_commit` and `calibration_engine_commit`. Regression verdicts also print
  both commits for each pair. Supply `--calibration CALRUN` for any cross-configuration pairs.
- **Negative-control criterion (D24).** The held-out false-positive rate with its exact 95%
  one-sided Clopper–Pearson upper bound. `sbv verdict --heldout CALRUN` prints the count, point
  estimate and bound for each band and matching set. Repeat `--heldout CALRUN` to include multiple
  runs. Apply the 5% upper-bound criterion to each run and to all runs pooled. Count each eligible
  held-out pair once if either band flags it. Report significant Fisher groups separately.
- **Fresh data only.** Round-3 bands are judged on their own held-out halves, on the controls and
  on the T8 regressions. No round-3 rule changes after any of those results is seen.

## Round 4

Pre-registered before collecting or reviewing Round 4 results.

- **Prompts and split.** Use fresh prompts. Within each matching set, assign prompts to fitting or
  held-out by text ID before collecting results. Every use of the same text stays in the same half
  of that set. Collect at least 100 eligible fitting pairs and 100 eligible held-out pairs per
  matching set.
- **Eligibility.** Exclude a pair if either side reaches EOS before the required generation length
  for the turn. Apply the same rule to both halves in every run. Report the number of excluded
  prompts (distinct text IDs) and pairs for each run, matching set and half.
- **Bands.** Set each band to the maximum of its eligible fitting values, as in Round 3. For
  exchangeable values without ties, a new value exceeds the maximum of `n` fitting values with
  probability `1/(n+1)`. Ties can lower the probability of a strict exceedance.
- **Pass criterion.** Apply D24 to each run and to all runs pooled. Round 4 passes only if every
  run and the pooled result have an exact one-sided 95% Clopper–Pearson upper bound of at most 5%.
  Report the false-positive count, eligible-pair count, point estimate and upper bound at both
  levels. Count an eligible held-out pair once if either band flags it. Supply all calibration
  run directories by repeating `--heldout CALRUN` to get the overall `Round 4 PASS` or
  `Round 4 MISS` line.
- **Round 3.** The recorded Round 3 results stand. Do not re-score them under the Round 4 protocol.

## Controls (Claude Code)

Negative controls:
- every T3 run against its `-b` repeat, and `runs/cpu-a` against `runs/cpu-b`: zero `ANOMALOUS`;
- `sbv verdict --heldout CALRUN` judges each held-out matching set against its fitting half. Pool
  pure `ubatch_size` contrasts by replay FA/K/V profile. Match other contrasts by their joint
  endpoints. Keep backends and `n_predict` values separate. Use the same samples and bands as
  probe verdicts.
- For each matching set, report the false-positive count and rate for `delta` among eligible
  pairs with a `d`, and for `delta_mu` among eligible pairs with a finite divergence margin and a
  fitted margin band. In the pooled rate, count each eligible held-out pair once, flagged if
  either band flags it. Round 2 used a 10% target per matching set and a 2% pooled target. Those
  targets were fixed before any margin-band result existed. Round 3 uses the D24 bound above.
  Report misses without changing the bands, rules or thresholds.
- Test each held-out matching set's divergence rate against its fitting half with the same Fisher
  test and Bonferroni correction. Report significant groups separately from band false positives.

Positive controls, reported as detection rates, never tuned until they pass:
- slot-payload faults at 10 offsets spread over K and V and over layers, CPU and CUDA;
- `scripts/flip_model_bits.py`: flip k bits (k = 1, 8, 64) of one named tensor in a copy of the
  model, standard library GGUF parsing, recording tensor, byte offsets and SHA-256 before and
  after; compare against the original model state-free.

### Controls on the round-4 pipeline

Pre-registered on 2026-12-31, before any control below is run or scored. Written by the lead
(Claude). Where this section differs from the list above, this section applies.

- **Repeats (negative).** Run `sbv verdict` on each T3 and T3r run and on its `-b` repeat
  separately, against the round-4 state calibration for replay pairs and the state-free
  `t4-calib-*` runs for cross pairs. Count ANOMALOUS among the healthy cases only. The deliberate
  fault cases (`p5-fault-*`) are positive controls and are reported with them. Show with
  `sbv report --compare` whether each `-a`/`-b` pair is identical. Score copies of the runs in a
  separate folder: the round-3 `verdicts.jsonl` files stay untouched. The T3 manifests are marked
  dirty and the T3 runs were development data, so this control is supplementary. The round-4
  held-out check is the main negative control.
- **T1 runs.** `cpu-a`/`cpu-b` and `cuda-a`/`cuda-b` are schema-1 runs without replays. They are
  reported only as identical or not through `sbv report --compare`, not as verdicts.
- **State-free calibration check.** Before any cross or model verdict, run `sbv verdict
  --heldout` on every `t4-calib-*` run that a cross or model pair uses, with the current code
  (maximum bands). If it misses D24 (per run or pooled), the cross-pair and model-pair verdicts
  that depend on it are reported as descriptive only. This is a new check on round-2 data and
  does not change the recorded round-2 results.
- **Positive controls: what counts.** Detected = ANOMALOUS or UNSTABLE. Refused = the engine
  rejects the request (ERROR with an HTTP error). Other ERROR rows are reported apart and never
  count as detection. A fault is effective when its stateful output differs from the same case
  run without the fault (same text, same engine); an ineffective fault cannot be detected and is
  reported as such. Report per backend: faults, effective faults, detected, refused, missed.
- **Faults caught (for D8).** Met when no effective fault is missed, meaning every effective fault
  is detected or refused. The paper reports the detected and refused counts separately.
- **Bit flips.** k = 1, 8, 64 on CPU and CUDA, judged with `sbv verdict ORIG --compare FLIP
  --calibration` against the matching state-free calibration, subject to the calibration check
  above. Reported as detection rates. A model whose output does not change is ineffective, as
  for faults.
- **No tuning.** No threshold, band, config or case changes after any control result is seen.

### Fault population experiment

Pre-registered on 2027-01-01, after the round-1 controls and their diagnosis
(`docs/results/controls.md`, `docs/results/controls-diagnosis.md`), before any run below.

- **Round 1 stands.** Faults caught (D8) is NOT MET, and this experiment cannot change that. It is
  a separate characterization, reported as detection rates. It answers one question: does a
  slot-payload fault raise the divergence rate across many prompts enough for the rate test to see
  it? A one-prompt fault cannot reach the threshold (diagnosis, section 1).
- **Faults.** The same 20 faults per backend as the sweep (K and V, layers 0, 5, 11, 16, 21, FA off
  and on), at the same byte offsets within their sections. Use only prompts whose cached length
  covers each offset's cell; drop none after a run.
- **Prompts.** 48 fresh texts never used before (not T3, not rounds 1-4, not the bit flips), built
  like the round-4 p5 erase cases. Each fault runs on all 48, and each prompt also runs once
  without the fault (the twin), per FA setting.
- **Judging.** The same pipeline as round 4: replay pairs against the round-4 state calibration
  (`t4-statecal4-p5-<b>`, erase pattern). Bonferroni as sbv computes it over the groups in the run.
  Per fault and backend, report: prompts where the fault changed the output against the twin,
  divergent prompts, rate-test p and threshold, band exceedances, and outcome counts.
- **No tuning.** Offsets, prompts, calibration and thresholds are fixed now. Codex stays off these
  files (fault injection).

## Acceptance criteria

- [ ] Negative controls: repeats zero `ANOMALOUS`; held-out false-positive rates per band and
      pooled, against the targets above, pasted output.
- [ ] A table of positive-control detection rates, with the misses listed.
- [ ] A verdict for every pair in the T3 runs, and a per-outcome count per probe.
- [ ] The partition hypothesis stated as supported or not, with the numbers.
- [ ] The T6 records of #10 and #5 judged with the same functions through a small adapter, buggy
      and fixed, with the result stated plainly whatever it is.
- [ ] CI green; the full check passes.
