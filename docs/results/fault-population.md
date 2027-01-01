# T4 fault population experiment

This experiment was pre-registered in `docs/tasks/T4-verdicts.md`, "Fault population experiment"
(PR #33, main `9c04b1e`), before any run. **Round 1 stands: faults caught (D8) is NOT MET.**
This is a separate characterization, reported as detection rates. Its question: does a
slot-payload fault raise the divergence rate across many prompts enough for the rate test to see
it?

All outputs are in `docs/results/fault-population/`. The only change in them is that every
`/home/<user>/` path is written as `~/`. Reversing that substitution gives back each file byte for
byte.

## Design (fixed at `913d677` before any run)

- **Configs:** `configs/t4-fault-population-{cpu,cuda}.toml`, built by `build_configs.py.txt` and
  tested by `tests/unit/test_t4_fault_population.py`. `[run]`, `[engine]`, `[model]` and
  `[server]` are those of the fault sweep: FA off and on, f16 K/V, ubatch 512.
- **Faults:** the sweep's 20 faults per backend: K and V, layers 0, 5, 11, 16, 21, FA off and on.
  - Each sits at the sweep's byte within its section: 12-byte header + data byte 1737, xor 255.
  - Offsets come from the end of the file and use the prompt's own cell count n:
    - K layer l: −(44 − l)·(12 + 512n) + 1749;
    - V layer l: −(22 − l)·(12 + 512n) + 1749.
  - For n = 6 they equal the sweep's offsets (tested).
- **Prompts:** 48 fresh passages from 45 of the round-4 source books (public-domain U.S.
  government booklets, Project Gutenberg), built like the round-4 `sc4-p5p` cases:
  - turn 0: 4–7 tokens, BOS included (n = 4: 1, 5: 12, 6: 30, 7: 5), n_predict 1;
  - reply: 30–34 tokens;
  - turn 1: 6–10 tokens;
  - lengths from the real `/tokenize` of the pinned CPU build.
- **Freshness:** no text and no five-word sequence occurs in any other config: T1, T3, rounds 1–4,
  the bit flips and the sweep. The test asserts this.
- **Coverage:** every n ≥ 4, so each fault's byte is inside its section's data and its cell is
  below n. Every turn-1 prompt starts with its n turn-0 tokens, so all n cells are reused. No
  prompt was dropped.
- **Twins:** each prompt also runs without the fault in both configurations (`p900`).
- **Groups:** case ids are `p<code>-n<n>-<prompt>`. sbv names a probe after a `p<digits>-`
  prefix, so each fault, and the twin, is one group of 48 prompts per configuration: 22 replay
  groups.
- **Scoring:**
  - `sbv verdict RUN --calibration t4-statecal4-p5-<b> --calibration t4-calib-p1-<b>`;
  - replay pairs use the round-4 state calibration;
  - `t4-calib-p1` serves only the FA off/on cross pairs, which sbv requires a calibration for
    (as in the controls).
- **Bonferroni:** sbv's own, over the 23 tested groups in each run (22 replay groups plus the
  turn-1 P3 cross group): 0.01 / 23 = 0.000435.

## Runs

| Run | Records | Error records | Wall time | Tree |
|---|---|---|---|---|
| t4-fault-population-cpu | 2112/2112 | 0 | 1:14:19 | `913d677`, clean, `sbv_git_dirty false` |
| t4-fault-population-cuda | 2112/2112 | 0 | 40:00 | `913d677`, clean, `sbv_git_dirty false` |

- Both ran from `../sbv-main`, CPU first, exit 0. Nothing else ran on the laptop.
- No restore was refused.
- In every judged row, ERROR, INPUT_MISMATCH, UNSTABLE and UNATTRIBUTED are 0, so the table
  omits them.
- "Changed vs twin: any" counts the prompts whose last turn differs from the twin in a token or a
  top-10 log-probability. "Tokens" counts those whose tokens differ.

## CPU

| Fault | FA | Changed vs twin: any / tokens (of 48) | Refused | Judged (early EOS) | Divergent judged | Rate-test p | ≤ 0.000435 | d > delta | mu > delta_mu | Either band | CONSISTENT | EXPECTED | ANOMALOUS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K l0 | off | 48 / 39 | 0 | 48 (0) | 38 | 0.4087 | no | 0 | 1 | 1 | 10 | 37 | 1 |
| K l0 | on | 48 / 42 | 0 | 48 (0) | 40 | 0.04447 | no | 1 | 1 | 2 | 7 | 39 | 2 |
| K l5 | off | 48 / 38 | 0 | 48 (0) | 35 | 0.7515 | no | 2 | 0 | 2 | 12 | 34 | 2 |
| K l5 | on | 48 / 39 | 0 | 48 (0) | 36 | 0.3213 | no | 1 | 3 | 4 | 11 | 33 | 4 |
| K l11 | off | 48 / 31 | 0 | 48 (0) | 35 | 0.7515 | no | 0 | 0 | 0 | 13 | 35 | 0 |
| K l11 | on | 48 / 39 | 0 | 48 (0) | 33 | 0.6553 | no | 0 | 2 | 2 | 15 | 31 | 2 |
| K l16 | off | 48 / 31 | 0 | 48 (0) | 36 | 0.6489 | no | 0 | 1 | 1 | 12 | 35 | 1 |
| K l16 | on | 48 / 36 | 0 | 47 (1) | 39 | 0.05185 | no | 1 | 4 | 4 | 8 | 35 | 4 |
| K l21 | off | 48 / 20 | 0 | 48 (0) | 36 | 0.6489 | no | 0 | 3 | 3 | 12 | 33 | 3 |
| K l21 | on | 48 / 21 | 0 | 48 (0) | 36 | 0.3213 | no | 0 | 2 | 2 | 12 | 34 | 2 |
| V l0 | off | 48 / 48 | 0 | 47 (1) | 47 | 1.088e-05 | yes | 0 | 39 | 39 | 0 | 0 | 47 |
| V l0 | on | 48 / 48 | 0 | 48 (0) | 47 | 4.818e-06 | yes | 0 | 44 | 44 | 1 | 0 | 47 |
| V l5 | off | 48 / 42 | 0 | 47 (1) | 43 | 0.01172 | no | 4 | 13 | 14 | 3 | 30 | 14 |
| V l5 | on | 48 / 44 | 0 | 48 (0) | 45 | 0.0002232 | yes | 3 | 14 | 14 | 3 | 0 | 45 |
| V l11 | off | 48 / 44 | 0 | 48 (0) | 43 | 0.02636 | no | 8 | 15 | 20 | 3 | 25 | 20 |
| V l11 | on | 48 / 40 | 0 | 48 (0) | 44 | 0.0009329 | no | 8 | 21 | 24 | 4 | 20 | 24 |
| V l16 | off | 48 / 37 | 0 | 46 (2) | 41 | 0.03493 | no | 1 | 7 | 7 | 5 | 34 | 7 |
| V l16 | on | 48 / 38 | 0 | 48 (0) | 38 | 0.1429 | no | 2 | 8 | 8 | 10 | 30 | 8 |
| V l21 | off | 48 / 24 | 0 | 48 (0) | 35 | 0.7515 | no | 0 | 5 | 5 | 13 | 30 | 5 |
| V l21 | on | 48 / 20 | 0 | 48 (0) | 40 | 0.04447 | no | 0 | 4 | 4 | 8 | 36 | 4 |
| twin (no fault) | off | 0 / 0 | 0 | 48 (0) | 34 | 0.8341 | no | 0 | 0 | 0 | 14 | 34 | 0 |
| twin (no fault) | on | 0 / 0 | 0 | 48 (0) | 37 | 0.2229 | no | 0 | 3 | 3 | 11 | 34 | 3 |

**CPU:**
- The rate test fires for **3 of 20** faults: V l0 (FA off and on) and V l5 (FA on).
- **None of the 10 K faults** is seen by the rate test, and they reach 0–4 band exceedances of 48.
- Every fault changes the output on 48/48 prompts (tokens on 20–48).
- The twin groups have 0 and 3 ANOMALOUS.

## CUDA

| Fault | FA | Changed vs twin: any / tokens (of 48) | Refused | Judged (early EOS) | Divergent judged | Rate-test p | ≤ 0.000435 | d > delta | mu > delta_mu | Either band | CONSISTENT | EXPECTED | ANOMALOUS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K l0 | off | 48 / 26 | 0 | 48 (0) | 26 | 0.2879 | no | 1 | 1 | 2 | 21 | 25 | 2 |
| K l0 | on | 48 / 25 | 0 | 48 (0) | 26 | 0.3675 | no | 1 | 1 | 1 | 22 | 25 | 1 |
| K l5 | off | 48 / 26 | 0 | 48 (0) | 27 | 0.2056 | no | 1 | 2 | 2 | 21 | 25 | 2 |
| K l5 | on | 48 / 26 | 0 | 48 (0) | 28 | 0.1936 | no | 1 | 3 | 4 | 20 | 24 | 4 |
| K l11 | off | 48 / 20 | 0 | 48 (0) | 25 | 0.3829 | no | 0 | 0 | 0 | 23 | 25 | 0 |
| K l11 | on | 48 / 21 | 0 | 48 (0) | 19 | 0.9337 | no | 0 | 0 | 0 | 29 | 19 | 0 |
| K l16 | off | 48 / 22 | 0 | 48 (0) | 26 | 0.2879 | no | 2 | 1 | 2 | 21 | 25 | 2 |
| K l16 | on | 48 / 26 | 0 | 48 (0) | 24 | 0.5737 | no | 1 | 2 | 2 | 24 | 22 | 2 |
| K l21 | off | 48 / 11 | 0 | 48 (0) | 27 | 0.2056 | no | 2 | 2 | 3 | 21 | 24 | 3 |
| K l21 | on | 48 / 21 | 0 | 48 (0) | 26 | 0.3675 | no | 0 | 3 | 3 | 22 | 23 | 3 |
| V l0 | off | 48 / 48 | 0 | 47 (1) | 47 | 1.299e-13 | yes | 0 | 42 | 42 | 0 | 0 | 47 |
| V l0 | on | 48 / 45 | 0 | 48 (0) | 45 | 1.98e-09 | yes | 0 | 44 | 44 | 3 | 0 | 45 |
| V l5 | off | 48 / 40 | 0 | 48 (0) | 41 | 1.143e-06 | yes | 19 | 20 | 33 | 4 | 0 | 44 |
| V l5 | on | 48 / 39 | 0 | 47 (1) | 39 | 1.906e-05 | yes | 9 | 18 | 21 | 6 | 0 | 41 |
| V l11 | off | 48 / 41 | 0 | 48 (0) | 40 | 4.996e-06 | yes | 15 | 18 | 29 | 5 | 0 | 43 |
| V l11 | on | 48 / 39 | 0 | 48 (0) | 37 | 0.0004479 | no | 13 | 21 | 25 | 10 | 13 | 25 |
| V l16 | off | 48 / 30 | 0 | 46 (2) | 31 | 0.01402 | no | 4 | 9 | 11 | 14 | 21 | 11 |
| V l16 | on | 48 / 30 | 0 | 48 (0) | 31 | 0.04826 | no | 5 | 12 | 12 | 17 | 19 | 12 |
| V l21 | off | 48 / 16 | 0 | 48 (0) | 28 | 0.1391 | no | 0 | 5 | 5 | 20 | 23 | 5 |
| V l21 | on | 48 / 13 | 0 | 48 (0) | 23 | 0.6729 | no | 0 | 1 | 1 | 25 | 22 | 1 |
| twin (no fault) | off | 0 / 0 | 0 | 48 (0) | 26 | 0.2879 | no | 0 | 0 | 0 | 22 | 26 | 0 |
| twin (no fault) | on | 0 / 0 | 0 | 48 (0) | 21 | 0.835 | no | 0 | 0 | 0 | 27 | 21 | 0 |

**CUDA:**
- The rate test fires for **5 of 20** faults: V l0 (off, on), V l5 (off, on) and V l11 (off).
- V l11 (on) misses by a small margin: p = 0.0004479 against 0.0004348.
- **None of the 10 K faults** is seen by the rate test, and they reach 0–4 band exceedances of 48.
- Every fault changes the output on 48/48 prompts (tokens on 11–48).
- The twin groups have 0 ANOMALOUS.

## Also in the output

- The P3 cross_config pairs compare the two faulted configurations with each other. They are not
  part of this experiment.
  - CPU: ERROR 528 (turn 0, n_predict 1, no calibration), CONSISTENT 84, EXPECTED 329,
    ANOMALOUS 110.
  - CUDA: ERROR 528, CONSISTENT 159, EXPECTED 225, ANOMALOUS 140.
- No offset, prompt, calibration or threshold was changed after a result.
