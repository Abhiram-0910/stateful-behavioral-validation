# T4 controls on the round-4 pipeline

The rules are in `docs/tasks/T4-verdicts.md`, "Controls on the round-4 pipeline". They were
pre-registered in PR #30 (main `bb1f748`) before any control ran. **Correction (2027-01-02):**
that holds for the fault sweep, the bit flips and their twins. The T3 and T3r runs scored in sections 2
and 4 were made on 2026-12-17 and 2026-12-18, before the rule. They are development data, and the T3
refusals and the accepted payload fault were already logged then. No number changes. Every output is in
`docs/results/controls/`. The only change in those files: each `/home/<user>/` path is written
as `~/`. Reversing that substitution gives back each original file byte for byte, except
`scripts/score.sh.txt`, whose original comment already contained a literal `~/`.

## Provenance

- **Engine:** llama.cpp `1579b02545274244eb159d204218d8dfab37baf0`. **Model:** TinyLlama 1.1B
  Q4_K_M (`9fecc3b3…`) and its three bit-flipped copies (rows in `scripts/models.tsv`).
- **Configs:** the bit-flip configs and the no-fault twin were committed and pushed at `7c9804c`
  before any control ran. The fault sweep config was already on main.
- **Run tree:** the controls ran from the clean worktree `../sbv-main`, detached at `7c9804c`.
  `git status --porcelain` was empty before each run (`runs-summary.txt`), and every manifest
  has `sbv_git_dirty false`.
- **Scoring:** sbv `7c9804c`; its `src/` is identical to `bb1f748`. The repeats, the fault sweep
  and the bit flips were scored on copies under `~/sbv-controls-logs/score`, so the round-3
  `verdicts.jsonl` files are untouched.
- **Calibrations:**
  - replay pairs: the round-4 runs `../sbv-r4/runs/t4-statecal4-{p1,p2,p4,p5}-<b>`;
  - cross and model pairs: `runs/t4-calib-*`.
- **Scripts:** `scripts/run_all.sh.txt`, `scripts/score.sh.txt` and `scripts/tally.py.txt`.
  The tally reads the verdict rows and records. It adds no rule beyond the spec's.

| Run | Records | Error records | Wall time |
|---|---|---|---|
| t4-fault-sweep-cpu | 40/40 | 0 | 1:29 |
| t4-fault-baseline-cpu | 4/4 | 0 | 0:10 |
| t4-fault-sweep-cuda | 40/40 | 0 | 0:49 |
| t4-fault-baseline-cuda | 4/4 | 0 | 0:06 |
| t4-bitflip-{orig,k1,k8,k64}-cpu | 48/48 each | 0 | 2:06–2:09 each |
| t4-bitflip-{orig,k1,k8,k64}-cuda | 48/48 each | 0 | 0:55–0:57 each |

All 12 runs exited with code 0.

## 1. State-free calibration check

One `sbv verdict` call ran with `--heldout` for each of the 10 `t4-calib-*` runs. The full
output is `calcheck.txt`; the run, pooled and PASS/MISS lines are below, verbatim.

```
run ~/NewProjects/stateful-behavioral-validation/runs/t4-calib-p1-cpu 65/2760 (2.36%, 95% upper 2.8873%) target <= 5% PASS
run ~/NewProjects/stateful-behavioral-validation/runs/t4-calib-p1-cuda 35/2811 (1.25%, 95% upper 1.6475%) target <= 5% PASS
run ~/NewProjects/stateful-behavioral-validation/runs/t4-calib-p2-cpu 62/1278 (4.85%, 95% upper 5.9592%) target <= 5% MISS
run ~/NewProjects/stateful-behavioral-validation/runs/t4-calib-p2-cuda 25/1288 (1.94%, 95% upper 2.7004%) target <= 5% PASS
run ~/NewProjects/stateful-behavioral-validation/runs/t4-calib-p4-cpu 49/2766 (1.77%, 95% upper 2.2423%) target <= 5% PASS
run ~/NewProjects/stateful-behavioral-validation/runs/t4-calib-p4-cuda 56/2788 (2.01%, 95% upper 2.5030%) target <= 5% PASS
run ~/NewProjects/stateful-behavioral-validation/runs/t4-calib-short-p1-cpu 81/2880 (2.81%, 95% upper 3.3737%) target <= 5% PASS
run ~/NewProjects/stateful-behavioral-validation/runs/t4-calib-short-p1-cuda 73/2880 (2.53%, 95% upper 3.0713%) target <= 5% PASS
run ~/NewProjects/stateful-behavioral-validation/runs/t4-calib-short-p4-cpu 56/2880 (1.94%, 95% upper 2.4233%) target <= 5% PASS
run ~/NewProjects/stateful-behavioral-validation/runs/t4-calib-short-p4-cuda 67/2880 (2.33%, 95% upper 2.8435%) target <= 5% PASS
pooled 569/25211 (2.26%, 95% upper 2.4169%) target <= 5% PASS
Round 4 MISS (every run and pooled upper bound <= 5%)
```

- "Round 4" is the CLI's fixed label. This is the new check on round-2 data, and the recorded
  round-2 results are unchanged.
- One run misses: `t4-calib-p2-cpu`, upper bound 5.96%. Under the pre-registered rule, the cross
  pairs that depend on it are **descriptive only**: the T3 P2 CPU cross pairs at n_predict 16
  and 200. Every other cross pair, and every model pair (`t4-calib-p1-<b>`), is calibrated.

## 2. Repeats (negative, supplementary)

Each of the 20 T3 and T3r runs was scored separately, healthy cases only. The full outputs are
`repeats/*.verdict.txt` and the per-run counts are in `tally.txt`. Early-EOS pairs are excluded,
as in the CLI summary.

| Pairs | Judged | ANOMALOUS |
|---|---|---|
| replay (state calibration) | 236 | **0** |
| cross_config, calibrated | 254 | **12** |
| cross_config, descriptive (t3-p2-cpu) | 6 | 2 |

- The spec's target is zero ANOMALOUS. **The target is not met: 12 ANOMALOUS**, all of them
  first-turn (turn 0) cross_config pairs, none replay.
- The 12 are 3 distinct pairs. Each appears in `-a` and in `-b`, and in both T3 and T3r, since
  both hold the same `p1-chat` first turn:
  - CUDA, FA off vs on, `p1-chat` turn 0, n_predict 8: d 0.1314 > delta 0.1281.
  - CPU, two T3-P4 KV-type contrasts on `p1-chat` turn 0, n_predict 8: margin flags, with mu_b
    0.2641 > delta_mu 0.2522 and mu_b 0.3726 > delta_mu 0.2209.
- Descriptive: `t3-p2-cpu-{a,b}` `p2-growth` turn 0, d 0.1628 > delta 0.1546.
- **Identity:** every `-a`/`-b` pair is identical (`identity/t3*.txt`). An example line:
  "identical 2306/2306 tokens in 50 pair(s); logprobs and top-k identical on those tokens".
  Each ANOMALOUS therefore appears twice from one engine output.

## 3. T1 runs (identity only)

| Comparison | Result |
|---|---|
| `cpu-a` vs `cpu-b` | differences: none; identical 1776/1776 tokens in 32 pairs, logprobs and top-k identical |
| `cuda-a` vs `cuda-b` | differences: none; identical 1840/1840 tokens in 32 pairs, logprobs and top-k identical |

## 4. Positive: slot-payload faults

Each fault is counted once per configuration (FA off and on), using the replay verdict of the
faulted turn.

- **Effective:** the last turn differs from the no-fault twin `t4-fault-baseline-<b>` for the same
  configuration, in a token or in a top-10 log-probability. The twin is the same case without the
  corrupt step, committed before any run.
- **T3 baselines:**
  - `p5-fault-header` and `p5-fault-payload` are compared with `p5-erase` from the same run;
  - `p5-fault-partial` is compared with the twin.
- **Refused:** the engine rejected the restore with an HTTP error.
- Full outputs: `faults/*.verdict.txt` and `tally.txt`.

| Set | Backend | Faults | Effective | Detected | Refused | Missed |
|---|---|---|---|---|---|---|
| Fault sweep | CPU | 20 | 20 | 2 | 0 | 18 |
| Fault sweep | CUDA | 20 | 20 | 4 | 0 | 16 |
| T3 fault cases | CPU | 24 | 20 | 0 | 16 | 4 |
| T3 fault cases | CUDA | 24 | 20 | 0 | 16 | 4 |

- **Detected:**
  - `fault-v-l00` is ANOMALOUS on both backends and both configs;
  - `fault-v-l11` is ANOMALOUS on CUDA, both configs.
- **Missed on the sweep:** every K fault, and V at layers 5, 16 and 21 (plus 11 on CPU). They came
  out EXPECTED or CONSISTENT.
  - The faults change tokens in 17 of 20 cases on CPU and 13 of 20 on CUDA; the rest differ only
    in log-probabilities.
- **T3:**
  - `p5-fault-header` and `p5-fault-partial` are refused every time: `restore accepted false,
    http_status 400`. The partial offset (−3084) is the start of the last V section, a type and
    size field, which is why the sweep places its offsets in data.
  - `p5-fault-payload` is effective in the T3 runs and ineffective in the T3r runs. In T3 the next
    turn reuses all 13 cells, including the corrupted last V cell. In T3r it reuses 6
    (`cache_n` 13 vs 6), so the corrupted cell is never read. In T3 it is missed (EXPECTED).
- **Reading of "refused":** the header and partial restores were rejected with HTTP 400. sbv records this as a
  state event, the record stays `ok`, and the verdict row is CONSISTENT, not ERROR. I counted it
  as refused under "the engine rejects the request". It does not match the parenthetical
  "(ERROR with an HTTP error)". The faults-caught result below is the same under either reading.
- The 10 sweep cross_config pairs (FA off vs on, both faulted) are not detection units. They
  come out ERROR=10 (turn 0, n_predict 1, no calibration), EXPECTED and CONSISTENT, plus 3
  ANOMALOUS on each backend.

**Faults caught (for D8): NOT MET.** 34 effective sweep faults and 8 effective T3 faults are
missed; 6 sweep faults are detected and 32 T3 faults are refused.

The first scoring attempt of the sweep stopped with exit 2: "no matching calibration pairs" for
the FA cross pairs (`faults/*.verdict-attempt1.txt`). My command had supplied only
`statecal4-p5`. The sweep was scored again with the same calibration set as the repeats. Nothing
else changed.

## 5. Positive: bit flips (state-free, `--compare`)

The comparison is `t4-bitflip-orig-<b>` against the k-bit copy of `blk.11.attn_v.weight`, with
`--calibration runs/t4-calib-p1-<b>` (calibrated: that run passed the check above).

- Effective = any token or top-10 log-probability differs from the original.
- The original run matches `t4-calib-p1-<b>` at the same configuration 48/48, so these
  differences are not run-to-run noise.

| k | Backend | Judged pairs | Early EOS | Effective pairs (tokens differ) | Detected | Rate |
|---|---|---|---|---|---|---|
| 1 | CPU | 46 | 2 | 48/48 (35) | 0 | 0.0% |
| 8 | CPU | 47 | 1 | 48/48 (37) | 0 | 0.0% |
| 64 | CPU | 47 | 1 | 48/48 (39) | 0 | 0.0% |
| 1 | CUDA | 48 | 0 | 48/48 (24) | 0 | 0.0% |
| 8 | CUDA | 47 | 1 | 48/48 (29) | 0 | 0.0% |
| 64 | CUDA | 47 | 1 | 48/48 (30) | 2 | 4.3% |

All six models are effective. Each missed pair came out EXPECTED or CONSISTENT.

## Summary

- **The calibration check misses on one run** (`t4-calib-p2-cpu`), so the P2 CPU cross pairs are
  descriptive.
- **Repeats:**
  - 0 ANOMALOUS in 236 replay pairs and 12 in 254 calibrated cross pairs (3 distinct pairs), so
    the zero target is not met;
  - every repeat is identical to its `-a` run.
- **T1:** both pairs are identical.
- **Faults:**
  - sweep: 6/40 detected;
  - T3 fault cases: 32/48 refused (all header and partial faults), 0 detected, 8 effective
    payload faults missed;
  - faults caught: **not met**.
- **Bit flips:** 2/282 judged pairs detected, both at k = 64 on CUDA.

No threshold, band, config or case was changed after any result.
