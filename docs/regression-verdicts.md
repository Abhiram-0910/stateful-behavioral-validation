# T8 Regression Verdicts & Held-Out Calibration Report

- **Branch:** `feat/regression-eval` (merged with `upstream/main` commit `6f4a356`, PR #19, merge commit `1726c3f`)
- **Inputs evaluated:**
  - T6 probe rerun (`runs/t8-rerun-v2`, `18/18` rows `ok` on local CPU, `0` early-EOS stops)
  - D25 fixed-commit calibration runs (`runs/calib-d25/{10-default,10-bos,5-v2,3,6,1-gemma3,9-scale1,9-scale64}/fixed.json`, 48 balanced prompts each)
  - `sbv` schema-2 RunStores (`runs/t8-pairs/t6`: 34 RunStores; `runs/t8-pairs/calib`: 15 RunStores)
- **Machine:** Same local CPU host across all T6 and calibration runs (D16).
- **D8 candidate count:** deferred to project lead.

---

## Verdicts & Held-Out Summary

| Candidate / Variant / Arm | Buggy Commit | Fixed Commit | Buggy Outcomes (`sbv verdict --reference-engine`) | Fixed Outcomes (`sbv verdict --reference-engine`) | `delta_mu` Calibrated? (`samples`, `delta`) | Held-Out FP (`either band` / `delta` band) | Held-Out 95% Upper Bound | D24 (`<= 5%`) Per-Run |
|---|---|---|---|---|---|---|---|---|
| `#10` `default` (`stateful_vs_state_free`) | `69f201a2051e` | `23b0202a189c` | `EXPECTED=3` (`ANOMALOUS=0`) | `CONSISTENT=3` | No (`0` div / `24` prompts, `delta=0.0`) | `0/24` (`0.00%`) | `11.7346%` | `MISS` |
| `#10` `bos-prompts` (`stateful_vs_state_free`) | `69f201a2051e` | `23b0202a189c` | `EXPECTED=3` (`ANOMALOUS=0`) | `EXPECTED=3` | No (`15` div / `23` prompts, `delta=0.201486`) | `1/24` (`4.17%`) / `delta`: `1/22` (`4.55%`) | `18.2892%` / `delta`: `19.8122%` | `MISS` |
| `#5` `default` (`a_vs_c`) | `e5983d67043b` | `210791069bf5` | `EXPECTED=3` (`ANOMALOUS=0`) | `CONSISTENT=3` | No (`0` div / `24` prompts, `delta=0.0`) | `0/24` (`0.00%`) | `11.7346%` | `MISS` |
| `#5` `default` (`b_vs_c`, control) | `e5983d67043b` | `210791069bf5` | `EXPECTED=3` (`ANOMALOUS=0`) | `EXPECTED=3` | No (`13` div / `21` prefix [`23` rate] prompts, `c5-19k` `ERROR`, `delta=0.226147`) | `2/24` (`8.33%`) / `delta`: `2/21` (`9.52%`) | `23.9801%` / `delta`: `27.0552%` | `MISS` |
| `#3` `default` (`a_vs_c`) | `a1de614ba37d` | `08618ff8e735` | `EXPECTED=3` (`ANOMALOUS=0`) | `CONSISTENT=3` | No (`0` div / `24` prompts, `delta=0.0`) | `0/24` (`0.00%`) | `11.7346%` | `MISS` |
| `#3` `default` (`b_vs_c`, control) | `a1de614ba37d` | `08618ff8e735` | `CONSISTENT=3` | `CONSISTENT=3` | No (`13` div / `23` prompts, `delta=0.191496`) | `0/24` (`0.00%`) / `delta`: `0/20` (`0.00%`) | `11.7346%` / `delta`: `13.9108%` | `MISS` |
| `#6` `default` (`a_vs_c`) | `01612b74090d` | `d6fb3f6b49b2` | `EXPECTED=3` (`ANOMALOUS=0`) | `CONSISTENT=3` | No (`0` div / `24` prompts, `delta=0.0`) | `0/24` (`0.00%`) | `11.7346%` | `MISS` |
| `#6` `default` (`b_vs_c`, stream 0) | `01612b74090d` | `d6fb3f6b49b2` | `EXPECTED=3` (`ANOMALOUS=0`) | `CONSISTENT=3` | No (`0` div / `24` prompts, `delta=0.0`) | `0/24` (`0.00%`) | `11.7346%` | `MISS` |
| `#6` `default` (`control_no_shift_2stream_vs_1stream`) | `01612b74090d` | `d6fb3f6b49b2` | `CONSISTENT=3` | `CONSISTENT=3` | No (`0` div / `24` prompts, `delta=0.0`) | `0/24` (`0.00%`) | `11.7346%` | `MISS` |
| `#9` `attempt1-scale1` (`a_vs_c`) | `3574df84b776` | `52975342ff6b` | `EXPECTED=3` (`ANOMALOUS=0`) | `EXPECTED=3` | No (`5` div / `23` prompts, `delta=0.126635`) | `2/24` (`8.33%`) / `delta`: `2/23` (`8.70%`) | `23.9801%` / `delta`: `24.9249%` | `MISS` |
| `#9` `attempt1-scale1` (`b_vs_c`, control) | `3574df84b776` | `52975342ff6b` | `CONSISTENT=3` | `EXPECTED=3` | No (`5` div / `23` prompts, `delta=0.156944`) | `0/24` (`0.00%`) / `delta`: `0/21` (`0.00%`) | `11.7346%` / `delta`: `13.2946%` | `MISS` |
| `#9` `attempt2-scale64` (`a_vs_c`) | `3574df84b776` | `52975342ff6b` | `EXPECTED=3` (`ANOMALOUS=0`) | `CONSISTENT=3` | No (`8` div / `23` prompts, `delta=0.640565`) | `0/24` (`0.00%`) | `11.7346%` | `MISS` |
| `#9` `attempt2-scale64` (`b_vs_c`, control) | `3574df84b776` | `52975342ff6b` | `CONSISTENT=3` | `CONSISTENT=3` | No (`12` div / `22` prompts, `delta=0.519962`) | `0/24` (`0.00%`) / `delta`: `0/23` (`0.00%`) | `11.7346%` / `delta`: `12.2123%` | `MISS` |
| `#1` `gemma3` (`a_vs_c`) | `7951f601e894` | `f174553e1621` | `ERROR` (exit `2`: `6 < 20` distinct fitting prompts) | `ERROR` (exit `2`: `6 < 20` distinct fitting prompts) | No (`6` distinct 2-token prompts) | N/A | N/A | `ERROR` (exit `2`) |
| `#1` `gemma3` (`b_vs_c`, control) | `7951f601e894` | `f174553e1621` | `ERROR` (exit `2`: `6 < 20` distinct fitting prompts) | `ERROR` (exit `2`: `6 < 20` distinct fitting prompts) | No (`6` distinct 2-token prompts) | N/A | N/A | `ERROR` (exit `2`) |
| `#1` `tinyllama` (`a_vs_c`, `b_vs_c`) | `7951f601e894` | `f174553e1621` | Uncalibrated (`n_swa=0`, never reproduced) | Uncalibrated (`n_swa=0`, never reproduced) | N/A | N/A | N/A | N/A |
| **Pooled (13 runnable calibration RunStores)** | — | — | — | — | — | **`5/312` (`1.60%`)** | **`3.3399%`** | **`PASS`** |

*(Note: Passing all 15 calibration RunStores together to `--heldout` aborts with exit code `2` on `#1` `gemma3`, so the pooled line covers the 13 runnable calibration RunStores.)*

---

## Key Findings

### 1. All 13 runnable buggy arms scored `ANOMALOUS=0` (`EXPECTED=3` on every divergent buggy arm)

Three mechanical conditions recorded in `verdicts.jsonl` explain every `EXPECTED=3` verdict without rule changes:

1. **`delta_mu` was `null` (uncalibrated) on all 13 runnable calibration runs:** every runnable fitting half had fewer than 20 divergent prompts (`0` to `15` out of `23`–`24`), so margin-based rejection did not fire on any pair regardless of how large `mu_a` or `mu_b` was.
2. **Prefix difference `d` never exceeded `delta`:** every `t_star = 0` divergence (`#5` `a_vs_c`, `#3` `a_vs_c`, `#6` `a_vs_c`, `#6` `b_vs_c`) has `d = None` because there is no shared prefix before token 0, while every `t_star > 0` divergence (`#10` `default`, `#10` `bos-prompts`, `#5` `b_vs_c`, `#9` `scale1`, `#9` `scale64`) satisfied `d <= delta`.
3. **Single-prompt T6 Fisher rate test yields `p >= 0.04 > 0.01`:** each T6 arm evaluates 3 deterministic repeats of 1 prompt, which `sbv verdict` counts as `1` distinct divergent prompt vs `0/24` calibration divergences -> minimum achievable one-sided Fisher exact `p = 1/25 = 0.04 > alpha = 0.01`.

Diagnostic metrics for all divergent buggy arms (`runs/t8-pairs/t6/*/verdicts.jsonl`):

| Buggy Arm | `t_star` | `d` | `delta` | `mu_a` | `mu_b` | Calib Div Rate | Fisher `p_value` |
|---|---:|---|---|---|---|---|---:|
| `#10` `default` (`stateful_vs_state_free`) | `2` | `0.0` | `0.0` | `2.092613` | `0.622938` | `0/24` | `0.04` |
| `#10` `bos-prompts` (`stateful_vs_state_free`) | `2` | `0.032515` | `0.201486` | `1.205201` | `0.622938` | `15/24` | `0.64` |
| `#5` `default` (`a_vs_c`) | `0` | `None` | `0.0` | `0.017771` | `1.345601` | `0/24` | `0.04` |
| `#5` `default` (`b_vs_c`, control) | `8` | `0.099487` | `0.226147` | `0.153450` | `0.028332` | `13/23` | `0.583333` |
| `#3` `default` (`a_vs_c`) | `0` | `None` | `0.0` | `0.143705` | `0.303756` | `0/24` | `0.04` |
| `#6` `default` (`a_vs_c`) | `0` | `None` | `0.0` | `0.016404` | `1.996336` | `0/24` | `0.04` |
| `#6` `default` (`b_vs_c`, stream 0) | `0` | `None` | `0.0` | `0.933613` | `1.996336` | `0/24` | `0.04` |
| `#9` `attempt1-scale1` (`a_vs_c`) | `35` | `0.082838` | `0.126635` | `0.046199` | `0.032409` | `5/24` | `0.24` |
| `#9` `attempt2-scale64` (`a_vs_c`) | `1` | `0.044823` | `0.640565` | `0.263916` | `0.482497` | `8/24` | `0.36` |

### 2. `#1 [gemma3]` calibration failure (`exit 2`, `6 < 20` distinct prompts)

Both `uv run sbv verdict --heldout` and `uv run sbv verdict ... --reference-engine ...` exit with code `2` on `#1` `gemma3`:

`sbv: error: Group(..., n_predict=128, step_pattern=('complete', 'complete', 'complete'), turn_index=2): fitting half kept 6 distinct prompts (requires 20)`

In `regressions/1/repro.py`, the evaluated generation sends only the 2-token prefix `p2 = p_tokens[:2]` (`add_special=False`), and `sbv.verdict.calibration_sample_key` deduplicates fitting samples by `prompt_token_ids`. Because the 24 fitting prompts in `regressions/1/calib_prompts.jsonl` cycle through 6 even-indexed opening words before `"conducting"` (or subword splits of the opener), all 24 fitting `p_tokens[:2]` prefixes collapse to 6 distinct 2-token tuples (`< 20` required by `fit_matching_set`).

### 3. Per-run D24 `MISS` vs Pooled `PASS`

Each calibration dataset has 24 held-out prompts (`n <= 24`). With `n = 24` and even `0` false positives (`0/24`), the exact 95% Clopper-Pearson upper bound is `1 - 0.05^(1/24) = 11.7346% > 5%` (`0` FPs requires `n >= 59` held-out pairs to reach `<= 5%`), so all 13 individual runs show `MISS` on D24. When pooled across all 13 runnable calibration RunStores (`n = 312`), held-out false positives total `5/312 (1.60%)` with 95% upper bound `3.3399% <= 5%`, yielding **`PASS`**.

### 4. Early-EOS ineligibility counts

- **T6 rerun (`runs/t8-rerun-v2`):** `0` ineligible runs across all 18 rows × 3 repeats (`54/54` runs completed `128/128` generated tokens).
- **Fixed calibration (`runs/calib-d25`):** `1` early-EOS stop across all 8 × 48 calibration runs: `c5-19k` (`fitting` half) in `runs/calib-d25/5-v2/fixed.json`, where `b_control` stopped naturally at `86/128` tokens (`stop_type='eos'`). `to_pairs.py` marked `b_control` as `status="error"` (`early_eos`), excluded as `ERROR (record_error)` in `c5-5-v2-fixed-b_vs_c` (`23` eligible fitting + `24` eligible held-out), while `a_mismatch` (`128/128`) and `c_state_free` (`128/128`) kept `c5-5-v2-fixed-a_vs_c` at `48/48` eligible (`24` fitting + `24` held-out).

---

## Exact Commands Used

```bash
# 1. Rerun all 18 T6 rows (3 repeats each)
bash scripts/run_regressions.sh runs/t8-rerun-v2

# 2. Convert T6 rerun manifest and calibration indexes into sbv schema-2 RunStores
uv run python -m regressions.to_pairs runs/t8-rerun-v2/manifest.json runs/t8-pairs/t6
for name in 10-default 10-bos 5-v2 3 6 1-gemma3 9-scale1 9-scale64; do
  uv run python -m regressions.to_pairs "runs/calib-d25/${name}/fixed.json" "runs/t8-pairs/calib/${name}"
done

# 3. Judge each T6 arm against its matching fixed-commit calibration RunStore (--reference-engine)
uv run sbv verdict runs/t8-pairs/t6/c10-default-buggy-stateful_vs_state_free --reference-engine runs/t8-pairs/calib/10-default/c10-10-default-fixed-stateful_vs_state_free
uv run sbv verdict runs/t8-pairs/t6/c10-default-fixed-stateful_vs_state_free --reference-engine runs/t8-pairs/calib/10-default/c10-10-default-fixed-stateful_vs_state_free
uv run sbv verdict runs/t8-pairs/t6/c10-bos-prompts-buggy-stateful_vs_state_free --reference-engine runs/t8-pairs/calib/10-bos/c10-10-bos-fixed-stateful_vs_state_free
uv run sbv verdict runs/t8-pairs/t6/c10-bos-prompts-fixed-stateful_vs_state_free --reference-engine runs/t8-pairs/calib/10-bos/c10-10-bos-fixed-stateful_vs_state_free
for side in buggy fixed; do
  for arm in a_vs_c b_vs_c; do
    uv run sbv verdict "runs/t8-pairs/t6/c5-default-${side}-${arm}" --reference-engine "runs/t8-pairs/calib/5-v2/c5-5-v2-fixed-${arm}"
    uv run sbv verdict "runs/t8-pairs/t6/c3-default-${side}-${arm}" --reference-engine "runs/t8-pairs/calib/3/c3-3-fixed-${arm}"
    uv run sbv verdict "runs/t8-pairs/t6/c9-attempt1-scale1-${side}-${arm}" --reference-engine "runs/t8-pairs/calib/9-scale1/c9-9-scale1-fixed-${arm}"
    uv run sbv verdict "runs/t8-pairs/t6/c9-attempt2-scale64-${side}-${arm}" --reference-engine "runs/t8-pairs/calib/9-scale64/c9-9-scale64-fixed-${arm}"
    uv run sbv verdict "runs/t8-pairs/t6/c1-gemma3-${side}-${arm}" --reference-engine "runs/t8-pairs/calib/1-gemma3/c1-1-gemma3-fixed-${arm}"  # exits 2 (6 < 20 distinct prompts)
  done
  for arm in a_vs_c b_vs_c control_no_shift_2stream_vs_1stream; do
    uv run sbv verdict "runs/t8-pairs/t6/c6-default-${side}-${arm}" --reference-engine "runs/t8-pairs/calib/6/c6-6-fixed-${arm}"
  done
done

# 4. Run D24 held-out check across the 13 runnable calibration RunStores
uv run sbv verdict \
  --heldout runs/t8-pairs/calib/10-bos/c10-10-bos-fixed-stateful_vs_state_free \
  --heldout runs/t8-pairs/calib/10-default/c10-10-default-fixed-stateful_vs_state_free \
  --heldout runs/t8-pairs/calib/3/c3-3-fixed-a_vs_c \
  --heldout runs/t8-pairs/calib/3/c3-3-fixed-b_vs_c \
  --heldout runs/t8-pairs/calib/5-v2/c5-5-v2-fixed-a_vs_c \
  --heldout runs/t8-pairs/calib/5-v2/c5-5-v2-fixed-b_vs_c \
  --heldout runs/t8-pairs/calib/6/c6-6-fixed-a_vs_c \
  --heldout runs/t8-pairs/calib/6/c6-6-fixed-b_vs_c \
  --heldout runs/t8-pairs/calib/6/c6-6-fixed-control_no_shift_2stream_vs_1stream \
  --heldout runs/t8-pairs/calib/9-scale1/c9-9-scale1-fixed-a_vs_c \
  --heldout runs/t8-pairs/calib/9-scale1/c9-9-scale1-fixed-b_vs_c \
  --heldout runs/t8-pairs/calib/9-scale64/c9-9-scale64-fixed-a_vs_c \
  --heldout runs/t8-pairs/calib/9-scale64/c9-9-scale64-fixed-b_vs_c
```

D8 candidate count: deferred to project lead.

## Round 2 (paper run, Abhiram's laptop)

Pre-registered rule: `docs/tasks/T8-regression-evaluation.md`, "Round 2". Command, from a clean
worktree at `git_head`: `bash scripts/run_regressions.sh --round2 runs/t8-round2`. The verbatim
summary is in [`results/t8-round2-summary.txt`](results/t8-round2-summary.txt). Its only change
from the printed text: the home-directory prefix `/home/<user>/` is written as `~/`.

- **Wall time:** 3:16:55, exit 0.
- **git_head:** `6a1bdd8202b7460ac904a147a7f05320dd87e0d1` (manifest `mode` `round2`).
- **Clean tree:** the manifest has no dirty field; git status was empty before and after the run.
- **Repro entries:** 18, of which 16 are `ok` and 2 are `skipped_unreproduced_in_t6` (#1 TinyLlama
  fixed and buggy, `n_swa=0`).
- **Pooled D24 (fixed held-out):** `pooled 5/360 (1.39%, 95% upper 2.8980%) target <= 5% PASS`.

Every arm, as printed. "Buggy p" comes from the buggy arm's rate test and "Fixed p" from the
fixed side's held-out rate test. Both sides use the same `k` and threshold (`0.01/k`).

| Candidate | Variant | Arm | Buggy p | k | Threshold | SIGNIFICANT | Fixed p | SIGNIFICANT |
|---|---|---|---|---|---|---|---|---|
| #10 | default | `stateful_vs_state_free` (BUG) | 3.10101e-14 | 1 | 0.01 | yes | 1 | no |
| #10 | bos-prompts | `stateful_vs_state_free` (BUG) | 0.000779619 | 1 | 0.01 | yes | 0.267165 | no |
| #5 | default | `a_vs_c` (BUG) | 5.67846e-13 | 2 | 0.005 | yes | 1 | no |
| #5 | default | `b_vs_c` (CTRL) | 0.452117 | 2 | 0.005 | no | 0.452117 | no |
| #3 | default | `a_vs_c` (BUG) | 3.10101e-14 | 2 | 0.005 | yes | 1 | no |
| #3 | default | `b_vs_c` (CTRL) | 0.113509 | 2 | 0.005 | no | 0.113509 | no |
| #6 | default | `a_vs_c` (BUG) | 3.10101e-14 | 3 | 0.00333333 | yes | 1 | no |
| #6 | default | `b_vs_c` (BUG) | 3.10101e-14 | 3 | 0.00333333 | yes | 1 | no |
| #6 | default | `control_no_shift_2stream_vs_1stream` (CTRL) | 1 | 3 | 0.00333333 | no | 1 | no |
| #1 | gemma3 | `a_vs_c` (BUG) | 7.75251e-13 | 2 | 0.005 | yes | 1 | no |
| #1 | gemma3 | `b_vs_c` (CTRL) | 1 | 2 | 0.005 | no | 1 | no |
| #9 | attempt1-scale1 | `a_vs_c` (BUG) | 0.877592 | 2 | 0.005 | no | 0.877592 | no |
| #9 | attempt1-scale1 | `b_vs_c` (CTRL) | 1 | 2 | 0.005 | no | 0.5 | no |
| #9 | attempt2-scale64 | `a_vs_c` (BUG) | 4.24025e-06 | 2 | 0.005 | yes | 0.190065 | no |
| #9 | attempt2-scale64 | `b_vs_c` (CTRL) | 1 | 2 | 0.005 | no | 0.118762 | no |

D8 regression count (pre-registered rule, docs/tasks/T8-regression-evaluation.md, Round 2): 6 regressions meet it: #10 (both variants), #5, #3, #6 (both bug arms), #1 (Gemma 3), #9 (attempt 2 only: synthetic LoRA at scale 64 with ignore-eos; attempt 1 not detected, as in T6), over 5 kinds of state (parallel slots, slot save/restore, context shift, KV-cache reuse across turns, prompt / prefix cache). Not counted: #14 (withdrawn before any run), #13 (pending its own batch), #1 TinyLlama (never reproduced). Negative controls pass (T4 round 4; T8 pooled 5/360, upper 2.90%). Full D8 also needs the fault and repeat controls, which have not run yet.

## Round 2, candidate #13 (paper run, Abhiram's laptop, 2027-01-02)

Same pre-registered rule as the batch above, which already included #13 (2026-12-30). It ran as its
own batch because its runner support was merged later. Command, from a clean worktree at `git_head`:
`uv run bash scripts/run_regressions.sh --round2 runs/t8-round2-c13 13`. Summary:
[`results/t8-round2-c13-summary.txt`](results/t8-round2-c13-summary.txt), with the home directory
written as `~/`.

- **Wall time:** 2:30, exit 0. **Repro entries:** 2, both `ok`.
- **git_head:** `b20def60ed362111ea5f9efbd00b7cf2c96fe475`. The manifest records a clean tree at the
  start and at the end (`sbv_git_dirty` false).
- **Evidence audit:** CLEAN for this batch
  ([`results/t8-round2-c13-audit.txt`](results/t8-round2-c13-audit.txt)) and for the batch above
  ([`results/t8-round2-audit.txt`](results/t8-round2-audit.txt)): no non-finite value, no missing
  index list, and every model and LoRA hash as declared.
- **Earlier start that produced nothing:** the same command without `uv run` stopped at once, because
  the system Python has no `sbv` package. No engine started and no file was written, so this is the
  only #13 round-2 run.

| Candidate | Variant | Arm | Buggy divergent | Buggy p | k | Threshold | SIGNIFICANT | Fixed p | SIGNIFICANT |
|---|---|---|---|---|---|---|---|---|---|
| #13 | attempt2 | `step2_vs_state_free_scale0` (BUG) | 24/24 | 3.10101e-14 | 2 | 0.005 | yes | 1 | no |
| #13 | attempt2 | `control_scale0_vs_state_free_scale0` (CTRL) | 0/24 | 1 | 2 | 0.005 | no | 1 | no |

On the fixed commit, 0 of 24 held-out pairs were outside a band in each arm.

**#13 meets the D8 regression rule.** Its state is the slot prompt cache across a LoRA scale change.

**Pooled D24 over every candidate's fixed held-out half**, as the rule defines it (15 calibrations
above and these 2): `pooled 5/408 (1.23%, 95% upper 2.5593%) target <= 5% PASS`. The `MISS` in the #13
summary comes from its sample size: 0/24 and 0/48 cannot reach an upper bound of 5%, as the rule
notes. The `Round 4 MISS` line that `--heldout` also prints applies round 4's per-run gate, which is
not part of the T8 rule.

**Final D8 regression count: 7.** #10, #5, #3, #6, #1 (Gemma 3), #9 (attempt 2) and #13, over the same
5 kinds of state (#13 is counted under prompt cache). This replaces the count of 6 above, where #13
was pending. **D8 in full is still not met**, because injected faults were missed
([`results/controls.md`](results/controls.md)).
