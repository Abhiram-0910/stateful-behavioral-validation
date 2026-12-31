# T4 Round 4 results: state calibration, held-out D24

Pre-registered rule: `docs/tasks/T4-verdicts.md`, "Round 4". Result: **Round 4 PASS**.

## Provenance

- **Runs:** made with sbv at `0ada72aae2a72526711bd4730ec61d89ad6cd8eb`, from a dedicated
  worktree detached at that commit. The engine is llama.cpp
  `1579b02545274244eb159d204218d8dfab37baf0` (CPU and CUDA builds), and the model is
  TinyLlama 1.1B Chat Q4_K_M.
- **Clean tree:** `git status --porcelain` was empty before each of the 8 runs. Every run's
  `manifest.json` records `sbv_git_commit` `0ada72a` and `sbv_git_dirty` `false`.
- **Machine:** Abhiram's laptop. Runs went one at a time, all four CPU configs first and then
  all four CUDA configs, with nothing else running on the laptop. An earlier start was stopped
  at 524 of 2880 records of p1 CPU when the laptop had to close. Those records are archived
  and not used. All 8 runs below started again from empty.
- **Scoring:** sbv at `6a1bdd8202b7460ac904a147a7f05320dd87e0d1`, from a clean worktree at
  that commit. It was one command, which took 49 s and exited 0:
  `uv run sbv verdict --heldout <run>`, with `--heldout` repeated for the 8 runs in the order
  p1, p5, p4, p2, CPU before CUDA.
- **Full output:** [`round4-verdict.txt`](round4-verdict.txt), 380 lines. Its only change
  from the printed text: the home-directory prefix `/home/<user>/` is written as `~/`.

## Runs

The last column counts replayed turns that stopped on EOS before their `n_predict`. It is
counted from the records.

| Run | Exit | Records | Error records | Wall time | Early-EOS turns / replayed turns |
|---|---|---|---|---|---|
| p1 CPU | 0 | 2880 | 0 | 2:19:01 | 146 / 3840 |
| p5 CPU | 0 | 3840 | 0 | 2:27:10 | 150 / 3840 |
| p4 CPU | 0 | 4800 | 0 | 3:36:21 | 213 / 5760 |
| p2 CPU | 0 | 3240 | 0 | 4:59:27 | 133 / 4320 |
| p1 CUDA | 0 | 2880 | 0 | 54:31 | 138 / 3840 |
| p5 CUDA | 0 | 3840 | 0 | 1:20:12 | 143 / 3840 |
| p4 CUDA | 0 | 4800 | 0 | 1:32:13 | 182 / 5760 |
| p2 CUDA | 0 | 3240 | 0 | 1:32:26 | 100 / 4320 |

Every run has 0 not-exercised turns.

## Eligible texts per matching set

This is the smallest count over the configs of each backend. A text counts as early-EOS if
its original turn or any of its replays stopped on EOS early. That is stricter than the
pair rule `sbv verdict` applies, so these are lower bounds.

| Probe and set | Planned per half | Smallest eligible, CPU | Smallest eligible, CUDA |
|---|---|---|---|
| p1 turn 1 | 240 | 229 | 233 |
| p1 turn 2 | 240 | 222 | 223 |
| p5 erase | 240 | 225 | 226 |
| p5 restart | 240 | 226 | 230 |
| p2 turn 1 (n_predict 16) | 270 | 269 | 269 |
| p2 turn 2 (n_predict 200) | 270 | 245 | 251 |
| p4, 12 sets per backend | 120 | 109 | 111 |

## D24, as printed

```
early EOS ~/NewProjects/sbv-r4/runs/t4-statecal4-p1-cpu fitting excluded text IDs=20 pairs=41
early EOS ~/NewProjects/sbv-r4/runs/t4-statecal4-p1-cpu held-out excluded text IDs=27 pairs=47
run ~/NewProjects/sbv-r4/runs/t4-statecal4-p1-cpu 2/913 (0.22%, 95% upper 0.6880%) target <= 5% PASS
early EOS ~/NewProjects/sbv-r4/runs/t4-statecal4-p1-cuda fitting excluded text IDs=22 pairs=39
early EOS ~/NewProjects/sbv-r4/runs/t4-statecal4-p1-cuda held-out excluded text IDs=22 pairs=42
run ~/NewProjects/sbv-r4/runs/t4-statecal4-p1-cuda 15/918 (1.63%, 95% upper 2.5049%) target <= 5% PASS
early EOS ~/NewProjects/sbv-r4/runs/t4-statecal4-p5-cpu fitting excluded text IDs=32 pairs=48
early EOS ~/NewProjects/sbv-r4/runs/t4-statecal4-p5-cpu held-out excluded text IDs=30 pairs=46
run ~/NewProjects/sbv-r4/runs/t4-statecal4-p5-cpu 12/914 (1.31%, 95% upper 2.1185%) target <= 5% PASS
early EOS ~/NewProjects/sbv-r4/runs/t4-statecal4-p5-cuda fitting excluded text IDs=20 pairs=34
early EOS ~/NewProjects/sbv-r4/runs/t4-statecal4-p5-cuda held-out excluded text IDs=27 pairs=46
run ~/NewProjects/sbv-r4/runs/t4-statecal4-p5-cuda 6/914 (0.66%, 95% upper 1.2915%) target <= 5% PASS
early EOS ~/NewProjects/sbv-r4/runs/t4-statecal4-p4-cpu fitting excluded text IDs=23 pairs=60
early EOS ~/NewProjects/sbv-r4/runs/t4-statecal4-p4-cpu held-out excluded text IDs=24 pairs=73
run ~/NewProjects/sbv-r4/runs/t4-statecal4-p4-cpu 23/1367 (1.68%, 95% upper 2.3753%) target <= 5% PASS
early EOS ~/NewProjects/sbv-r4/runs/t4-statecal4-p4-cuda fitting excluded text IDs=19 pairs=53
early EOS ~/NewProjects/sbv-r4/runs/t4-statecal4-p4-cuda held-out excluded text IDs=17 pairs=53
run ~/NewProjects/sbv-r4/runs/t4-statecal4-p4-cuda 21/1387 (1.51%, 95% upper 2.1730%) target <= 5% PASS
early EOS ~/NewProjects/sbv-r4/runs/t4-statecal4-p2-cpu fitting excluded text IDs=34 pairs=42
early EOS ~/NewProjects/sbv-r4/runs/t4-statecal4-p2-cpu held-out excluded text IDs=34 pairs=51
run ~/NewProjects/sbv-r4/runs/t4-statecal4-p2-cpu 11/1029 (1.07%, 95% upper 1.7632%) target <= 5% PASS
early EOS ~/NewProjects/sbv-r4/runs/t4-statecal4-p2-cuda fitting excluded text IDs=20 pairs=28
early EOS ~/NewProjects/sbv-r4/runs/t4-statecal4-p2-cuda held-out excluded text IDs=23 pairs=33
run ~/NewProjects/sbv-r4/runs/t4-statecal4-p2-cuda 7/1047 (0.67%, 95% upper 1.2521%) target <= 5% PASS
pooled 97/8489 (1.14%, 95% upper 1.3513%) target <= 5% PASS
Round 4 PASS (every run and pooled upper bound <= 5%)
```
