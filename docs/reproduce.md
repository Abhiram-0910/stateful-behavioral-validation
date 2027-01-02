# Full Suite and Reproduction Guide

This guide lists the requirements, pinned commits, model hashes, commands, and result files
behind every number in [`results/`](results/) and
[`regression-verdicts.md`](regression-verdicts.md). It covers the full suite (D7 in
[`decisions.md`](decisions.md)). No experiment was run to write this file.

## 1. Requirements

- **OS and machine:** Linux or WSL Ubuntu ([`../README.md`](../README.md)). All paper numbers
  come from one laptop (D16 in [`decisions.md`](decisions.md)). See
  [Hardware and build environment](#hardware-and-build-environment) below for every recorded field.
- **Tools:** Python 3.11 managed by `uv`, Bash, and `shellcheck` ([`../AGENTS.md`](../AGENTS.md)).
  Vulkan is not used in WSL (D19 in [`decisions.md`](decisions.md)).
- **Setup commands** (copied from [`../AGENTS.md`](../AGENTS.md)):
  - `uv sync` — `not checked` (not re-run for this docs change)
  - `scripts/build_at_commit.sh v1.1.1 cpu` — `not checked` (builds CPU engine)
  - `scripts/build_at_commit.sh <commit|tag> <cpu|cuda|vulkan>` (usage header of
    [`../scripts/build_at_commit.sh`](../scripts/build_at_commit.sh)) — `not checked`
  - `scripts/download_models.sh <name> <quant>` (usage header of
    [`../scripts/download_models.sh`](../scripts/download_models.sh)) — `not checked`

### Hardware and build environment

Populated strictly from recorded repository files and artifacts. Fields not recorded in the repo
are marked `unverified`.

| Field | Value | Source |
|---|---|---|
| Machine scope | One laptop (CPU and CUDA runs; D16) | [`decisions.md`](decisions.md), [`results/round4.md`](results/round4.md) |
| OS / environment | Linux or WSL Ubuntu (Mesa package string records `ubuntu1~26.04.1`) | [`../README.md`](../README.md), [`../SESSION-LOG.md`](../SESSION-LOG.md) |
| GPU (CUDA device) | `CUDA0: NVIDIA GeForce RTX 4050 Laptop GPU (6140 MiB, 5072 MiB free)` (`6 GB` VRAM noted in `models.md`) | [`results/determinism-map/cells.csv`](results/determinism-map/cells.csv), [`models.md`](models.md) |
| CUDA toolkit / arch | Toolkit `13.3.73`, `-DCMAKE_CUDA_ARCHITECTURES=89` | [`../SESSION-LOG.md`](../SESSION-LOG.md), [`results/determinism-map/cells.csv`](results/determinism-map/cells.csv) |
| CUDA CMake flags | `-DGGML_CUDA=ON -DGGML_VULKAN=OFF -DCMAKE_CUDA_ARCHITECTURES=89` | [`results/determinism-map/cells.csv`](results/determinism-map/cells.csv) |
| CPU CMake flags / device | `-DGGML_CUDA=OFF -DGGML_VULKAN=OFF`, device `(none)` | [`results/determinism-map/cells.csv`](results/determinism-map/cells.csv) |
| Engine `--threads` | `8` (all cells in `cells.csv`) | [`results/determinism-map/cells.csv`](results/determinism-map/cells.csv) |
| Vulkan device (not used, D19) | `llvmpipe (LLVM 22.1.2, 256 bits)`, `PHYSICAL_DEVICE_TYPE_CPU`, API `1.4.354`, Mesa `26.2.4-1ubuntu1~26.04.1` | [`../SESSION-LOG.md`](../SESSION-LOG.md) |
| CPU model | `unverified` (not recorded in committed repo files) | — |
| System RAM | `unverified` (not recorded in committed repo files) | — |
| Disk size / free space | `unverified` (not recorded in committed repo files) | — |
| NVIDIA driver version | `unverified` (not recorded in committed repo files) | — |
| Host C++ compiler (`cxx_compiler`) | `unverified` (not recorded in committed repo files) | — |
| Kernel / exact OS release | `unverified` (not recorded in committed repo files) | — |

### Engine commits

Engine binaries are built to `engines/<first 12 chars of commit>/<backend>/bin/llama-server`
with `build-info.json` beside `bin/` ([`../AGENTS.md`](../AGENTS.md)).

| Role | Commit | Backends | Source |
|---|---|---|---|
| Pinned engine (`v1.1.1`) | `1579b02545274244eb159d204218d8dfab37baf0` | CPU, CUDA | [`../AGENTS.md`](../AGENTS.md) |
| T8 `#10` buggy / fixed | `69f201a2051ea9b9e9b50c3cc56afd9e2ae64414` / `23b0202a189c44a54625aadcb37a946dd1d6278d` | CPU | [`../scripts/run_regressions.sh`](../scripts/run_regressions.sh) |
| T8 `#5` buggy / fixed | `e5983d67043bf989e1d28e037951da559119f479` / `210791069bf5460bef3c09b982ee6f0aa9967404` | CPU | [`../scripts/run_regressions.sh`](../scripts/run_regressions.sh) |
| T8 `#3` buggy / fixed | `a1de614ba37d0ee4028c82d71cbcfb47bf1c6938` / `08618ff8e735141d8e4e5be28e6d6af170e4757b` | CPU | [`../scripts/run_regressions.sh`](../scripts/run_regressions.sh) |
| T8 `#6` buggy / fixed | `01612b74090df592663cfa01f661c9628f403b59` / `d6fb3f6b49b27ef1c0f4cf5128e041f7e7dc03af` | CPU | [`../scripts/run_regressions.sh`](../scripts/run_regressions.sh) |
| T8 `#1` buggy / fixed | `7951f601e89494f2ed12dbd4eb52e254b8401197` / `f174553e1621c6a22a64e7bfcbb58d3a5c49e6fb` | CPU | [`../scripts/run_regressions.sh`](../scripts/run_regressions.sh) |
| T8 `#9` buggy / fixed | `3574df84b776611928d9b227bf614be71fbb9849` / `52975342ff6b85127ff31930d39e36725fd08809` | CPU | [`../scripts/run_regressions.sh`](../scripts/run_regressions.sh) |
| T8 `#13` buggy / fixed | `5a4afd80779ba51166b59986e61a0bfbb9e1a4c6` / `58a4a6b49ccc5a8915da562e8f384760c817d8d9` | CPU | [`../scripts/run_regressions.sh`](../scripts/run_regressions.sh) |

### Models and hashes

All hashes are copied from [`../scripts/models.tsv`](../scripts/models.tsv). `download_models.sh`
verifies SHA-256 before moving files into `models/`.

| Model | Quant | SHA-256 | Obtaining |
|---|---|---|---|
| `tinyllama-1.1b-chat` | `Q4_K_M` | `9fecc3b3cd76bba89d504f29b616eedf7da85b96540e490ca5824d3f7d2776a0` | `scripts/download_models.sh tinyllama-1.1b-chat Q4_K_M` (`not checked`) |
| `gemma-3-1b-it` | `Q4_K_M` | `8ccc5cd1f1b3602548715ae25a66ed73fd5dc68a210412eea643eb20eb75a135` | `scripts/download_models.sh gemma-3-1b-it Q4_K_M` (`not checked`) |
| `stories15m-moe` | `F16` | `1240dfc1957df9f3550dd6c1d9e64b466fc2f452d8bc34bd4e45e1a1e2ca6055` | `scripts/download_models.sh stories15m-moe F16` (`not checked`) |
| `stories15m-moe-lora-shakespeare` | `F16` | `d1e0617d7e10de960639d18a4620ec8c6bb56343f45692830d3634a1a3e1fe1a` | `scripts/download_models.sh stories15m-moe-lora-shakespeare F16` (`not checked`) |
| `tinyllama-1.1b-chat` | `Q4_K_M-flip-blk11-attn_v-k1` | `77b59ae8e3b822fce80b9ddddecb0401784860256b483dcce86c70d3836e5293` | Derived via `scripts/flip_model_bits.py` (seed 0, `blk.11.attn_v.weight`; exact invocation `unverified`) |
| `tinyllama-1.1b-chat` | `Q4_K_M-flip-blk11-attn_v-k8` | `c760ad34bba8fbea04b46d5f1c88a382fa5d554b6d7cd8cd4c7b3e928afb0973` | Derived via `scripts/flip_model_bits.py` (seed 0, `blk.11.attn_v.weight`; exact invocation `unverified`) |
| `tinyllama-1.1b-chat` | `Q4_K_M-flip-blk11-attn_v-k64` | `0b392a8ec17169b2aeb63a315d3b9917e09e2c8c0a510b4aa2be9705318724f8` | Derived via `scripts/flip_model_bits.py` (seed 0, `blk.11.attn_v.weight`; exact invocation `unverified`) |

## 2. Full Suite

Every result file in [`results/`](results/) and [`regression-verdicts.md`](regression-verdicts.md)
has a row below. Commands name their source file and are marked `checked` or `not checked`.

> **Environment note for `scripts/run_regressions.sh`:** Always invoke it as
> `uv run bash scripts/run_regressions.sh ...`. Running it outside the `uv` project environment
> crashes because system Python has no `sbv` package ([`regression-verdicts.md`](regression-verdicts.md)),
> until Rohan's fix is merged.

| Experiment | Purpose | Rule | Configs | Exact run command (source, status) | Exact scoring command (source, status) | Result file(s) | Backend | Wall time |
|---|---|---|---|---|---|---|---|---|
| T1 identity | Repeatability check on stateless prompts | [`tasks/T1-core-harness.md`](tasks/T1-core-harness.md) | `configs/t1-{cpu,cuda}.toml` | `.venv/bin/sbv run configs/t1-cpu.toml --out runs/cpu-a` and `.venv/bin/sbv run configs/t1-cpu.toml --out runs/cpu-b` (`same for t1-cuda.toml → runs/cuda-a`, and repeat for CUDA; [`tasks/T1-plan.md`](tasks/T1-plan.md), `not checked`) | `.venv/bin/sbv report "$R/$r-a" --compare "$R/$r-b"` ([`results/controls/scripts/score.sh.txt`](results/controls/scripts/score.sh.txt), `not checked`) | [`results/controls.md`](results/controls.md), [`results/controls/identity/`](results/controls/identity/) | CPU, CUDA | `unverified` |
| T3 and T3r repeats | Negative control on stateful probes (identity & repeats) | [`tasks/T3-stateful-probes.md`](tasks/T3-stateful-probes.md) | `configs/t3-p{1,2,4}-{cpu,cuda}.toml` | `for p in p1 p2 p4; do for b in cpu cuda; do uv run sbv run configs/t3-$p-$b.toml --out runs/t3-$p-$b-a; done; done` (second run into `…-b`; [`tasks/T3-plan.md`](tasks/T3-plan.md), `not checked`; T3r run command `unverified`) | `.venv/bin/sbv verdict "$S/repeats/$r-$b-$x" "${c[@]}"` ([`results/controls/scripts/score.sh.txt`](results/controls/scripts/score.sh.txt), `not checked`) | [`results/controls.md`](results/controls.md), [`results/controls/repeats/`](results/controls/repeats/), [`results/controls/tally.txt`](results/controls/tally.txt) | CPU, CUDA | `unverified` |
| State-free calibrations | Noise bands for cross-config and model pairs | [`tasks/T4-verdicts.md`](tasks/T4-verdicts.md#calibration-claude-code) | `configs/t4-calib-{p1,p2,p4,short-p1,short-p4}-{cpu,cuda}.toml` | `unverified` (exact original run invocation not recorded in a result doc) | `sbv verdict --heldout <run>` repeated for all 10 `t4-calib-*` runs ([`results/controls.md`](results/controls.md), `not checked`) | [`results/controls.md`](results/controls.md), [`results/controls/calcheck.txt`](results/controls/calcheck.txt) | CPU, CUDA | `unverified` |
| Round 4 state calibration | Negative control (D24) on replay pairs | [`tasks/T4-verdicts.md`](tasks/T4-verdicts.md#round-4) | `configs/t4-statecal4-{p1,p2,p4,p5}-{cpu,cuda}.toml` | `unverified` (exact run invocation not recorded in `round4.md`) | `uv run sbv verdict --heldout <run>` repeated for 8 runs, order p1, p5, p4, p2, CPU before CUDA ([`results/round4.md`](results/round4.md), `not checked`) | [`results/round4.md`](results/round4.md), [`results/round4-verdict.txt`](results/round4-verdict.txt) | CPU, CUDA | CPU: p1 `2:19:01`, p5 `2:27:10`, p4 `3:36:21`, p2 `4:59:27`; CUDA: p1 `54:31`, p5 `1:20:12`, p4 `1:32:13`, p2 `1:32:26` |
| T8 round 2 (`#10`, `#5`, `#3`, `#6`, `#1` Gemma 3, `#9`) | Historical regressions under pre-registered Round 2 rule | [`tasks/T8-regression-evaluation.md`](tasks/T8-regression-evaluation.md#round-2) | `regressions/{1,3,5,6,9,10}/calib_prompts.jsonl` | `uv run bash scripts/run_regressions.sh --round2 runs/t8-round2` (adapted with `uv run` from [`regression-verdicts.md`](regression-verdicts.md), `not checked`; crashes without `uv run` until Rohan's fix merges) | Built into `--round2` (`to_pairs` + `sbv verdict` + `--heldout`); audit: `python3 scripts/audit_round2.py ~/NewProjects/sbv-main/runs/t8-round2` ([`results/t8-round2-audit.txt`](results/t8-round2-audit.txt), `not checked`) | [`results/t8-round2-summary.txt`](results/t8-round2-summary.txt), [`results/t8-round2-audit.txt`](results/t8-round2-audit.txt), [`regression-verdicts.md`](regression-verdicts.md) | CPU | `3:16:55` |
| T8 round 2, candidate `#13` | Prompt-cache regression across LoRA scale change | [`tasks/T8-regression-evaluation.md`](tasks/T8-regression-evaluation.md#round-2) | `regressions/13/calib_prompts.jsonl` | `uv run bash scripts/run_regressions.sh --round2 runs/t8-round2-c13 13` ([`regression-verdicts.md`](regression-verdicts.md), `not checked`; crashes without `uv run` until Rohan's fix merges) | Built into `--round2`; audit: `python3 scripts/audit_round2.py runs/t8-round2-c13` ([`results/t8-round2-c13-audit.txt`](results/t8-round2-c13-audit.txt), `not checked`) | [`results/t8-round2-c13-summary.txt`](results/t8-round2-c13-summary.txt), [`results/t8-round2-c13-audit.txt`](results/t8-round2-c13-audit.txt), [`regression-verdicts.md`](regression-verdicts.md) | CPU | `2:30` |
| T4 controls (fault sweep, fault baseline, bit flips) | Positive controls (slot-payload faults and model bit flips) on round-4 pipeline | [`tasks/T4-verdicts.md`](tasks/T4-verdicts.md#controls-claude-code) | `configs/t4-fault-{sweep,baseline}-{cpu,cuda}.toml`, `configs/t4-bitflip-{orig,k1,k8,k64}-{cpu,cuda}.toml` | `.venv/bin/sbv run "configs/$c.toml"` via [`results/controls/scripts/run_all.sh.txt`](results/controls/scripts/run_all.sh.txt) (`not checked`) | `.venv/bin/sbv verdict "$S/faults/t4-fault-sweep-$b" --calibration "$C4/t4-statecal4-p5-$b"` and `--compare "$N/t4-bitflip-$k-$b" --calibration "$R/t4-calib-p1-$b"` ([`results/controls/scripts/score.sh.txt`](results/controls/scripts/score.sh.txt), `not checked`) | [`results/controls.md`](results/controls.md), [`results/controls/runs-summary.txt`](results/controls/runs-summary.txt), [`results/controls/tally.txt`](results/controls/tally.txt) | CPU, CUDA | Sweep: CPU `1:29`, CUDA `0:49`; baseline: CPU `0:10`, CUDA `0:06`; bit flips: CPU `2:06`–`2:09` each, CUDA `0:55`–`0:57` each |
| T4 controls diagnosis | Descriptive analysis of control misses from stored records | [`tasks/T4-verdicts.md`](tasks/T4-verdicts.md#controls-claude-code) | Stored runs and verdict rows only | None (reads stored runs only) | None (descriptive analysis of stored verdict rows) | [`results/controls-diagnosis.md`](results/controls-diagnosis.md) | CPU, CUDA | `unverified` |
| T4 fault population | Rate-test detection across 48 fresh prompts per fault (20 faults/backend) | [`tasks/T4-verdicts.md`](tasks/T4-verdicts.md) | `configs/t4-fault-population-{cpu,cuda}.toml` | `.venv/bin/sbv run "configs/$c.toml"` via [`results/fault-population/run_all.sh.txt`](results/fault-population/run_all.sh.txt) (`not checked`) | `.venv/bin/sbv verdict "$S/t4-fault-population-$b" --calibration "$C4/t4-statecal4-p5-$b" --calibration "$R/t4-calib-p1-$b"` ([`results/fault-population/score.sh.txt`](results/fault-population/score.sh.txt), `not checked`) | [`results/fault-population.md`](results/fault-population.md), [`results/fault-population/runs-summary.txt`](results/fault-population/runs-summary.txt), [`results/fault-population/tally.txt`](results/fault-population/tally.txt) | CPU, CUDA | CPU `1:14:19`, CUDA `40:00` |
| Determinism map (D11) | Descriptive single-factor divergence rates and log-prob shifts across M1–M5 | [`tasks/T5-suites-and-paper.md`](tasks/T5-suites-and-paper.md#part-a-determinism-map-d11) | Stored runs listed in [`results/determinism-map/inputs.csv`](results/determinism-map/inputs.csv) | None (reads existing run directories read-only) | `UV_CACHE_DIR=/tmp/sbv-map-uv uv run --no-sync python scripts/determinism_map.py` ([`results/determinism-map.md`](results/determinism-map.md), `not checked`) | [`results/determinism-map.md`](results/determinism-map.md), [`results/determinism-map/cells.csv`](results/determinism-map/cells.csv), [`results/determinism-map/inputs.csv`](results/determinism-map/inputs.csv) | CPU, CUDA | `unverified` |

*(Historical pre-Round-2 artifacts: T6 reproduction table in [`regression-results.md`](regression-results.md) and T8 Round 1 verdicts in [`regression-verdicts.md`](regression-verdicts.md).)*

### Summary of T8 Round 2 outcome (including `#13`)

- **Final D8 regression count: 7** — `#10` (both variants), `#5`, `#3`, `#6` (both bug arms), `#1` (Gemma 3), `#9` (attempt 2 only), and `#13` (counted under prompt cache), over 5 kinds of state (parallel slots, slot save/restore, context shift, KV-cache reuse across turns, and prompt / prefix cache). Source: [`regression-verdicts.md`](regression-verdicts.md), [`results/t8-round2-summary.txt`](results/t8-round2-summary.txt), [`results/t8-round2-c13-summary.txt`](results/t8-round2-c13-summary.txt).
- **Pooled fixed held-out D24 across all 17 calibrations (15 from the main batch + 2 from `#13`):** `5/408` (`1.23%`, 95% upper `2.5593%`, `target <= 5% PASS`). Source: [`regression-verdicts.md`](regression-verdicts.md).
- **Evidence audits:** `CLEAN: 0 findings` for both batches ([`results/t8-round2-audit.txt`](results/t8-round2-audit.txt), [`results/t8-round2-c13-audit.txt`](results/t8-round2-c13-audit.txt)).
- **D8 in full is still not met**, because injected faults were missed ([`results/controls.md`](results/controls.md), [`results/fault-population.md`](results/fault-population.md)).

### Verification commands (from [`../AGENTS.md`](../AGENTS.md))

- `uv run ruff format --check .` — `checked` (run during PR verification; see PR description)
- `uv run ruff check .` — `checked`
- `uv run mypy` — `checked`
- `uv run pytest` — `checked`
- `shellcheck scripts/*.sh` — `checked`
- `bash -n scripts/run_regressions.sh` — `checked`

## 3. What Must Match on Another Machine (and What Need Not)

Runs compare only within the same machine and engine commit (D16 in [`decisions.md`](decisions.md)).
Floating-point reductions differ across CPUs, GPUs, and drivers, so **absolute divergence counts,
exact token positions, noise bands (`delta`, `delta_mu`), and wall times need not match**.

Outcomes that **would contradict** the paper results:
- M1 same-configuration repeats (`cpu-a` vs `cpu-b`, `cuda-a` vs `cuda-b`, T3/T3r repeats)
  diverging on eligible texts.
- Pooled Round 4 or T8 Round 2 fixed held-out 95% Clopper-Pearson upper bounds exceeding 5%.
- The counted historical regressions (`#10`, `#5`, `#3`, `#6`, `#1` Gemma 3, `#9` attempt 2, `#13`)
  failing to trigger `ANOMALOUS` on their buggy commits, or triggering significantly on their fixed
  commits under the Bonferroni threshold `0.01/k`.
- Healthy `t4-fault-sweep` / `t4-fault-population` twin or `#13` control arms systematically
  triggering significance under Bonferroni correction.

Outcomes that **need not match**:
- Exact `d`, `mu`, `delta`, or `delta_mu` values.
- Exact divergence rates in M2–M5 of [`results/determinism-map.md`](results/determinism-map.md).
- Exact wall-clock durations or the specific prompts that stop early on EOS.
- Borderline single-run results such as `t4-calib-p2-cpu` (`4.85%`, 95% upper `5.9592%`) or
  `V l11 (on)` on CUDA (`p = 0.0004479` vs `0.0004348`).

## 4. Known Limits

- **One machine:** All paper runs came from one laptop (D16 in [`decisions.md`](decisions.md)).
- **One main model:** TinyLlama 1.1B Chat `Q4_K_M` is used for Round 4, controls, fault
  population, determinism map, and most T8 runs (`gemma-3-1b-it` `Q4_K_M` is used for `#1`;
  `stories15m-moe` `F16` + LoRA for `#13`).
- **Backends:** CPU and CUDA only (no Vulkan in WSL, D19).
- **D8 is not met:** Although **7 regressions** meet the D8 regression rule and pooled negative
  controls pass (`97/8489` in Round 4; `5/408` in T8 Round 2), **D8 in full is not met because
  injected faults were missed**:
  - Fault sweep ([`results/controls.md`](results/controls.md)): 6/40 detected (CPU 2/20, CUDA 4/20).
  - T3 fault cases ([`results/controls.md`](results/controls.md)): 32/48 refused (HTTP 400), 0 detected, 8/8 effective payload faults missed.
  - Bit flips ([`results/controls.md`](results/controls.md)): 2/282 judged pairs detected (both `k = 64`, CUDA).
  - Fault population ([`results/fault-population.md`](results/fault-population.md)): rate test fired on 3/20 faults on CPU and 5/20 on CUDA; 0/10 K faults detected on either backend.
  - Repeats ([`results/controls.md`](results/controls.md)): 0/236 `ANOMALOUS` on replay pairs, 12/254 `ANOMALOUS` (3 distinct turn-0 pairs) on calibrated `cross_config` pairs.
- **Runner environment bug:** `scripts/run_regressions.sh` must be run with `uv run bash ...`;
  running it outside the `uv` environment crashes because system Python lacks `sbv`
  ([`regression-verdicts.md`](regression-verdicts.md)).
