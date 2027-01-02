# SESSION-LOG.md

Newest entry first. Add one entry per session and name the agent that did the work.

## 2027-01-02 — Paper review and a correction to the controls report — *Claude (lead), Codex, Claude Code*

**Done**
- Codex and Claude Code checked the paper draft against the repository, read-only.
- Corrected `docs/results/controls.md`: the T3 and T3r runs in it predate the control rule. Found by
  Claude Code. No number changes.
- Merged Rohan's runner fix (PR #43) and removed the notes about it from the guide. Added the CUDA
  toolkit version and build flag, found by Shiva (PR #42).

## 2027-01-02 — Runner: git check through uv, real exit codes — *Claude Code (Opus 5.5)*

**Done**
- `scripts/run_regressions.sh`, `git_dirty_json`: ran bare `python3` and imported `sbv`, so
  `--round2` crashed outside the venv ("No package metadata was found for sbv"). It now runs
  `uv run python` from `$ROOT`, as `run_round2_postprocess` does; stdout is still one JSON value.
- `run_row`: `$?` after `if ! cmd; then` is always 0, so a failed model download, build or repro
  was recorded with exit code 0. Each now uses `cmd || var=$?`, as the LoRA download already
  did, so `exit_code`, the error message and `download_exit_code` / `build_exit_code` carry the
  real code; the row is marked failed and the runner goes on to the next row.
- New `tests/unit/test_runner_python_and_exit_codes.py` (stubbed uv, build and download; no
  engine, no model): round 2 with a `python3` that cannot import `sbv` writes all three
  `sbv_git_dirty` fields; download (exit 7), build (exit 5) and repro (exit 9) failures are
  recorded and later rows still run. All four failed before their fix and pass after it.
- No command, flag, prompt or scoring changed.

## 2027-01-02 — T5 parts B and C merged — *Claude (lead), Claude Code, Shiva*

**Done**
- Quick suite (Claude Code, PR #37). The pinned commit against itself gives PASS in 679 s, with the
  same counts and records as the longer first version. Not tested: two different commits, or a
  real FAIL.
- Reproduction guide and README status (Shiva, PR #40). The lead checked every commit, hash, link and
  number, then added the hardware, the recorded T1 and T3 run commands and the quick suite.

**Next** — paper sections IV and V (part D), drafted outside the repository; then Codex checks their
numbers against the result files.

## 2027-01-02 — Regression #13 and the determinism map — *Claude (lead), Codex*

**Done**
- Abhiram ran #13 once under the T8 round-2 rule at `b20def6`. Its bug arm is ANOMALOUS on the buggy
  commit (24/24, p 3.1e-14) and not on the fixed one; the control and the audit are clean. The D8
  regression count is now 7 and pooled D24 is 5/408, upper bound 2.56%
  (`docs/regression-verdicts.md`). D8 in full is still not met, because of the missed faults.
- Codex built the determinism map (PR #38). It reproduces the known erase-pattern counts and bands
  and the 1776/1776 identity. The lead recomputed every rate and interval in `cells.csv` with SciPy:
  no mismatch. Added a note that P2 cells in M2 and M5 are a selected subset.
- Quick suite: the reference's 48 unused texts per pattern are dropped (T5 spec, part B).

**Known**
- Outside the project environment, `scripts/run_regressions.sh` must be started with `uv run bash`:
  its git check imports `sbv`. Rohan has the fix, together with the exit codes in `run_row`.

## 2027-01-02 — T5 spec and T8 round-2 evidence audit — *Claude (lead)*

**Done**
- Specified T5 in `docs/tasks/T5-suites-and-paper.md`: determinism map, quick suite, reproduction
  guide and paper sections. It adds no paper experiment and changes no rule.
- Added `scripts/audit_round2.py` after Codex's review of PR #15 found that the round-2 summary does
  not print fixed-side non-finite values and that model files already on disk are not hash-checked.
  The dated note is in `docs/tasks/T8-regression-evaluation.md`, before any #13 round-2 run.
- Abhiram ran the audit on the finished round-2 batch: CLEAN, 0 findings
  (`docs/results/t8-round2-audit.txt`). The six counted regressions stand.

**Known**
- `run_row` in `scripts/run_regressions.sh` records exit code 0 for a failed download, build or
  repro, because `$?` follows `if ! cmd` (found by Rohan). The status is still `failed`. To be fixed
  after the #13 run.

## 2027-01-02 — Merge `upstream/main` (`1f826d4`, PR #35); #13 index lists strict — *Claude Code (Opus 5.5)*

**Done**
- Merged `upstream/main` at `1f826d4` (PR #35). Only `SESSION-LOG.md` conflicted: every entry
  from both sides kept, newest first; 0 lines from either side missing. `run_regressions.sh`
  auto-merged: against the merge base, the merged file differs from ours by exactly PR #35's
  change and from upstream by exactly our #13 wiring.
- Lead's decision (Abhiram): k = 2 stays; missing index lists are strict for #13 only.
  `_extract_c13` now adds `null_indexes`, `ambiguous_indexes` or `non_finite_indexes` to an
  arm's `missing_evidence` when that list is absent or null on either side, read from the raw
  completions (`state_free.scale0`, `margin_sequence.2_scale0_cache`, `control_scale0`),
  because `SideData` turns an absent `non_finite_indexes` into `()`. An empty list is valid; a
  gap in `state_free.scale0` excludes both arms. Shared helpers and other extractors unchanged.
- `tests/unit/test_round2_c13.py`: 18 cases (3 fields x step 2 / control / state-free x
  absent / null) and an empty-list test. Before the extractor change the 18 failed and the
  empty-list test passed; after it all pass.
- `docs/regressions-new.md`: the "Evidence" bullet records the rule, decided on 2027-01-02,
  before any #13 round-2 run.
- Full check: 857 passed, 12 deselected; `mypy --strict` per `regressions/*.py` file: 0
  failures. No #13 round-2 run.

## 2027-01-02 — Merge `upstream/main` (`6a37ca0`, PRs #29 to #34) into PR #15 — *Claude Code (Opus 5.5)*

**Done**
- Merged `upstream/main` at `6a37ca0`. The only conflict was `SESSION-LOG.md`: every entry
  from both sides kept, upstream's newer entries first in their own order; 0 lines from
  either side missing from the merge. `TODO.md` merged without conflict.
- #13 round-2 wiring unchanged: `git diff 68f2eda HEAD -- regressions
  scripts/run_regressions.sh` is empty.
- No code changes and no runs. Full check: 834 passed, 12 deselected; `mypy --strict` on each
  `regressions/*.py` file: 0 failures; protected-files check passes.
- PR #15 had no reviews or comments when checked.

## 2027-01-01 — Record `sbv_git_dirty` start/end flags in round-2 manifest — *Antigravity*

**Done**
- Added `git_dirty_json` (reusing `sbv.provenance.git_state` verbatim: `False` when clean, `True` when tracked/untracked changes exist, `"unverified"` when git/checkout cannot be verified) and wired top-level `sbv_git_dirty_start`, `sbv_git_dirty_end`, and `sbv_git_dirty` into round-2 `manifest.json` in [`scripts/run_regressions.sh`](scripts/run_regressions.sh) (`sbv_git_dirty` is `False` iff both start and end are verified `False`). Default T6 manifests remain unchanged.
- Added 4 unit tests in [`tests/unit/test_round2_manifest_dirty.py`](tests/unit/test_round2_manifest_dirty.py) covering clean, dirty tracked/untracked, mid-run start/end transitions, non-repo `"unverified"`, and unchanged T6 mode.

## 2026-12-31 — T4 fault population experiment — *Claude Code (Opus 5.5)*

**Done**
- Wrote and pushed `configs/t4-fault-population-{cpu,cuda}.toml` at `913d677` before any run:
  - the sweep's 20 faults per backend on 48 fresh prompts, plus a no-fault twin per prompt;
  - a test for the offsets, twins and freshness.
- Ran CPU (1:14:19) and then CUDA (40:00) from the clean `../sbv-main`: 2112/2112 records each,
  0 errors.
- Scored both with the round-4 pipeline (`statecal4-p5`; `t4-calib-p1` for the FA cross pairs).
  Bonferroni threshold: 0.01/23.
- Rate test fires for CPU 3/20 faults and CUDA 5/20, all of them V faults at layers 0–11. No K
  fault is seen on either backend. See `docs/results/fault-population.md`.

**Open**
- The lead decides what these characterization results mean. Round 1 (faults caught NOT MET)
  stands.

## 2027-01-01 — T4 fault population experiment pre-registered — *Claude (lead, chat)*

- Round-1 controls stand (faults caught NOT MET). Pre-registered a 48-prompt fault
  characterization that reports detection rates and cannot change D8.

## 2026-12-31 — T4 controls diagnosis (descriptive) — *Claude Code (Opus 5.5)*

**Done**
- Wrote `docs/results/controls-diagnosis.md` from the stored control records and verdict rows.
  Nothing was run, and nothing in rules, bands, configs or code changed.
- Fault sweep: 25 misses are EXPECTED inside the maximum bands, and 9 are CONSISTENT (the
  faulted output matches the replay; the healthy twin is what diverges). Each fault is a
  one-prompt group, whose smallest p (≥ 0.0043) can never reach the 0.000476 threshold.
- Bit flips: the judged divergence rate (50–81%) is not above the calibration's r0 (79% CPU, 71%
  CUDA); d and mu stay inside the bands except 2 CUDA k = 64 prompts.
- Repeats: all 3 distinct cross pairs were already ANOMALOUS in the round-3 records; no round-2
  per-pair records exist.
- T3 payload: the fault hits cell 12, which T3 reuses (`cache_n` 13) and T3r does not
  (`cache_n` 6).

## 2026-12-31 — T4 controls run and scored — *Claude Code (Opus 5.5)*

**Done**
- Ran the state-free calibration check (`--heldout` on the 10 `t4-calib-*` runs): pooled
  569/25211 (upper 2.42%), but `t4-calib-p2-cpu` misses (upper 5.96%), so the P2 CPU cross
  pairs are descriptive only.
- Committed the bit-flip configs and a no-fault twin of the fault case at `7c9804c` before any
  control ran. Then ran the fault sweep, the twin and the bit flips from the clean `../sbv-main`:
  12 runs, exit 0, 0 error records.
- Scored the controls on copies. Repeats: 0/236 replay and 12/254 calibrated cross pairs
  ANOMALOUS (3 distinct first-turn pairs); every `-a`/`-b` pair and both T1 pairs are identical.
  Fault sweep: 6/40 detected, faults caught not met. T3 header and partial faults: refused (HTTP
  400). Bit flips: 2/282 detected (k = 64, CUDA). See `docs/results/controls.md`.

**Open**
- My first sweep scoring command lacked the state-free calibration and stopped with exit 2. It
  was re-scored with the repeats' calibration set; both outputs are kept.
- A restore refused by HTTP 400 is counted as refused, although the verdict row is CONSISTENT,
  not ERROR. The lead should confirm that reading.

## 2026-12-31 — T4 controls on the round-4 pipeline pre-registered — *Claude (lead, chat)*

- Settled Claude Code's eight flags before any control ran: separate repeat verdicts, fault
  cases moved to positives, T1 runs by compare only, a state-free calibration check first, and
  "faults caught" defined for D8.

## 2026-12-31 — T4 round 4 and T8 round 2 results — *Claude Code (Opus 5.5)*

**Done**
- Ran the 8 round-4 configs on Abhiram's laptop, CPU then CUDA, from a clean worktree at
  `0ada72a`. All 8 exited 0 with 0 error records; CPU took 13:22 and CUDA 5:19. An earlier
  start was stopped at 524 records when the laptop closed. It is archived and not used.
- Scored round 4 with one `sbv verdict` and 8 `--heldout` runs at `6a1bdd8`: every run passes
  D24, pooled 97/8489 (upper 1.35%), `Round 4 PASS`. See `docs/results/round4.md`.
- Ran T8 round 2 (`scripts/run_regressions.sh --round2`) at `6a1bdd8`: exit 0 in 3:16:55,
  pooled fixed held-out 5/360 (upper 2.90%). Added the summary and the lead's D8 line to
  `docs/regression-verdicts.md`.
- Wrote the outputs as printed, except that `/home/<user>/` is written as `~/`, because
  AGENTS.md forbids paths with a personal username.

**Open**
- Controls (fault sweep, bit flips, T3 repeats) are planned, not run.

## 2026-12-30 — Merge `upstream/main` (`6a1bdd8`, #14 withdrawn) and record the withdrawal — *Claude Code (Opus 5.5)*

**Done**
- Merged `upstream/main` at `6a1bdd8` (PR #28). The only conflict was `SESSION-LOG.md`: every
  entry from both sides kept, newest first; 0 lines from either side missing from the merge.
- `docs/regressions-new.md`: dated note under the #14 round-2 token-id decision. #14 was
  withdrawn from round 2 on 2026-12-30, before any round-2 run, so the token-id decision and
  the 48 #14 prompts are unused; earlier text, prompts and #14 code kept. The #13 planned-arms
  section's "on hold" line now points to that note. `TODO.md` #14 line updated.
- No code changes. #13 stays as wired. Full check: 819 passed, 12 deselected.

**Next**
- Maintainer approval of the fork CI run; then the #13 round-2 runs (not run here).

## 2026-12-30 — T8 round 2: #14 withdrawn — *Claude (lead, chat)*

- #14 leaves round 2 before any run: its 2024 replies can't be parsed by sbv's client. It's
  reported as reproduced under the T6 rule only, not counted for D8.

## 2026-12-30 — T8 round 2 wiring for #13 (`to_pairs`, runner, k = 2) — *Claude Code (Opus 5.5)*

**Done**
- `upstream/main` had not moved past `0344430`; no merge.
- `docs/regressions-new.md` (own commit, before any #13 round-2 run): the two planned arms of
  #13 `attempt2`, bug arm `step2_vs_state_free_scale0` and healthy control
  `control_scale0_vs_state_free_scale0`, so k = 2; the other comparisons are skipped.
- `regressions/to_pairs.py`: `_extract_c13`. Requests come from the record's request traces
  (each checked against the declared cache/LoRA-scale pattern and `prompt_token_ids`; a
  mismatch raises), sides keep the `ineligible_sides` labels, evidence goes through
  `_arm_evidence`, server is the attempt-2 settings, and the step-list limits (LoRA scale
  changes, per-request `cache_prompt`, re-sent prompt, extra flags) are normalizations. Other
  comparisons are listed in `skipped_non_replay_comparisons` / `skipped_unplanned_comparisons`
  (the latter key only for #13).
- `scripts/run_regressions.sh`: #13 in `--round2` only (and in its default list), variant
  `attempt2`, fixed all 48 / buggy `held_out`, `--attempt 2 --lora`; LoRA fetched with
  `download_models.sh` when missing, a failure recorded like the model's but with the real exit
  code. T6 mode rejects 13 with a message. `BUG_ARMS` / `EXPECTED_VARIANT_ARMS` have #13.
- `tests/unit/test_round2_c13.py`: 15 tests, synthetic only (the real #13 repro on a fake
  server, then `to_pairs`, `sbv verdict` and `--heldout`; the runner with stubbed uv, build and
  download).

**Found**
- With stubs, the runner's commands, normalized manifest and round-2 summary for 10, 5, 3, 6,
  1 and 9 are identical before and after, in both modes.
- Synthetic full path: buggy bug arm ANOMALOUS 24/24, control CONSISTENT 24/24; fixed held-out
  0/24 on each arm, pooled 0/48.
- Pre-existing, not changed: in `run_row`, `exit=$?` inside `if ! cmd; then` is always 0, so a
  failed model download, build or repro is recorded with exit code 0.

**Next** — the #13 round-2 runs (`scripts/run_regressions.sh --round2 <out> 13`) on Abhiram's
laptop; #14 waits for his decision on the 2024 replies.

## 2026-12-30 — T8 round 2 for #13 and #14: #14 token-id decision, helpers from `common.py` — *Claude Code (Opus 5.5)*

**Done**
- Merged `upstream/main` (`9ef0d50`, PR #27, including PR #17) into `feat/new-regressions`
  (`8c9fa2d`). `SESSION-LOG.md` keeps every line of both parents. The new entries of both
  sides are interleaved newest first, by the commit that added each; the older history keeps
  its order. A line-multiset check found 0 lines of either parent missing, and the merge only
  adds lines to each (62 / 129).
- Then merged `upstream/main` again (`0344430`, PR #26, which landed during this session) in
  `5d695f2`: our entry on top, then PR #26's three entries, the rest unchanged. 0 lines of
  either parent missing; the merge only adds lines to each (28 / 156).
- `docs/regressions-new.md`: the lead's #14 token-id decision (one interning table for both
  builds; prompt identity is the 2024 server's `/tokenize` ids, `add_bos=false`, recorded as
  returned; limitation; no #14 round-2 run yet), in its own commit. Line 2896 and the
  `add_bos=false` call were checked in the local sources of `e5ca3937c685` and `7c777fcd5dd4`.
- `regressions/prompt_runs.py`, `regressions/13/repro.py`, `regressions/14/repro.py` and
  `tests/unit/test_prompt_runs.py` now import the prompt helpers from `regressions/common.py`
  (identical to the deleted copies, checked by AST). `regressions/prompts.py` deleted; its
  mention in the entry below is history.

**Found**
- Output unchanged: a fake-backed run of #13 and #14 (attempts 1 and 2, and `--prompts` with
  all, `fitting`, `held_out`, `--limit` and `--runs 2`) gave a byte-identical output tree
  before and after the switch. After the `0344430` merge, the only differences are the three
  keys PR #26 adds to `completion_to_dict` (`null_indexes`, `ambiguous_indexes`,
  `non_finite_indexes`) in the #13 records; every #14 file is byte-identical.
- All 96 ids in the two `calib_prompts.jsonl` files pass `_sanitize_case_id` in
  `regressions/to_pairs.py` unchanged, before and after PR #26 made it reject instead of
  rewrite (with the `p13-` / `p14-` probe-group prefix too); none renamed.

**Next** — the #14 round-2 interning and `/tokenize` wiring, then the T8 round 2 runs of #13
and #14 on Abhiram's laptop.

## 2026-12-30 — Merge `upstream/main` (`9ef0d50`) and PR #26 fixes: ambiguous `null_indexes`, `#10` stream alignment, independent fixed `p` — *Antigravity*

**Done**
- Merged `upstream/main` (`9ef0d50`, PR #27: `k` counts planned arms) into `fix/round2-evidence` (`e10c974`), resolving `SESSION-LOG.md` strictly append-only with zero deleted lines.
- Fix 1 (ambiguous owners stay in `null_indexes`): Carried `null_indexes` and `ambiguous_indexes` alongside `non_finite_indexes` in `completion_to_dict` ([`regressions/common.py`](regressions/common.py)) and through `SideData`/`_turn_dict` ([`regressions/to_pairs.py`](regressions/to_pairs.py)). Removed `and i not in non_finite_set` from `null_indexes` so `sbv.cli` (`difference(null_indexes)`) masks multi-owner ambiguous entries identically to `sbv run`.
- Fix 2 (`#10` stream parsing via `sbv.client.parse_completion`): Verified `parse_completion` succeeds on all 144 real `#10` dry-run SSE streams (`0` errors, `0` token mismatches, `0` logprob mismatches; `chunks[-1]` contains `stop_type`, `truncated`, `tokens_evaluated`, `tokens_cached`, and `timings`). Updated [`regressions/10/repro.py`](regressions/10/repro.py) (recording only; no prompt/flag/arm changes) to emit `stream_alignment`, `stream_null_indexes`, `stream_ambiguous_indexes`, and `stream_non_finite_indexes`, and wired [`regressions/to_pairs.py`](regressions/to_pairs.py) (`_side_from_c10_stream`) to read them verbatim (no default for `stream_alignment`).
- Fix 3 (independent per-arm fixed-side `p`): Extracted `collect_heldout_rate_ps` and `run_heldout_stage` in [`scripts/run_regressions.sh`](scripts/run_regressions.sh) so each calibration RunStore's fixed-side rate-test `p` is evaluated via `sbv.heldout.evaluate_heldout` regardless of pooled `--heldout` exit code, with per-store `try/except` error isolation keeping planned `k` intact.
- Added 3 tests to [`tests/unit/test_round2_evidence.py`](tests/unit/test_round2_evidence.py) (14 total) and confirmed all 3 fail on `7fb67e2` via a temporary detached worktree.

## 2026-12-30 — PR #26 re-review fixes: client `non_finite_indexes`, `missing_evidence` exclusions, and variant `k` on both sides — *Antigravity*

**Done**
- Fix 1 (client `non_finite_indexes` only, chosen token only): Serialized `"non_finite_indexes": sorted(reply.non_finite_indexes)` in `completion_to_dict` ([`regressions/common.py`](regressions/common.py)) and updated [`regressions/to_pairs.py`](regressions/to_pairs.py) (`_parse_client_non_finite_indexes`, `_json_safe_logprob`, `_validate_top_entry`, `_turn_dict`) so the client's recorded `non_finite_indexes` is the sole source of `non_finite_indexes` (never inferred from `null` or floats/unused top candidates, and never masked by `null_indexes`). Pre-fix `runs/t8-round2-dryrun/repro-*/` JSONs lack `non_finite_indexes` (all 576 records also have 0 `null` logprobs).
- Fix 2 (no unconditional `alignment="exact"`; exclude missing `alignment`/`seed`/`n_probs` as `missing_evidence`): Removed unconditional `alignment="exact"` in `#10`'s streaming adapter and removed raising on missing `alignment`/`seed`/`n_probs` in [`regressions/to_pairs.py`](regressions/to_pairs.py) (`_arm_evidence`, `_write_arm_runstore`). Affected pairs are excluded as `missing_evidence` with counts recorded in `index.json` without aborting valid siblings; `RunSettings` reads `seed`/`n_probs` from the first valid pair; all-missing arms return `dir=None` without inventing defaults.
- Fix 3 (variant `k` on both buggy and fixed sides, never lowered on failure): Added `EXPECTED_VARIANT_ARMS`, `read_heldout_rate_p` (calling `sbv.heldout.evaluate_heldout`), `format_bonf_fields`, and `format_round2_summary` to [`scripts/run_regressions.sh`](scripts/run_regressions.sh). Failed verdict arms report `ERROR` without lowering `k`, and both buggy and fixed held-out sides print `missing_evidence=<n>`, `p`, full variant `k`, `thresh=0.01/k`, and `SIGNIFICANT=<yes|no|N/A>`.
- Updated [`tests/unit/test_round2_evidence.py`](tests/unit/test_round2_evidence.py) (11 tests) and confirmed all 4 new required tests fail on `ba3de8b` via a temporary detached worktree.
- Re-ran ONLY conversion, verdicts, and summary on `runs/t8-round2-dryrun` (zero `llama-server` calls, `repro-*/` and `manifest.json` untouched): `#10 [default]` and `#10 [bos-prompts]` honestly exclude all pairs (`missing_evidence=24` buggy / `48` fixed) because pre-fix `#10` stream JSONs omit `stateful.alignment`; the other 13 arms match with full variant `k` and exact fixed held-out `p`/`thresh`/`SIGNIFICANT=no`; pooled D24 across those 13 RunStores is `4/312 (1.28%, 95% upper 2.9097%) target <= 5% PASS`.

## 2026-12-30 — Fix T8 Round 2 evidence, strict defaults, early-EOS preservation, prompt-ID validation, and Bonferroni k summary — *Antigravity*

**Done**
- Fix 1 (missing evidence vs non-finite): Updated `_parse_top_list` in [`regressions/common.py`](regressions/common.py) to return `None` for missing/non-list `top_logprobs` and keep absent/`None` `logprob` as `None`. Updated [`regressions/to_pairs.py`](regressions/to_pairs.py) (`_parse_logprob`, `_validate_top_entry`, `_validate_completion_arrays`, `_turn_dict`) so `non_finite_indexes` is populated strictly for engine-returned non-finite floats (`NaN`, `+Inf`, `-Inf`, encoded as JSON `null` + index mark for `RunStore`'s `allow_nan=False` writer and excluded from `null_indexes` so `sbv` never masks them), while absent/`None` values stay missing (`missing_evidence`).
- Fix 2 (no defaults): Removed `"exact"`, `0`, and `5` defaults in [`regressions/to_pairs.py`](regressions/to_pairs.py) (`_require_str` for `alignment`, `_require_int` for `seed` and `n_probs` in `_clean_request`, extractors, and `RunSettings`). Confirmed all 576 records in `runs/t8-round2-dryrun` carry explicit `alignment`, `seed`, and `n_probs`.
- Fix 3 (early-EOS preservation): Updated `_write_arm_runstore` in [`regressions/to_pairs.py`](regressions/to_pairs.py) so `early_eos` sides emit `status="ok"`, `error=None`, and full `turns` (allowing `sbv` to exclude clean early-EOS pairs as `reason="early_eos"` while still seeing any non-finite value inside them).
- Fix 4 (strict prompt IDs): Updated `_sanitize_case_id` in [`regressions/to_pairs.py`](regressions/to_pairs.py) to reject any ID not matching `^[A-Za-z0-9_-]+$` via `ValueError` instead of rewriting.
- Fix 5 (Bonferroni summary): Updated `run_round2_postprocess` in [`scripts/run_regressions.sh`](scripts/run_regressions.sh) to compute `k` (arms judged per variant, controls included), exact `thresh=0.01/k`, and exact float comparison `SIGNIFICANT=<yes|no>` next to every arm line in `round2-summary.txt`.
- Added 15 synthetic unit tests in [`tests/unit/test_round2_evidence.py`](tests/unit/test_round2_evidence.py) covering missing evidence, `NaN`/`+Inf`/`-Inf` (including masked-top and divergence-top cases), missing/bool defaults, clean and `NaN` early-EOS, and rejected prompt IDs.
- Re-ran ONLY conversion and verdicts on `runs/t8-round2-dryrun` (zero `llama-server` calls, `repro-*/` and `manifest.json` untouched): `#5` buggy `a_vs_c` `ERROR=4` rows (`c5-08b`, `c5-26b`, `c5-32b`, `c5-48d`) are now `reason="early_eos"`; `#5` fixed `b_vs_c` `c5-19k` keeps `status="ok"`, `stop_type="eos"`, 86 tokens and is excluded by `sbv` as early EOS; `#1` `gemma3` `a_vs_c` remains `div=23/24 ANOMALOUS=24` (`c1-22r2e` `logprob_only=true`); pooled D24 remains `5/360 (1.39%, 95% upper 2.8980%) target <= 5% PASS`.
## 2026-12-30 — T8 round 2: k counts planned arms — *Claude (lead, chat)*

- Before any paper run: Bonferroni k is the number of planned arms, so a failed arm never
  lowers it (stricter than "arms judged").

## 2026-12-30 — T8 round 2: Bonferroni scope and missing evidence — *Claude (lead, chat)*

- After Codex's read-only review of PR #17, clarified before any paper run: Bonferroni over
  the arms of a variant, and missing evidence is never non-finite or defaulted.

## 2026-12-30 — T8 round 2 prep for #13 and #14: prompts and `--prompts` — *Claude Code (Opus 5.5)*

**Done**
- Merged `upstream/main` (`cc36273`, PR #24) into `feat/new-regressions` (`1b24b81`).
  `SESSION-LOG.md` keeps every line of both parents, ours on top: a line-multiset check found
  0 lines of either parent missing, and the merge only adds lines to each (71 / 105). PR #15
  marked ready for review.
- `regressions/13/calib_prompts.jsonl` and `regressions/14/calib_prompts.jsonl`: 48 new
  prompts each (#14 with a `suffix`), 24 `fitting` / 24 `held_out` by the T4 SHA-256 rule,
  declared in `docs/regressions-new.md` and pushed on their own (`0f7678b`) before any code
  that reads them. No server, tokenizer or run was started.
- `--prompts`, `--prompt-group` and `--limit` in `regressions/13/repro.py` and
  `regressions/14/repro.py`, shaped like `regressions/10/repro.py` on PR #17;
  `regressions/prompt_runs.py` (shared driver); `regressions/prompts.py` (exact copies of
  PR #17's helpers, to be replaced by `common.py` once PR #17 merges);
  `tests/unit/test_prompt_runs.py` (27 tests, fakes only). `common.py` unchanged.

**Found**
- Without `--prompts` the output is unchanged: a fake-backed run of #13 and #14, attempts 1
  and 2, gave a byte-identical output tree before and after the change.

**Next** — T8 round 2 runs of #13 and #14 on Abhiram's laptop, with `--attempt 2 --runs 1`
and the committed prompt files (fixed: all 48; buggy: `--prompt-group held_out`).

## 2026-12-19 — T8 Round 2 runner mode, `--prompt-group`, and `--probe-group` — *Antigravity*

**Done**
- Added `PROMPT_GROUP_CHOICES`, `filter_prompt_dataset`, and `group="all"` to `load_prompt_dataset` in [`regressions/common.py`](regressions/common.py) (validating the full JSONL before filtering) and wired `--prompt-group {all,fitting,held_out}` across all 6 `regressions/{1,3,5,6,9,10}/repro.py` scripts.
- Added `--probe-group` (and `ConvertOptions` dataclass) to [`regressions/to_pairs.py`](regressions/to_pairs.py): auto-enabled for `side == "buggy"` prompt-index inputs (refused for `side == "fixed"`), prefixing `case_id` as `p<cand>-<sanitized>` so all 24 held-out buggy prompts collapse to one probe group `P<cand>` in `sbv verdict` while fixed calibration runs keep raw IDs for `is_fitting_prompt`.
- Added `--round2` mode to [`scripts/run_regressions.sh`](scripts/run_regressions.sh) (default T6 mode unchanged) covering the 8 calibrated variants (recording `#1 tinyllama` as `skipped_unreproduced_in_t6`), running fixed (`all`, 48) and buggy (`held_out`, 24) with `--runs 1`, converting via `to_pairs`, running per-arm `sbv verdict --reference-engine` and one pooled `--heldout` command, and saving factual `round2-summary.txt` (no D8 total count).
- Verified offline (`bash -n`, 6-dataset `--prompt-group` + full-file SHA-256 rejection, 24-prompt `P10` grouping with `p=3.10101e-14` / `ANOMALOUS=24` on synthetic divergent data, `ruff`, `ruff format`, `mypy`, `mypy --strict` across all 9 `regressions/*.py`, `pytest` 731 passed, `check_protected_files.sh`) with zero live `llama-server` calls and no edits to protected files or `calib_prompts.jsonl`.

## 2026-12-19 — Replace `#1` Gemma calibration prompts for T8 Round 2 — *Antigravity*

**Done**
- Replaced `regressions/1/calib_prompts.jsonl` (`sha256=e1b1e41d21664c23c41fae7a65f70a255a70d5ad696d146b9c5edb6414f09003`) with 48 brand-new `(prompt_p, prompt_u)` pairs (`c1-01r2a`..`c1-48r2...`, no overlap with T6 `#1` defaults) balanced exactly `24` `fitting` / `24` `held_out` under `sbv.verdict.is_fitting_prompt` and `regressions.common.prompt_half_for_id`.
- Verified solely via `/tokenize` on `engines/f174553e1621/cpu/bin/llama-server` with `models/gemma-3-1b-it-Q4_K_M.gguf` (no generation/completion run, server stopped cleanly): `48/48` distinct `p_tokens[:2]` (`24/24` fitting, `24/24` held_out) under `add_special=True` (`p[:1] == u[:1] == (2,)` on `48/48`, `len(p)` 19–25, `len(u)` 18–26) and also `48/48` distinct `p_tokens[:2]` (`24/24` fitting, `24/24` held_out) under `add_special=False` (the actual CLI default of `regressions/1/repro.py`, `len(p)` 18–24, `len(u)` 17–25).
- Pre-registered before any T8 Round 2 run; left all other `calib_prompts.jsonl` files, `src/`, `tests/`, `configs/`, `docs/tasks/`, and `.github/` untouched.

## 2026-12-19 — T7 follow-up: #13 attempt 2, #16 redesign, #17 parked, #18, #14 — *Claude Code (Opus 5.5)*

**Done**
- Finished the pending merge of `upstream/main` (`492913f`, PR #12): `SESSION-LOG.md` kept both
  sides verbatim, ours on top; no lines removed from either side.
- `scripts/models.tsv`: `stories15m-moe` and `stories15m-moe-lora-shakespeare`, revision
  `b6dd737…` (from the HF API), SHA-256 written from `sha256sum` output.
- Every verdict side, prompt and rule was committed and pushed before its run: #13 `f1a45ca`,
  #16 `9b90e13`/`5045133`, #18 `7c407c8`, #14 `b3fb879` and `5815643`.
- New: `regressions/16/noshift.py`, `regressions/18/repro.py`, `regressions/legacy.py` (2024
  API, with `tests/unit/test_legacy.py`), `regressions/14/repro.py`, `--attempt 2` in
  `regressions/13/repro.py`, `docs/regressions-new/help/18-*.txt`. `common.py` unchanged.

**Found** (numbers in `docs/regressions-new.md`)
- #13 attempt 2 (verdict side = step 2, 3 new prompts): **reproduced**. Each prompt is bad 3/3
  and fix 0/3; the scale-0 control is 0/3. Upstream's own test is **blocked**: `load_all()`
  downloads over HTTPS and our builds have no TLS. 6/6 setup errors; no workaround tried.
- #16 attempt 2 (no-shift reference): **not reproduced**. Bad departs 3/3 at idx 457 (margin
  4.61) and degenerates; fix also departs 3/3, at idx 468 (0.83 / 0.12).
- #17 **parked**: not reproduced on 1B; reported on 12B/26B.
- #18: **not reproduced**. Bad and fix both diverge 3/3 at idx 0 (state-free margin 0.163), with
  different texts. One-chunk control 0/3, but logprobs differ by up to 0.329.
- #14 attempt 1 was invalid: the 2024 repetition penalty sees the prompt only with
  `cache_prompt: true`. Attempt 2, with penalties off: **reproduced**. Bad 3/3 (idx 10), fix 0/3,
  control and first-request check exact.

**Next** — Abhiram decides on the blocked upstream #13 test (TLS build or harness change). #15,
#19, #20 are not started.

## 2026-12-19 — T8 verdicts & held-out calibration report (`docs/regression-verdicts.md`) — *Antigravity*

**Done**
- Documented local `sbv verdict` and `--heldout` evaluation on `feat/regression-eval` (merged with PR #19 at `1726c3f`) from `runs/t8-rerun-v2` (`18/18 ok`, `0` early-EOS stops) and `runs/t8-pairs/{t6,calib}` (`34` T6 + `15` calibration RunStores).
- Added [`docs/regression-verdicts.md`](docs/regression-verdicts.md): `ANOMALOUS=0` across all 13 runnable buggy arms (`EXPECTED=3` on every divergent buggy arm because `delta_mu` is uncalibrated, `t_star=0` has `d=None` / `t_star>0` has `d <= delta`, and 3-repeat single-prompt Fisher `p >= 0.04 > 0.01`); `#1` `gemma3` exited `2` on `6 < 20` distinct fitting 2-token `p2` prefixes; pooled 13-run held-out scored `5/312 (1.60%)`, 95% upper bound `3.3399%` (`PASS`); D8 candidate count explicitly deferred to project lead.

## 2026-12-19 — Always save T6 `prompts`/`requests` + implement `regressions/to_pairs.py` (T8 Step 3) — *Antigravity*

**Done**
- Recorded `#5-v2` calibration (`runs/calib-d25/5-v2/fixed.json`): `eligible=47, ineligible=1 [c5-19k]` (`b_control` stopped naturally on `stop_type="eos"` at `86/128`, `a_mismatch` and `c_state_free` reached `128/128`).
- Part A: Moved `record["prompts"]` and `record["requests"]` outside `if spec.prompt_meta is not None:` in `regressions/{1,3,5,6,9}/repro.py` so default `--runs` T6 records always save full prompt token IDs and request dicts without altering any prompts, flags, scales, or generation behavior.
- Part B: Implemented [`regressions/to_pairs.py`](regressions/to_pairs.py) converting both `scripts/run_regressions.sh` `manifest.json` outputs and `--prompts` calibration index JSONs into `sbv` schema-2 `RunStore` directories (`manifest.json` + `records.jsonl`) plus `<out_dir>/index.json`, matching PR #13 and PR #19 (`feat/state-calibration` `step_pattern`, `turn_index`, `ServerSettings`), refusing missing fields without fabrication, stripping `"prompt"` (plus `#10` `"stream"` and `#6` `"id_slot"` on `a_vs_c` / `control_no_shift_2stream_vs_1stream`), skipping `#9`'s non-replay `lora_effect_scale0_vs_active`, and flagging per-arm `early_eos` sides cleanly as `"error"`.
- Verified offline across all 8 calibration runs (`runs/calib-d25/{10-default,10-bos,5-v2,3,6,1-gemma3,9-scale1,9-scale64}/fixed.json`, 15 RunStores × 48 pairs = 720 pairs, `0` `INPUT_MISMATCH`, `5-v2 a_vs_c` 24/24 + `b_vs_c` 23/24 with `c5-19k` excluded), rejection of legacy T6 JSON lacking `prompts`/`requests`, `#10` real 3-repeat T6 RunStore, and synthetic 3-repeat T6 RunStores for `#1/#3/#5/#6/#9`.

## 2026-12-19 — `#1` T8 rerun + early-EOS ineligible-prompt handling across `regressions/` — *Antigravity*

**Done**
- Candidate `#1` T8 rerun (`scripts/run_regressions.sh runs/t8-rerun-c1 1` after merging `upstream/main` PR #12/`gemma-3-1b-it` manifest): `4/4 ok` (Gemma 3 1B matching `docs/regression-results.md` verbatim; TinyLlama `0/3` token divergences with split `a_vs_c` max `0.0` / `b_vs_c` max `0.2020`).
- Added shared early-EOS eligibility helpers (`check_short_generation`, `check_early_eos`, `log_early_eos`, `summarize_eligibility`, `summarize_index_eligibility`) to [`regressions/common.py`](regressions/common.py): natural `stop_type == "eos"` below `expected_n_predict` returns a structured `"early_eos"` dict instead of raising `RuntimeError`, while non-EOS short outputs still raise.
- Updated `write_prompts_index` and `run_fresh_trials` in `regressions/common.py` and wired all 6 scripts (`regressions/{1,3,5,6,9,10}/repro.py`) across both `--runs` and `--prompts` modes to finish all remaining arms/prompts cleanly, save all sides' `completion_to_dict(...)` outputs, record `"eligible"`, `"ineligible_reason"`, `"ineligible_sides"` (plus `"comparison_eligibility"` on multi-arm scripts) on every JSON record and stdout summary line, emit stderr diagnostics, and record `eligible_count` / `ineligible_count` / `ineligible_by_group` / `ineligible_prompt_ids` in the `--prompts` index JSON.
- Verified offline (`stop_type="eos"` at `86 < 128`, `stop_type="limit"`/`"none"` raising `RuntimeError`, `len >= expected` returning `None`, `compare_runs` on `86 vs 128` and `86 vs 86`, index counts, `ruff`, `mypy --strict`, `pytest`, `check_protected_files.sh`) without modifying `calib_prompts.jsonl` or `runs/`.

## 2026-12-18 — T8 Step 4 (D25): `--prompts` calibration support + 6x48 `calib_prompts.jsonl` — *Antigravity*

**Done**
- Added shared T4 JSONL prompt loader/validator (`load_prompt_dataset`, `prompt_half_for_id`, `resolve_prompt_out_paths`, `write_prompts_index`) to [`regressions/common.py`](regressions/common.py) enforcing unique IDs, T4 SHA-256 first-hex-digit halves (`fitting` / `held_out`), non-empty fields, repo-relative `prompts_file`, and `prompts_sha256`.
- Added optional `--prompts FILE` and `--limit N` flags to all 6 regression scripts (`regressions/{10,5,3,6,1,9}/repro.py`), saving non-colliding `<stem>-<prompt_id>.json` + `.log` artifacts and an index manifest at `--out` with full prompt tokens, requests, provenance, and 128-token sides while keeping default (no `--prompts`) behavior unchanged.
- Created 6 fresh 48-prompt datasets (`regressions/{10,5,3,6,1,9}/calib_prompts.jsonl`), each balanced 24 `fitting` / 24 `held_out` by the T4 SHA-256 rule with zero overlap against T6 prompt constants; verified offline (`--help`, valid load, malformed JSONL rejection, T6 non-overlap) and stopped before committing or running fixed-commit calibration.

## 2026-12-18 — T7 step 5, repro #13, #16 and #17 — *Claude Code (Opus 5.5)*

**Done**
- Merged `upstream/main` (`f23fdff`, PR #6) into `feat/new-regressions`; `SESSION-LOG.md`
  conflict resolved keeping every line of both sides, ours on top.
- `regressions/13/repro.py`: the recipe from upstream's `test_lora.py`, on `common.py`
  unchanged; margin side with `greedy_params()` and seed 42, state-free baselines, step-4
  healthy control, and a separate test-exact side. 3 runs each on bad and fix.
- `regressions/16/repro.py`: context shift on Gemma 3 1B Q8_0 with a commit-compatible argv
  (10 modern flags dropped; listed in the doc). Turn 2 reuses the kept tokens after one logged
  shift; state-free replay; healthy control reusing unshifted KV.
- `regressions/17/repro.py`: the conversation from the script attached to PR #24411, sent as
  token ids via `/apply-template` and `/tokenize`; attempt 1 `--cache-ram 0`, attempt 2
  `--cache-ram 8192`, 3 runs each on bad and fix.

**Found**
- #13 is **not reproduced** on the pre-declared side (step 3): 0/3 bad, 0/3 fix.
- Step 2 diverges 3/3 on bad (`cache_n` 46, scale-1 KV reused at scale 0) and 0/3 on fix;
  step 5b likewise. Both are post-hoc, not the verdict. The upstream test fails 5 assertions
  on bad and passes on fix (3/3 each).
- #16 is **not reproduced** by the T6 rule: bad 3/3 (idx 0, margins 2.97/2.38) but fix also 3/3
  (idx 5, margins 0.07/0.24, pre-divergence diff 0.51). Control 0/3 on both. A state-free replay
  is not equivalent after any context shift, so this method cannot separate the bug from a
  correct shift. Both sides generate degenerate text.
- The 2025-03 server reports no `timings.cache_n`; reuse recorded as derived from `prompt_n`.
- #17 is **not reproduced** in either attempt: 0/3 bad, 0/3 fix, difference `0`. A checkpoint
  was restored on the final re-send on both commits (`cache_n` 1629 of 1634) and both returned
  "pineapple". In attempt 2 the RAM cache was enabled but never used (one slot, one
  conversation, `--no-cache-idle-slots`).
- None of the three meets the T6 rule. #13 does at steps 2 and 5b, but those were chosen
  after seeing the data.

**Next** — Rohan decides whether to run a new attempt for #13 with step 2 declared in
advance, a different design for #16, and a larger or Gemma 4 model for #17; then #14, #18.

## 2026-12-18 — T8 Steps 1–2 (`scripts/run_regressions.sh` + `runs/t8-rerun`) — *Antigravity*

**Done**
- Added [`scripts/run_regressions.sh`](scripts/run_regressions.sh) (`<out-dir> [candidate ...]`) covering all 18 rows (9 variants x buggy/fixed, `--runs 3`) from `docs/regression-results.md`, reusing existing `engines/<sha12>/cpu/bin/llama-server` binaries (or building via `scripts/build_at_commit.sh` if absent), checking `scripts/models.tsv` before running each model, downloading via `scripts/download_models.sh` when present, and writing atomic `<out-dir>/manifest.json` records.
- Tested syntax/argument validation (`bash -n`, `shellcheck`, and unknown candidate rejection exiting non-zero with usage error).
- Ran `bash scripts/run_regressions.sh runs/t8-rerun` across all candidates (`ok: 16`, `failed: 0`, `skipped_missing_model_row: 2`): all 16 runnable rows matched `docs/regression-results.md` on divergent counts, token indexes/IDs, margins, controls, and `cache_n` (flagging only expected schema/key updates from T6 wrap-up: `#1 [tinyllama]` now reports `a_vs_c` + `b_vs_c` and `#9 [attempt1-scale1]` uses key `lora_effect_scale0_vs_active` instead of `lora_effect_scale0_vs_scale1`); `#1 [gemma3]` buggy and fixed skipped cleanly with stderr notice because `gemma-3-1b-it` `Q4_K_M` is absent from `scripts/models.tsv` on `upstream/main` (pending PR #12).
- Stopped before T8 Steps 3–4 and before committing/pushing as requested; left all protected files untouched.

## 2026-12-18 — T7 step 4, builds and models — *Claude Code (Opus 5.5)*

**Done**
- Builds with `SBV_JOBS=2 scripts/build_at_commit.sh <commit> cpu`, one at a time; hashes
  extracted from `docs/regressions-new.md` by script. All 10 commits of #13, #16, #17, #18
  and #14 built; none failed. Results and every `build-info.json` are in "Build status".
- #13 recipe from `tools/server/tests/unit/test_lora.py::test_lora_global_change_clears_slot_cache`
  at the fix commit, added to the #13 entry.
- Models downloaded to `models/` and hashed with `sha256sum`: stories15M_MOE F16 and its LoRA,
  Gemma 3 1B Q8_0; TinyLlama Q4_K_M re-hashed. Table in "Models". `scripts/models.tsv` unchanged.

**Found**
- The upstream #13 test uses `ggml-org-dev/stories15M_MOE` and no `--lora-init-without-apply`;
  the doc had `ggml-org/stories15M_MOE`. Both repos report identical LFS hashes.
- All downloaded hashes match the LFS sha256 that Hugging Face reports.
- #14 (2024) builds CMake target `server`; the script installs it as `bin/llama-server`. Its
  `--help` (`docs/regressions-new/help/14-*.txt`) accepts only `--parallel`, `--ctx-size`,
  `--threads` and `--batch-size` of the flags `AGENTS.md` requires.
- Shiva's PR #6 is merged upstream (`f23fdff`); this branch is not rebased on it.
- `gh pr edit` fails with a Projects (classic) GraphQL error; the PR body was set with
  `gh api -X PATCH .../pulls/15 -F body=@<file>` instead.

**Next** — builds of #15, #19, #20; then repro scripts on top of the merged PR #6.

## 2026-12-18 — T7 steps 1–3, new regression candidates — *Claude Code (Sonnet 5.5)*

**Done**
- `docs/regressions-new.md`: 8 candidates (#13–#20) and the rejected PRs with reasons, from
  `gh` searches of merged PRs, closed issues and file history. Nothing built or reproduced.
- Checked against GitHub: every 40-character hash resolves, each fix is its PR's merge commit,
  each bad commit is its only parent, and no PR repeats one of #1–#12.

**Found**
- All 8 fixes are already in `v1.1.1`.
- No model is confirmed for 7 of the 8; only #13 has a report with a small model.
- #18 and #20 have no report of wrong text, only the code path. Four candidates are from
  2024, so their HTTP API differs from the one `sbv` uses.

**Next** — Rohan reviews the list, then a draft PR (T7 says stop here) and builds, starting
with #13, #14, #16 and #18.

## 2026-12-30 — PR #23 D18 review fix — *Codex*

- Keep non-finite evidence anomalous when a generation stops early at EOS. Added a NaN
  regression test and a CLI test using the stored non-finite marker and no fitted band.
- Merged `origin/main` at `cc36273` and preserved all 32 existing entries. See `log/codex.md`
  for verification.

## 2026-12-30 — T4 Round 4 scoring — *Codex*

- Fit both bands to the eligible fitting maxima. Exclude short EOS pairs and report the number
  of excluded text IDs and pairs. Apply D24 to every run and the pooled result in the Round 4
  status line. See `log/codex.md` for verification.

## 2026-12-30 — T8 round 2: add T7 candidates #13 and #14 — *Claude (lead, chat)*

- Pre-registered #13 and #14 for T8 round 2 before any round-2 run. #13's upstream test is
  dropped (no TLS in our builds).

## 2026-12-19 — T8 round 2 preregistration — *Claude (lead, chat)*

- Recorded T8 round 1 (0 candidates met D8 on Shiva's laptop; development data) and why the
  design had no power. Pre-registered round 2 in `docs/tasks/T8-regression-evaluation.md`.

## 2026-12-19 — T4 round 4 preparation — *Claude Code (Opus 5.5)*

**Done**
- Recorded the lead's decision in PR #18: round 3 fails D24 per run (6 of 8 miss). Pooled, the
  bound is 4.57% with duplicates and 4.96-5.03% depending on which duplicates are removed, so
  round 3 does not demonstrate D24. It is not re-scored.
- PR #21 (`feat/statecal4`), new files only: `configs/t4-statecal4-{p1,p5,p4,p2}-<b>.toml`, 2460
  cases per backend, each with its own text. Planned pairs per half: 240 for p1 and p5, 270 for
  p2, 120 for p4. `scripts/check_statecal4.py` enforces 200 per half in runs with 4 matching
  sets and 100 in p4, and fails if a text crosses halves or was used before.
- `scripts/sim_d24_power.py` simulates how often a healthy engine passes D24.

**Found**
- With the maximum as the band (the Round 4 spec), a run of 4 sets passes D24 in about 96% of
  trials at 120 per half and about 100% at 200. With the nearest-rank 99% band it is 79% and 98%.
- On main at `6f4a356`, `verdict.py` still uses the nearest-rank 99% band and has no early-EOS
  exclusion. Both are needed before round 4 is scored, not before it is run.

**Next** — CPU then CUDA runs once PR #21 is merged. The controls have not started.

## 2026-12-19 — T4 round 3, state calibration — *Claude Code (Opus 5.5)*

**Done** (branch `feat/statecal`, draft PR #18)
- Merged origin/main into `feat/controls`, keeping every SESSION-LOG entry whole (PR #12, since merged).
- `configs/t4-statecal-{p1,p5,p4,p2}-<b>.toml`: T3's step patterns on 48 fresh cases per pattern, with halves balanced by case id before any data. A coverage test checks them. The plan went into the PR before the runs.
- Ran all 8 at `c856721` on a clean tree: 0 errors, `not_exercised` 0. CPU took 5974 s and CUDA 2643 s.
- Ran the held-out report and the T3r verdicts with Codex's PR #19 (`abb7245`). An independent recheck found 0 problems in 312 rows.

**Found** (T3r runs are development data; no rule changed)
- D24 bound ≤ 5% passes in 2 of 8 runs: p5-cpu 0/124 (upper 2.39%) and p4-cpu 8/288 (4.96%). The six misses have upper bounds from 5.82% to 11.34%. `delta_mu` is fitted in 5 of 48 sets.
- T3r replay ANOMALOUS: 6 of 76 rows on CPU (two distinct p1-chat turn-2 pairs, just above `delta`), 0 of 76 on CUDA. No fault case is ANOMALOUS.
- Defect in my p5 config: `sc-p5e` and `sc-p5p` share texts and fall into one matching set. Their turn-1 pairs are identical, so 28 of the 38 held-out pairs in each erase set copy fitting pairs. Numbers without them are in the PR, as description only.

**Next** — Abhiram and Codex decide on the D24 misses and the p5 overlap. Controls (step 4) wait to be asked for.
## 2026-12-19 — T8 reference engine and D24 reporting — *Codex*

- Added `sbv verdict RUN --reference-engine FIXED_CALRUN` to PR #19 for D25 replay verdicts.
  Both engine commits appear in the regression output and in `verdicts.jsonl`.
- Updated `--heldout` to quote D24 and report exact one-sided 95% upper bounds with PASS/MISS
  per run and pooled. Added tests for the reference declaration, commit attribution, machine
  and model checks, and separate per-run and pooled outcomes.
- Full check passed. Pytest reported `713 passed, 12 deselected`.

## 2026-12-19 — T4 Round 4 preregistration — *Codex*

- Documented the fresh prompt split, minimum eligible counts, early EOS eligibility rule,
  maximum fitting bands and per-run and pooled D24 pass criterion before collecting Round 4
  results. Round 3 results stand as recorded.

## 2026-12-18 — T4 round-3 state calibration — *Codex*

**Done**
- Match probe replays to reference replays by backend, server settings, ordered step kinds, turn
  index and requested generation length. Ignore `corrupt` in the step pattern and test both P5
  fault variants against healthy erase cases. T8 can use a fixed-commit reference on the same machine.
- Report one-sided exact 95% Clopper–Pearson bounds for held-out false-positive rates and apply
  the 5% pooled bound target from D24. Added synthetic tests for the bounds and replay matching.

**Incomplete**
- Real round-3 counts await the state calibration runs.

## 2026-12-18 — T4 calibration and controls, rounds 1 and 2 — *Claude Code (Opus 5.5)*

**Done** (branch `feat/controls`, draft PR #12)
- T4 calibration configs: `t4-calib-{p1,p4,short-p1,short-p4}-<b>` (16 configs each, ubatch
  512/64/16/1) and `t4-calib-p2-<b>` (ubatch 32/64/16/1, because the engine clamps ubatch to
  batch 128). Halves are balanced by case id before any data. A coverage test checks that
  every T3 pair finds a calibration.
- `scripts/flip_model_bits.py`, its derived model rows, slot-payload fault-sweep configs, the
  Gemma 3 1B row, and a format-based manifest test.
- Reviewed Codex's PR #13 on real data. Wrote H2 and its decision rule in the PR before the
  round-2 runs.
- Ran round 2 on CPU then CUDA, commit `558c8ae`, clean tree: 10 runs, 768 records each,
  0 errors. Wall times: CPU 9672 s, CUDA 4087 s (in the PR body).

**Found** (verdicts at `f04edc1`; T3r runs are development data)
- H2 is no on CPU: 4 of 32 healthy replay pairs fall outside the ubatch bands, at FA on
  f16/f16 and FA on f16/q8_0. Round 1 had 15 of 26 outside. CUDA: 0 of 32 outside.
- Held-out negative control misses its targets. Pooled ≤2% passes in 4 of 10 runs (overall
  2.33%), and 34 of 508 matching sets have a band above 10%, most of them cross-config sets of
  about 24 held-out pairs. Short runs have almost no calibrated margin band. Nothing was
  changed after the results.
- The round-1 CUDA long runs recorded `sbv_git_dirty True` (files edited during the run).
  Round 2 replaces them.

**Next** — the controls (fault sweep, bit flips, repeats) after PR #13 merges. The H2 and
held-out misses go to Abhiram and Codex; no rule change from me.

## 2026-12-18 — T4 margin band and held-out reporting — *Codex*

**Done**
- Fit `delta_mu` from the finite first-divergence margins of matching fitting samples. Record the
  sample count and skip the margin comparison when fewer than 20 margins are available.
- Added `sbv verdict --heldout CALRUN`. Report the two band rates per matching set, count a pair
  flagged by either band once in the pooled rate, and report significant rate groups separately.
- Added synthetic regressions for the minimum sample count, independent bands, held-out splitting,
  pooled microbatch contrasts, and pair-level false-positive counts.

**Incomplete**
- The held-out report awaits the new recorded calibration runs.

## 2026-12-18 — T4 calibration matching and non-finite evidence — *Codex*

**Done**
- Match joint configuration endpoints and requested generation length, and keep one sample per
  prompt and exact configuration pair. The recorded P4 profile now matches three K/V diagonal
  contrasts, one per microbatch size.
- Test divergence rates separately at each requested length. Write unmatched one-token setup
  turns as error rows and continue with calibrated turns.
- Distinguish absent evidence from recorded non-finite log-probs under D18. Added tests for the
  P4 matrix, length mismatches, mixed-length verdicts, and missing and non-finite evidence.

## 2026-12-18 — T4 verdicts, step 2 — *Codex*

**Done**
- Merged T3 and the margin and calibration clarifications from PR #11. Reports and verdicts now
  share first-divergence and margin calculations. All eight local `t3r-*` reports were byte-for-byte
  identical to their pre-change output.
- Wired `sbv verdict` to T3 replay and cross-configuration records, and `--compare` to the model
  control's original and changed runs. Repeat `--calibration` for separate replay and cross-config
  calibration runs. Each run supplies all of its configuration contrasts.
- Added a fixture excerpt from `t3r-p1-cuda-a`, `p5-erase` turn 1, through the first divergence.
  A real T3 run without matching calibration exited 2 with `no matching calibration pairs`.

**Incomplete**
- Real T4 verdict counts and control detection rates require matching recorded calibration runs.

## 2026-12-18 — T4 verdicts, step 1 — *Codex*

**Done**
- Added pure verdict, calibration and group rate functions after merging the clarified T4 rules.
- Wrote 33 synthetic test cases covering all outcomes, calibration filtering and pooling, and the
  one-sided Fisher test with Bonferroni correction. The focused suite passed with `33 passed`.
- The full check passed with `424 passed, 2 deselected` once loopback sockets were enabled for the
  existing fake-server tests. The first run was blocked by the sandbox's socket restriction.

**Incomplete**
- CLI and T3 record integration are pending the T3 merge and the project lead's go-ahead.

## 2026-12-18 — T6 wrap-up (`#6` clean control, `#1` Gemma 3 1B, `#9` LoRA scale 64, `docs/regression-results.md`) — *Antigravity*

**Done**
- Candidate `#6` (`PR #14742`): Documented from `01612b74090d:src/llama-kv-cache-unified.cpp:1255-1267` why stream-0 `(b)` also diverged (empty `s=1` overwrote `data[0..255]` with `0`), added a no-shift multi-stream control (`parallel=2, ctx_size=1024, id_slot=1` vs `parallel=1, ctx_size=512, id_slot=0`, `0` context shifts logged), and ran `runs/repro-6-v2/` (3/3 buggy diverge on `(a)` and `(b)` while clean control is `0/3` at `0.0`; 3/3 fixed match `0.0` across `(a)`, `(b)`, and control).
- Candidate `#1` (`PR #30666`): Verified ungated `ggml-org/gemma-3-1b-it-GGUF` (`gemma-3-1b-it-Q4_K_M.gguf`, `806058240` bytes, rev `f9c28bcd85737ffc5aef028638d3341d49869c27`, SHA-256 `8ccc5cd1f1b3602548715ae25a66ed73fd5dc68a210412eea643eb20eb75a135`), reverted `scripts/models.tsv` in PR #6 for CI (exact row in `docs/regression-results.md`), updated `regressions/1/repro.py` (with `add_special=False` default + healthy checkpoint control `(b)` + `n_swa` and checkpoint log counts), confirmed `n_swa = 512` and checkpoint creation/restoration/erasure in logs, and ran `runs/repro-1-gemma3/` (`3/3` idx-0 divergence `108` vs `67107` on buggy `7951f601e894`; `0/3` at `0.0` on fixed `f174553e1621`; healthy control `0/3` on both).
- Candidate `#9` (`PR #32434`): Preserved Attempt 1 (`runs/repro-9/`, `"not reproduced at output level; fix visible in cache_n"`), added `--lora-scale` and `--ignore-eos` (default unchanged), swept `1.0..64.0` on `3574df84b776`, and ran Attempt 2 at `--lora-scale 64.0 --ignore-eos` (`runs/repro-9-v2/`: `3/3` idx-1 divergence `29966` vs `13` on buggy `3574df84b776`; `0/3` token divergence on fixed `52975342ff6b` and `0/3` on control `(b)`).
- Added `docs/regression-results.md` covering all runs, commands, margins, provenance hashes, and noting new candidates moved to T7 (Rohan).
- Left `scripts/models.tsv` and protected `tests/unit/test_models_manifest.py` unchanged so CI stays green; previously, `test_manifest_row_is_pinned[gemma-3-1b-it-Q4_K_M]` passes while `test_manifest_covers_every_model_at_every_quantization` fails until the project lead updates the allowed model list in `tests/unit/test_models_manifest.py`.

## 2026-12-18 — T6 Candidate #6 reproduction (`regressions/6/repro.py`) — *Antigravity*

**Done**
- Added `regressions/6/repro.py` reproducing Candidate #6 (`PR #14742`: multi-stream K-shift overwrites stream 0 and leaves streams > 0 unshifted) using commit-compatible 2025 server flags (`LLAMA_SET_ROWS=1`, `--parallel 2 --ctx-size 512` with `--kv-unified` and `--no-context-shift` omitted) against single-stream `--parallel 1 --ctx-size 256` control `(c)`.
- Triggered 1 context shift (`n_keep=1, n_discard=127`) on Turn 1 (`253 -> 256` tokens) and ran a multi-token suffix continuation on Turn 2 (`n_predict=128`, forcing fresh compute graph allocation past `#14482` graph-reuse) across 3 fresh runs on buggy `01612b74090d` and 3 fresh runs on fixed `d6fb3f6b49b2`:
  - Buggy `01612b74090d`: both multi-stream slot 1 `(a_vs_c)` and multi-stream slot 0 `(b_vs_c)` diverged 3/3 at token `0` (`450` vs `305`, `baseline_top1_minus_top2_margin=1.996336` for `(a)`; `450` vs `13`, `baseline_top1_minus_top2_margin=1.996336` for `(b)`).
  - Fixed `d6fb3f6b49b2`: both `(a_vs_c)` and `(b_vs_c)` matched 3/3 bit-for-bit across all 128 tokens (`tokens_match=true`, `max_same_token_logprob_diff_before_divergence=0.0`).

## 2026-12-18 — T6 Candidate #1 check (`regressions/1/repro.py`, not reproduced on TinyLlama) — *Antigravity*

**Done**
- Added `regressions/1/repro.py` testing Candidate #1 (`PR #30666`: SWA checkpoint invalidation logic) with `--ctx-checkpoints 8 --checkpoint-min-step 1 --cache-ram 0` and the 4-step `P[:2]` / `U[:5]` / `P[:1]` / `P[:2]` prompt sequence on TinyLlama-1.1B Q4_K_M across 3 fresh runs on buggy `7951f601e894` and 3 fresh runs on fixed `f174553e1621`.
- Recorded **not reproduced** on TinyLlama (`reproduced=false`, `checkpoints_created_in_log=0`, `tokens_match=true`, `max_same_token_logprob_diff_before_divergence=0.0` across all 3 buggy and 3 fixed runs): confirmed in `tools/server/server-context.cpp` lines 3993-3996 at `7951f601e894` that `do_checkpoint` requires `ctx_tgt_seq_rm_type == FULL/RS || n_swa > 0`, whereas TinyLlama has `n_swa=0` and partial `seq_rm` support, and `scripts/models.tsv` contains no SWA/hybrid model.

## 2026-12-18 — T6 Candidate #3 reproduction (`regressions/3/repro.py`) — *Antigravity*

**Done**
- Added `regressions/3/repro.py` reproducing Candidate #3 (`PR #27530`: failed slot restore leaves dirty K/V data that corrupts subsequent inference) with `--kv-unified --flash-attn off --parallel 2 --ctx-size 1024`, overwriting `[4096 : len - len // 4]` of `slot0.bin` with `0xff`, verifying `POST /slots/0?action=restore` HTTP 400 failure and comparing subsequent `id_slot=1` completions against clean restore `(b)` and state-free `(c)` controls.
- Ran 3 fresh trials each on buggy `a1de614ba37d` and fixed `08618ff8e735`:
  - Buggy `a1de614ba37d`: `(a)` corrupted restore returned HTTP 400 and diverged 3/3 vs `(c)` at token `0` (`788` vs `12613`, `baseline_top1_minus_top2_margin=0.303756`, `baseline_token_logprob_on_stateful=null`); `(b)` clean restore returned HTTP 200 and matched `(c)` 3/3 (`0.0`).
  - Fixed `08618ff8e735`: `(a)` corrupted restore returned HTTP 400 and matched `(c)` 3/3 (`max_same_token_logprob_diff_before_divergence=0.0`); `(b)` clean restore returned HTTP 200 and matched `(c)` 3/3 (`0.0`).

## 2026-12-18 — T6 Candidate #9 reproduction (`regressions/9/repro.py`) — *Antigravity*

**Done**
- Added `regressions/9/repro.py` reproducing Candidate #9 (`PR #32434`: RAM prompt cache restores KV computed under mismatched LoRA scale) using TinyLlama-1.1B Q4_K_M and a deterministic minimal valid GGUF v3 LoRA adapter (`blk.{0,4,10,16}.attn_q.weight`, rank 4) generated via Python `struct` with `--lora --lora-init-without-apply`.
- Verified active LoRA effect (`lora_effect_scale0_vs_scale1`: diverges at token `35`, `29881` vs `299`) and ran 3 fresh trials each on buggy `3574df84b776` and fixed `52975342ff6b`:
  - Buggy `3574df84b776`: case `(a)` restored mismatched `scale=0` RAM cache (`a_cache_n=139`) while running `scale=1`, diverging 3/3 vs `(c)` at token `35` (`29881` vs `299`, `baseline_top1_minus_top2_margin=0.032409`, `max_same_token_logprob_diff_before_divergence=0.082838`); case `(b)` control had `b_cache_n=0` and matched `(c)` 3/3 (`0.0`).
  - Fixed `52975342ff6b`: rejected the mismatched RAM cache entry (`a_cache_n=1`, BOS only) and kept matching `(b)` cache (`b_cache_n=139`); under `cache_prompt` batch-size/BOS split on TinyLlama `Q4_K_M`, `(a)` still diverged 3/3 at token `17` (`414` vs `269`, `baseline_top1_minus_top2_margin=0.477373`) and `(b)` diverged 3/3 at token `35` (`29881` vs `299`, `baseline_top1_minus_top2_margin=0.032409`).

## 2026-12-17 — T6 Candidate #5 reproduction (`extra_env` + `regressions/5/repro.py`) — *Antigravity*

**Done**
- Added optional `extra_env: Mapping[str, str] | None = None` to `Server.__init__` in `src/sbv/server.py` (merged over `child_env(os.environ)` only when provided) and unit test `test_extra_env_reaches_subprocess_and_preserves_existing_env` in `tests/unit/test_server.py`.
- Added `regressions/5/repro.py` testing Candidate #5 (`PR #28498`: KV cache rotation mismatch on slot save/restore with `-ctk q8_0 -ctv q8_0 -fa on` and `LLAMA_ATTN_ROT_DISABLE=1`), capturing raw restore HTTP status/body, `timings.cache_n`, `a_vs_c` and `b_vs_c` comparisons via `regressions.common.compare_runs`, persistent server logs, and SHA-256/`build-info.json` provenance.
- Verified in server logs that TinyLlama 1.1B (`head_dim = 64`) activates KV rotation cleanly (`attn_rot_k = 1, attn_rot_v = 1` on `e5983d67043b`; `n_rot_k = 64, n_rot_v = 64` on `210791069bf5`) and disables it (`0`) when `LLAMA_ATTN_ROT_DISABLE=1`.
- Ran 3 fresh trials on buggy `e5983d67043b` (`a` restore HTTP 200, `cache_n=242`, `a_vs_c` diverged 3/3 at token `0`: `4709` vs `29881`, `baseline_top1_minus_top2_margin=1.345601`, `baseline_token_logprob_on_stateful=null`; `b` control diverged 3/3 at token `8`: `29906` vs `29889`, `baseline_top1_minus_top2_margin=0.028332` under `cache_n=242` vs `0` batch split) and 3 fresh trials on fixed `210791069bf5` (`a` restore HTTP 400 with `incompatible key rotation (64 instead of 0)`, `cache_n=0`, `a_vs_c` matched 3/3 with `max_same_token_logprob_diff_before_divergence=0.0`; `b` control diverged 3/3 identically at token `8` with `baseline_top1_minus_top2_margin=0.028332`).

## 2026-12-17 — PR #6 review fixes for Candidate #10 — *Antigravity*

**Done**
- Extracted shared reproduction helpers into `regressions/common.py` (`settings`, `greedy_params`, `completion_to_dict`, `extract_chunk_top_logprobs`, `compare_runs`, `load_provenance`, `run_fresh_trials`) and refactored `regressions/10/repro.py` to run via `uv run python -m regressions.10.repro` with `--runs` and `--bos-prompts`.
- Replaced cross-token log-prob differences with `max_same_token_logprob_diff_before_divergence`, cross-side token log-probs, and top-1 minus top-2 margins at `first_divergence`.
- Added strict SSE error / HTTP / token-count (`>= 128`) assertions, `threading.Lock` mid-generation timing proof (`stream_tokens_when_pin_sent`, `pin_sent_at < last_stream_token_at`), persistent baseline/stateful server logs next to `--out`, and SHA-256/`build-info.json` provenance verification.
- Reran 12 fresh trials (4 commands x 3 runs): default no-shared-BOS gave 3/3 token-2 divergence on `69f201a2051e` and 0/3 on `23b0202a189c` (`max_same_token_logprob_diff_before_divergence=0.0`); `--bos-prompts` gave 3/3 token-2 divergence on `69f201a2051e` and 3/3 token-50 divergence (`349` vs `350`, `baseline_top1_minus_top2_margin=0.002254`) on `23b0202a189c` due to the 1-token shared `BOS` cache entry.

## 2026-12-17 — T6 Candidate #10 reproduction — *Antigravity*

**Done**
- Downloaded `tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf` via `scripts/download_models.sh`.
- Added `regressions/10/repro.py` reproducing Candidate #10 (PR #30295, busy pinned `id_slot` overwritten from RAM prompt cache) on CPU with `sbv.server.Server` and `sbv.client.Client`.
- Ran 3 fresh runs on buggy `69f201a2051e` (3/3 diverged at token 2: `964` vs `1431`, `logprob_diff=0.764645`) and 3 fresh runs on fixed `23b0202a189c` (0/3 diverged, `max_logprob_diff=0.0`).

**Decided**
- Initial run with `add_special=True` on both `story` and `bread` hit a 1-token shared `BOS` cache entry (`cached n_tokens = 1`) that flipped a `0.0195` logprob near-tie at token 50 even on fixed `23b0202a189c`; switched `story`/`followup` tokenization to `add_special=False` (keeping `bread` at `add_special=True`) so the fixed commit isolates PR #30295 cleanly without changing prompt strings.

**Not tested**
- Candidates #5, #9, #3, #1, #6, and new T6 candidates (scoped to #10 only in this step).

## 2026-12-18 — T3 commit 11, scripted replies — *Claude Code (Opus 5.5)*

**Done**
- A complete step may have a `reply`. The next turn's prompt is then the previous prompt ids,
  the reply and the new text, each tokenized without BOS; generated tokens are never
  re-tokenized. A reply on the last turn is refused.
- `cache_n_expected` is the common prefix of the slot tokens and the new prompt, less one
  when it is the whole prompt (`server-context.cpp:4106`, `:4292`). The slot is the last
  prompt and its generated ids less one, empty after a restart, erase or refused restore,
  and the saved tokens after an accepted restore. The existing tests pass unchanged.
- Every turn but the last in `t3-p1-*` and `t3-p4-*` has a reply of 29–36 tokens (real
  `/tokenize`). Each turn records its `reply_text`.
- Reran P1 and P4 on CPU and CUDA, twice each (`runs/t3r-*`), from the working tree that
  became this commit; earlier `runs/t3-*` are kept.

**Found**
- Cross-config `prompt ids differ: 0` in every run (P1 16 comparable turns, P4 8 per pair),
  and `cache_n mismatches: 0`, `not_exercised: 0` everywhere. Each `a`/`b` pair is identical
  in tokens, logprobs and top-k.
- Stateful vs replay, identical pairs: P1 5/18 on CPU and 9/18 on CUDA; P4 5/20 and 10/20.
- With shared prompts the turn after the accepted payload fault diverges from its replay
  exactly as `p5-erase` and `p5-restart` do, on CPU and CUDA. The token-0 divergence seen
  on CUDA without replies is not seen here. No claim is made about the cause.

**Next** — PR #4 marked ready for review; Abhiram reviews.

## 2026-12-17 — T3 commits 6–10 and acceptance — *Claude Code (Opus 5.5)*

**Done**
- Merged `origin/main` (`3393fa7`, no rebase). `f4407cb` refuses a save between a corrupt step
  and its restore. `a2e797a` slot-file corruption, `1b337c7` evidence from the server log,
  `4c011a7` stateful-vs-replay and cross-config report sections, `4f529a2` the six
  `configs/t3-*.toml` files with unit and engine tests. CI green on each commit.
- Changes from the plan's file lists: token comparison moved to `src/sbv/tally.py` to keep
  `report.py` under 400 lines; `tests/fixtures/` holds the real log excerpts.
- P2 sized with the real `/tokenize`: 234, 165 and 38 new tokens; `p5-fault-partial` has a
  6-token prompt, so its offset is −3084.
- The `t3-*-a`/`-b` runs were made at `4c011a7` with the commit-9 configs in the working tree;
  `sbv_source_sha256` is the same as at `4f529a2`.

**Found** — TinyLlama Q4_K_M, CPU and CUDA (RTX 4050, 23/23 layers offloaded)
- All 12 runs (`p1 p2 p4` × `cpu cuda` × `a b`) complete with no error record. Each `a`/`b`
  pair is identical in tokens, logprobs and top-k (P1 2306 and 2402, P2 896 and 896, P4 2271
  and 2656 tokens on CPU and CUDA).
- Every expected mechanism was exercised: `not_exercised: 0` and `cache_n mismatches: 0` in
  every run. P2 split the batch on turn 1 and shifted context on turn 2 in both K types; the
  replays logged the same shift.
- Stateful vs replay, identical pairs: P1 6/18 on CPU and 14/18 on CUDA; P2 3/4 on both; P4
  4/20 on CPU and 14/20 on CUDA. All first-divergence margins are below 0.3. No claim is
  made about the cause.
- Slot faults, the same on CPU and CUDA under both FA values: the header fault (offset 0,
  113 → 142) and the partial fault (offset 132760, 1 → 254) are refused with
  `Unable to restore slot: No available space in KV cache or invalid slot save file`; the
  payload fault (last byte, offset 293651, 185 → 70) is accepted. On CUDA its following turn
  diverges from its replay at token 0, while the uncorrupted `p5-erase` and `p5-restart`
  replays are identical.
- T1 still gives identical 1776/1776 (CPU) and 1840/1840 (CUDA) against `runs/cpu-a` and
  `runs/cuda-a`.
- `sbv` killed with SIGKILL after the save in `p5-erase`: no `llama-server` left, the resume
  completed 32/32 with no torn line and is identical to `runs/t3-p1-cpu-a`.

**Next** — Abhiram reviews draft PR #4.

## 2026-12-16 — T3 commits 2–5, stopped at the review checkpoint — *Claude Code (Opus 5.5)*

**Done**
- Draft PR #4. `245fe2e` case steps, `e18b164` prompt timings with `n_keep`/`n_discard`,
  `d6369b6` steps with token-id continuation, `697e1b8` state-free replay and `kind` in the
  report. CI green on each commit.
- Changes from the plan's file lists: `src/sbv/errors.py` holds `ConfigError` and `ProbeError`,
  so `cases.py` and `config.py` do not import each other; client slot calls return both counts
  (`n_written`, `n_read`), which the events need. `corrupt` raises `ProbeError` until commit 6.

**Found** — CPU, TinyLlama Q4_K_M, `p1-chat` with flash attention off and on, from a scratch
config that is not committed (`runs/t3-smoke-p1`)
- `cache_n == cache_n_expected` on turns 1 and 2: 44 and 132 in both configurations. Turn 1
  with flash attention off ended on `eos` at its 64th token, and turn 2 still matched.
- Replay of turn 1 diverges from its stateful turn at token 2 (FA off) and token 4 (FA on).
  Turn 2 has identical tokens in both; logprobs differ at 62/64 and 16/16. No claim is made
  about the cause.
- `sbv report runs/cpu-a --compare runs/cpu-b` still gives identical 1776/1776.

**Next** — Abhiram reviews the checkpoint; commit 6 waits for the go-ahead.

## 2026-12-16 — PR #2 review fixes — *Antigravity*

**Done**
- Updated `scripts/build_at_commit.sh` to fail early when an unsupported GPU backend (`cuda` or `vulkan`) is requested at an older commit and to record full `opt_args` + `backend_args` + `extra_args` in `build-info.json` (`cmake_args`).
- Updated `docs/regressions.md` for all PR #2 review items: added `Reachable through llama-server` column and code-verified reasons across all 12 entries, marked Candidate #4 (`LLAMA_STATE_SEQ_FLAGS_ON_DEVICE`) and Candidate #11 (`q->ne[3] > mask->ne[3]`) as not reachable via `llama-server`, updated Candidate #6 flags (`LLAMA_SET_ROWS=1`, default context shift) and verified 40-char hash (`d6fb3f6b49b27ef1c0f4cf5128e041f7e7dc03af`), noted Candidate #11 is still present in `v1.1.1`, and replaced `unverified` with `none linked` for PRs without linked issues.

## 2026-12-16 — T1 commits 9–11 and acceptance — *Claude Code (Sonnet 5.5)*

**Done**
- `aa9b060` `sbv report` with run comparison, `c4935d2` CPU and CUDA configs and engine-marked
  tests, `197c74f` Vulkan removed from the T1 spec and plan.
- Built the CUDA engine (`-DCMAKE_CUDA_ARCHITECTURES=89`, toolkit 13.3.73) and ran every
  acceptance command from clean commit `197c74f`. Output is in PR #1.

**Found** on this laptop, TinyLlama Q4_K_M, 8 cases, flash attention off and on, 2 repeats
- CPU run twice: identical 1776/1776 tokens, logprobs and top-k identical.
- CUDA run twice: identical 1840/1840 tokens, logprobs and top-k identical.
- A CPU run killed with SIGKILL after its first record and resumed is identical to the
  uninterrupted run.
- CPU against CUDA: 18 of 32 pairs diverge in tokens. No claim is made about the cause.
- 0 greedy violations, 0 non-finite logprobs and 0 truncated turns in both backends. 4
  ambiguous tokens, in the CPU flash-attention-on configuration.
- `tokens_cached` in the `/completion` reply is `slot.prompt.n_tokens()`
  (server-context.cpp:2432), the size of the slot after generation. It is 69 for a 6-token
  prompt and 64 generated tokens in a fresh process with `--no-cache-prompt`. It does not
  measure prompt-cache reuse.

**Limitation** — no usable Vulkan device under WSL, so no Vulkan engine was built or run.
`vulkaninfo --summary`, devices section:

```
Devices:
========
GPU0:
	apiVersion         = 1.4.354
	driverVersion      = 26.2.4
	vendorID           = 0x10005
	deviceID           = 0x0000
	deviceType         = PHYSICAL_DEVICE_TYPE_CPU
	deviceName         = llvmpipe (LLVM 22.1.2, 256 bits)
	driverID           = DRIVER_ID_MESA_LLVMPIPE
	driverName         = llvmpipe
	driverInfo         = Mesa 26.2.4-1ubuntu1~26.04.1 (LLVM 22.1.2)
	conformanceVersion = 1.3.1.1
	deviceUUID         = 6d657361-3236-2e32-2e34-2d3175627500
	driverUUID         = 6c6c766d-7069-7065-5555-494400000000
```

## 2026-12-16 — T1 pre-runner fixes and commit 8 — *Claude Code (Sonnet 5.5)*

**Done** (each pushed with CI green)
- `d965a39` non-finite logprobs kept as null, with `non_finite_indexes`
- `078a13b` resume refused on changed `sbv_source_sha256`, `sbv_git_commit`, `sbv_git_dirty`
- `8a29901` `flock` on the run directory
- `4407f6c` raw body of a `MalformedResponse` saved under `logs/`
- `e8979b5` `truncated` recorded per turn
- `c63d6d4` runner and `sbv run` (commit 8)

**Checked, not acceptance evidence**
- CPU engine built. A two-case smoke run of `c63d6d4` on it (TinyLlama Q4_K_M, 16 tokens)
  wrote two ok records: `capital` exact, `japanese` utf8_gaps at indexes 1 and 2.
- No conflict between plan and engine found so far.

**Limitation**
- `vulkaninfo --summary` shows one device: `llvmpipe (LLVM 22.1.2, 256 bits)`,
  `PHYSICAL_DEVICE_TYPE_CPU`, Mesa 26.2.4-1ubuntu1~26.04.1. No Vulkan engine was built or run.

**Incomplete** — stopped at a usage limit. Remaining work is listed in `TODO.md`. A CUDA build
was started in the background and had not reported a result when the session stopped.

## 2026-12-16 — T1 commits 6–7 — *Claude Code (Sonnet 5.5)*

**Done**
- Rejected server settings that llama-server would choose for itself; `--log-verbosity 4` as
  a fixed argument; HTTP client with token/probability alignment; append-only run store with
  resume. Stopped before the runner, as planned.

**Decided** (approved by Abhiram)
- Alignment follows llama.cpp's own `validate_utf8`, ported, not UTF-8 validity. A missing
  `completion_probabilities` key and trailing tokens without an entry are accepted only when
  `content` contains U+FFFD.

**Verified beyond the unit tests** (one-off scripts, not committed)
- The port matched the compiled v1.1.1 function on 467,844 inputs, and alignment matched a
  brute-force enumeration of assignments on 300,000 random replies.
- The client ran against an unmodified v1.1.1 CPU build with TinyLlama Q4_K_M: completion,
  the missing-key case, and slot save, erase and restore.
- A process appending records was sent SIGKILL 40 times and resumed each time with no gap,
  duplicate or digest failure.

**Incomplete** — two open questions, see `TODO.md`. CUDA and Vulkan are still untested.

## 2026-12-16 — T1 commits 1–5 — *Claude Code (Sonnet 5.5)*

**Done**
- Model manifest and download script (TinyLlama Q4_K_M downloaded and hash-checked), typed
  configuration, provenance, fake server, llama-server lifecycle. Draft PR #1.
- SIGINT handler and `git_state()` for `sbv_git_dirty`. The manifest field, `generated_text`
  and the report's LIMITATION line belong to later commits and are not written yet.

**Hit** — two places where the T1 plan conflicts with llama.cpp `1579b02`. Stopped before
commit 6 for a decision; neither has been worked around.
- Alignment rule 2 requires a completing entry's `bytes` to be valid UTF-8. The server's
  `validate_utf8` (server-common.cpp:1121) does not check continuation bytes: compiled and
  run on the pieces `E3`, `61`, `62`, it skips two tokens and emits bytes `E3 61 62`.
  Separately, the reply has no `completion_probabilities` key when every token was skipped
  (server-task.cpp:351): reproduced on a CPU build with `n_predict` 1 and a logit bias onto
  `<0xE3>`. The plan would record both as `MalformedResponse`.
- `LLAMA_LOG_INFO` maps to TRACE (common/log.cpp:551), above the default verbosity, so the
  planned grep for `using device` and `offloaded` cannot match. On a CPU build, another line
  from the same macro (`model buffer size`) appeared 0 times by default and 46 times with
  `--log-verbosity 4`.

**Not tested**
- CUDA and Vulkan builds. `nvcc` is not installed.

## 2026-12-16 — T2 regression catalogue and historical build script — *Antigravity*

**Done**
- Catalogued and verified 12 state-dependent `llama.cpp` regressions across all 6 state categories in `docs/regressions.md` (`gh issue view`, `gh pr view`, and `git show --stat` for every fixing and buggy parent commit).
- Extended `scripts/build_at_commit.sh` to detect available CMake options (`GGML_CUDA`/`LLAMA_CUDA`/`LLAMA_CUBLAS`, `GGML_VULKAN`/`LLAMA_VULKAN`, `LLAMA_BUILD_TESTS`, `LLAMA_BUILD_SERVER`/`LLAMA_SERVER`, `LLAMA_USE_PREBUILT_UI`, `LLAMA_OPENSSL`/`LLAMA_SERVER_SSL`, `LLAMA_CURL`) and server binary targets (`llama-server` vs `server`, `bin/` vs root).
- Verified `SBV_JOBS=2 scripts/build_at_commit.sh v1.1.1 cpu` and ran CPU build trials (both buggy parent and fixing commit) for Candidates #1 (PR #30666), #3 (PR #27530), and #6 (PR #14742); all 7 builds succeeded cleanly without patching `llama.cpp`.

**Decided**
- Selected 10 wrong/divergent-output candidates and 2 error/halt-only candidates (#2 / PR #32309 and #8 / PR #17000) to stay within the <= 2 crash/error limit while covering all 6 state categories.
- Rejected single-prompt / non-stateful bugs (e.g., #30580 perf-only SWA reprocessing threshold without output divergence, and #29314 single-call kernel unit failure) in favor of multi-turn, slot-state, and multi-sequence regressions.

**Hit**
- `v1.1.1` Vulkan built (`llvmpipe (LLVM 22.1.2, 256 bits)` software driver in WSL2; recorded as a limitation per `SETUP.md`).
- `cuda-toolkit-12-8` apt install timed out on the 464 MB `libcublas-12-8` package over slow network (`nvcc` not yet installed); deferred so T2 PR is not blocked.

**Not tested**
- CUDA `v1.1.1` build and historical commit trials on CUDA/Vulkan (`cpu` backend used for all 3 historical commit pairs).

## 2026-12-16 — Repository foundation — *Claude (chat)*

**Done**
- Package skeleton, CI, pull request template, project documents, engine build script.

**Decided**
- Pin llama.cpp `v1.1.1`, because a named release is easier to cite than a nightly build.
- TOML configuration, because `tomllib` avoids a YAML dependency.

**Not tested**
- CUDA and Vulkan engine builds. Only the CPU build was run.

<!-- Template

## YYYY-MM-DD — goal — *agent*

**Done** · **Decided** (with the reason) · **Hit** (problems) · **Incomplete**
-->
