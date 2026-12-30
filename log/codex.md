# Codex work log

## 2026-12-30 — PR #23 D18 review fix

- Merged `origin/main` at `cc36273` in `201f08b` and verified that all 32 prior session-log
  entries from both parents were preserved verbatim.
- The two new regression tests reproduced the lost anomaly before the fix. Non-finite
  evidence now gives `ANOMALOUS` with reason `non_finite` after an early EOS, including
  when no band was fitted. The exclusion report counts finite early stops.
- The full check exited zero with loopback access for fixture servers. Ruff reported
  `78 files already formatted` and `All checks passed!`. Mypy reported
  `Success: no issues found in 45 source files`. Pytest reported
  `755 passed, 12 deselected`. ShellCheck exited zero. Engine tests were deselected,
  and no calibration runs were started.

## 2026-12-30 — T4 Round 4 scoring

- Implemented maximum fitting bands, early-EOS exclusions and overall D24 reporting on
  `feat/round4-scoring`, based on `0ada72a`.
- Added checks for the old nearest-rank boundary and early-EOS exclusions through the CLI.
  The fixed-reference T8 CLI path remains covered by the existing tests.
- Full check passed. Pytest reported `735 passed, 12 deselected`, and strict mypy checked 44
  files. The offline security scan found zero flagged checks. Engine tests, calibration runs
  and historical rescoring were skipped.
