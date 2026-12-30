# Codex work log

## 2026-12-30 — T4 Round 4 scoring

- Implemented maximum fitting bands, early-EOS exclusions and overall D24 reporting on
  `feat/round4-scoring`, based on `0ada72a`.
- Added checks for the old nearest-rank boundary and early-EOS exclusions through the CLI.
  The fixed-reference T8 CLI path remains covered by the existing tests.
- Full check passed. Pytest reported `735 passed, 12 deselected`, and strict mypy checked 44
  files. The offline security scan found zero flagged checks. Engine tests, calibration runs
  and historical rescoring were skipped.
