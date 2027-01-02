"""Apply the T8 rule to a quick-suite run (docs/tasks/T5-suites-and-paper.md, part B).

Usage: uv run python scripts/quick_gate.py CANDIDATE_RUN REFERENCE_RUN

CANDIDATE_RUN holds the verdicts.jsonl of `sbv verdict CANDIDATE_RUN --reference-engine
REFERENCE_RUN`. The records of both runs are read too, because a verdict row does not say that a
turn failed to exercise its state, or that a reference record is an error.

Exit codes: 0 PASS, 1 FAIL, 2 INCOMPLETE. Single pairs outside a band are printed and never fail
the gate: healthy data exceeds each band about once per (n + 1) samples (D24).
"""

import argparse
import json
import sys
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

from sbv.store import StoreError, read_run
from sbv.verdict import ELIGIBLE_OUTCOMES, RATE_ALPHA, Calibration, _fisher_greater

PATTERNS = {"P1": "prompt-cache reuse", "P5": "save, restart, restore"}
# Always both patterns, even if one has no eligible text, so a lost pattern never loosens it.
THRESHOLD = RATE_ALPHA / len(PATTERNS)
PASS, FAIL, INCOMPLETE = range(3)
Row = dict[str, Any]


@dataclass(frozen=True)
class Counts:
    """Divergent and eligible texts of the candidate, and of the reference's fitting half."""

    divergent: int
    texts: int
    reference_divergent: int
    reference_texts: int

    def p_value(self, divergent: int) -> Fraction:
        reference = Calibration(0.0, 0, self.reference_divergent, self.reference_texts)
        return _fisher_greater(divergent, self.texts, reference)

    @property
    def smallest_firing(self) -> int | None:
        """The fewest divergent candidate texts that would fail the gate, if any number would."""
        counts = range(self.texts + 1)
        return next((count for count in counts if self.p_value(count) <= THRESHOLD), None)


def count(probe: str, rows: Sequence[Row]) -> Counts:
    eligible = [row for row in rows if row["outcome"] in ELIGIBLE_OUTCOMES]
    references = {
        (row["calibration_divergent_prompts"], row["calibration_rate_prompts"])
        for row in rows
        if row["calibration_rate"] is not None
    } or {(0, 0)}
    if len(references) != 1:
        raise ValueError(f"{probe}: expected one calibration, got {sorted(references)}")
    divergent = sum(row["t_star"] is not None for row in eligible)
    counts = Counts(divergent, len(eligible), *references.pop())
    # sbv wrote the p-value into the rows. It must be the one these counts give.
    stored = {row["p_value"] for row in rows} - {None}
    if stored - {float(counts.p_value(divergent))}:
        raise ValueError(f"{probe}: {counts} does not give the stored p-value {sorted(stored)}")
    return counts


def run_problems(name: str, directory: Path) -> Iterator[str]:
    manifest, records, _ = read_run(directory)
    if len(records) != len(manifest["plan"]):
        yield f"{name}: {len(records)} of {len(manifest['plan'])} planned records"
    for record in records:
        if record["status"] != "ok":
            yield f"{name}: {record['key']} is a run error ({record['status']})"
        for turn in record["turns"]:
            if turn.get("not_exercised", False):
                yield f"{name}: {record['key']} turn {turn['index']} did not exercise its state"


def pair_lines(rows: Sequence[Row]) -> tuple[list[str], list[str]]:
    """The pairs that fail the gate, and those that leave it incomplete."""
    failures, problems = [], []
    for row in rows:
        pair = f"{row['key_a']} turn {row['turn_index']}"
        if row["non_finite"]:
            failures.append(f"{pair} is non-finite")
        elif row["outcome"] not in ELIGIBLE_OUTCOMES:
            problems.append(f"{pair} is {row['outcome']} ({row['reason']})")
        elif row["outcome"] == "ANOMALOUS" and row["reason"] is None:
            print(
                f"{pair} is outside a band, which does not fail the gate: d={row['d']} "
                f"(delta {row['delta']}), mu_a={row['mu_a']} mu_b={row['mu_b']} "
                f"(delta_mu {row['delta_mu']})"
            )
    return failures, problems


def gate(candidate: Path, reference: Path) -> int:
    lines = (candidate / "verdicts.jsonl").read_text(encoding="utf-8").splitlines()
    rows: list[Row] = [json.loads(line) for line in lines]
    if unknown := {row["probe"] for row in rows} - PATTERNS.keys():
        raise ValueError(f"{candidate}: not a quick-suite run, it has probes {sorted(unknown)}")
    failures, problems = pair_lines(rows)
    problems += [*run_problems("candidate", candidate), *run_problems("reference", reference)]
    for probe, label in PATTERNS.items():
        counts = count(probe, [row for row in rows if row["probe"] == probe])
        p_value, needed = counts.p_value(counts.divergent), counts.smallest_firing
        print(
            f"{probe} ({label}): divergent texts: candidate {counts.divergent}/{counts.texts}, "
            f"reference {counts.reference_divergent}/{counts.reference_texts}; "
            f"p={float(p_value):.6g}, threshold {float(THRESHOLD):g}; smallest candidate count "
            f"that fires: {'none' if needed is None else needed}"
        )
        if needed is None:
            problems.append(f"{probe} has NO POWER: no candidate count could fire")
        if p_value <= THRESHOLD:
            failures.append(f"{probe} diverges more often than the reference")
    for line in failures:
        print(f"fail: {line}")
    for line in problems:
        print(f"incomplete: {line}")
    return FAIL if failures else INCOMPLETE if problems else PASS


def main() -> int:
    parser = argparse.ArgumentParser(description="Apply the T8 rule to a quick-suite run.")
    parser.add_argument("candidate", type=Path, help="candidate run directory, already judged")
    parser.add_argument("reference", type=Path, help="reference run directory")
    args = parser.parse_args()
    try:
        code = gate(args.candidate, args.reference)
    except (StoreError, OSError, KeyError, TypeError, ValueError) as error:
        print(f"error: cannot judge: {error!r}", file=sys.stderr)
        code = INCOMPLETE
    print(("PASS", "FAIL", "INCOMPLETE")[code])
    return code


if __name__ == "__main__":
    sys.exit(main())
