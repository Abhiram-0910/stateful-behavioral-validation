"""Simulate how often a healthy engine passes the D24 bound, for a given round-4 design.

Usage: uv run python scripts/sim_d24_power.py [--trials N] [--seed S]

It prints, for each design, the false-positive rate and the share of trials in which the exact
one-sided 95% Clopper-Pearson upper bound of the pooled held-out pairs is at most 5%.

Assumptions
- Healthy fitting and held-out pairs are exchangeable: both halves draw from one distribution.
- Every pair has a distance d, uniform on [0, 1). Only ranks matter, so any continuous
  distribution gives the same answer. With "sparse" d, a pair has d = 0 unless it diverges.
- A pair diverges with probability DIVERGING (0.45, about round 3's rate). Only a diverging pair
  has a margin mu, also uniform and independent of d. "all" gives every pair a margin.
- delta and delta_mu are fitted per matching set, delta_mu only from 20 or more margins. A
  held-out pair counts once if either value is above its band.
- The band is the maximum of the fitting values (the Round 4 spec), or their nearest-rank 99th
  percentile (what verdict.py computed in round 3). The two are equal up to 99 values. Above
  that, the percentile is the second largest value or lower, and so flags more healthy pairs.
- Matching sets are independent. Real sets of one run share their prompts across configurations,
  so real pass rates vary more than these.
"""

import argparse
import random
from collections.abc import Sequence

from sbv.heldout import clopper_pearson_upper

LIMIT = 0.05
DIVERGING = 0.45
MIN_MARGINS = 20
Pair = tuple[float, float | None]
# Held-out pairs per set, matching sets, d, margins.
DESIGNS = (
    (120, 4, "continuous", "diverging"),
    (120, 4, "continuous", "all"),
    (120, 4, "sparse", "none"),
    (120, 12, "continuous", "diverging"),
    (200, 4, "continuous", "diverging"),
    (200, 4, "continuous", "all"),
    (240, 4, "continuous", "diverging"),
)


def band(values: Sequence[float], rule: str) -> float:
    rank = len(values) if rule == "max" else (99 * len(values) + 99) // 100
    return sorted(values)[rank - 1]


def draw(rng: random.Random, distance: str, margins: str) -> Pair:
    diverges = rng.random() < DIVERGING
    d = rng.random() if distance == "continuous" or diverges else 0.0
    return d, rng.random() if margins == "all" or (margins == "diverging" and diverges) else None


def false_positives(rng: random.Random, pairs: int, distance: str, margins: str, rule: str) -> int:
    """Fit one matching set's bands, then count its flagged held-out pairs."""
    fitting = [draw(rng, distance, margins) for _ in range(pairs)]
    delta = band([d for d, _ in fitting], rule)
    mus = [mu for _, mu in fitting if mu is not None]
    delta_mu = band(mus, rule) if len(mus) >= MIN_MARGINS else 1.0
    held_out = (draw(rng, distance, margins) for _ in range(pairs))
    return sum(d > delta or (mu is not None and mu > delta_mu) for d, mu in held_out)


def most_allowed(total: int) -> int:
    """The largest false-positive count whose upper bound is within the limit."""
    count = 0
    while clopper_pearson_upper(count + 1, total) <= LIMIT:
        count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulate the D24 pass rate of a healthy engine.")
    parser.add_argument("--trials", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    rng = random.Random(args.seed)
    print("pairs sets d          margins   band  allowed  fp rate  passes")
    for pairs, sets, distance, margins in DESIGNS:
        total = pairs * sets
        allowed = most_allowed(total)
        for rule in ("max", "p99"):
            counts = [
                sum(false_positives(rng, pairs, distance, margins, rule) for _ in range(sets))
                for _ in range(args.trials)
            ]
            rate = sum(counts) / (args.trials * total)
            passes = sum(count <= allowed for count in counts) / args.trials
            print(
                f"{pairs:5} {sets:4} {distance:10} {margins:9} {rule:4} {allowed:8}"
                f"  {rate:7.2%}  {passes:6.1%}"
            )


if __name__ == "__main__":
    main()
