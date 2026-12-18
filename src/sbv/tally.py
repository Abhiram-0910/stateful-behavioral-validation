"""Token-by-token agreement between pairs of turns. No verdicts."""

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from math import isfinite
from typing import Any

Record = Mapping[str, Any]


def first_divergence(ours: Sequence[int], theirs: Sequence[int]) -> int | None:
    """Return the first differing index, including where one sequence ends."""
    for index, (left, right) in enumerate(zip(ours, theirs, strict=False)):
        if left != right:
            return index
    return min(len(ours), len(theirs)) if len(ours) != len(theirs) else None


def top_two_margin(logprobs: Sequence[float | None]) -> float | None:
    """Measure the gap between the first two ranked candidates when both are known."""
    if len(logprobs) < 2:
        return None
    best, second = logprobs[:2]
    if best is None or second is None or not (isfinite(best) and isfinite(second)):
        return None
    return best - second


def _display_margin(turn: Record, index: int) -> str:
    tops = turn["top_logprobs"]
    candidates = (tops[index] if index < len(tops) else None) or ()
    margin = top_two_margin([candidate["logprob"] for candidate in candidates[:2]])
    return f"{margin:.6g}" if margin is not None else "unknown"


@dataclass
class Tally:
    """Token-by-token agreement over any number of record pairs."""

    pairs: int = 0
    tokens: int = 0
    identical: int = 0
    probability_differences: int = 0
    identical_pairs: int = 0
    prompt_mismatches: int = 0

    def add(self, label: str, a: Record, b: Record) -> Iterator[str]:
        """Count one pair of records. Yields a line for anything that is not identical."""
        for side, record in (("A", a), ("B", b)):
            if record["error"]:
                yield f"  {label}: error in {side} ({record['error']['type']}), not compared"
                return
            if record["status"] == "skipped":
                yield f"  {label}: skipped in {side}, not compared"
                return
        if len(a["turns"]) != len(b["turns"]):
            yield f"  {label}: {len(a['turns'])} vs {len(b['turns'])} turns, not compared"
            return
        for left, right in zip(a["turns"], b["turns"], strict=True):
            yield from self.compare(f"  {label} turn {left['index']}", left, right)

    def compare(self, where: str, left: Record, right: Record) -> Iterator[str]:
        """Count one pair of turns. Yields a line unless their tokens are identical."""
        if left["prompt_token_ids"] != right["prompt_token_ids"]:
            self.prompt_mismatches += 1
            yield f"{where}: prompt token ids differ, not compared"
            return
        self.pairs += 1
        ours, theirs = left["generated_token_ids"], right["generated_token_ids"]
        self.tokens += max(len(ours), len(theirs))
        divergence = first_divergence(ours, theirs)
        # After a divergence, the two contexts differ.
        for index in range(len(ours) if divergence is None else divergence):
            self.identical += 1
            self.probability_differences += (
                left["logprobs"][index] != right["logprobs"][index]
                or left["top_logprobs"][index] != right["top_logprobs"][index]
            )
        if divergence is None:
            self.identical_pairs += 1
        else:
            x = ours[divergence] if divergence < len(ours) else "end"
            y = theirs[divergence] if divergence < len(theirs) else "end"
            margins = f"{_display_margin(left, divergence)} vs {_display_margin(right, divergence)}"
            yield (
                f"{where}: first divergent token at index {divergence}: {x} vs {y}; "
                f"top-1 minus top-2 margin {margins}"
            )

    def line(self) -> str:
        if not self.pairs:
            return "no pairs compared"
        counts = f"identical {self.identical}/{self.tokens} tokens in {self.pairs} pair(s)"
        if self.probability_differences:
            return f"{counts}; logprobs or top-k differ at {self.probability_differences} token(s)"
        return f"{counts}; logprobs and top-k identical on those tokens"
