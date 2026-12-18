"""Token-by-token agreement between pairs of turns. No verdicts."""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from itertools import zip_longest
from typing import Any

Record = Mapping[str, Any]


def _margin(turn: Record, index: int) -> str:
    """Top-1 minus top-2 logprob among a token's candidates: how close the greedy choice was."""
    tops = turn["top_logprobs"]
    candidates = (tops[index] if index < len(tops) else None) or ()
    finite = sorted((c["logprob"] for c in candidates if c["logprob"] is not None), reverse=True)
    return f"{finite[0] - finite[1]:.6g}" if len(finite) >= 2 else "unknown"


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
        for index, (x, y) in enumerate(zip_longest(ours, theirs, fillvalue="end")):
            if x != y:
                margins = f"{_margin(left, index)} vs {_margin(right, index)}"
                yield (
                    f"{where}: first divergent token at index {index}: {x} vs {y}; "
                    f"top-1 minus top-2 margin {margins}"
                )
                return
            # Only counted up to a divergence: after it the two contexts differ.
            self.identical += 1
            self.probability_differences += (
                left["logprobs"][index] != right["logprobs"][index]
                or left["top_logprobs"][index] != right["top_logprobs"][index]
            )
        self.identical_pairs += 1

    def line(self) -> str:
        if not self.pairs:
            return "no pairs compared"
        counts = f"identical {self.identical}/{self.tokens} tokens in {self.pairs} pair(s)"
        if self.probability_differences:
            return f"{counts}; logprobs or top-k differ at {self.probability_differences} token(s)"
        return f"{counts}; logprobs and top-k identical on those tokens"
