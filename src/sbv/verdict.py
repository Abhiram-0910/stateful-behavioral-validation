"""Calibrate numerical noise and judge pairs of generations without I/O."""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from fractions import Fraction
from hashlib import sha256
from math import comb, isfinite
from typing import Literal

from sbv.tally import first_divergence, top_two_margin

PairKind = Literal["replay", "cross_config", "model"]
ServerValue = bool | int | str
Contrast = frozenset[tuple[str, frozenset[ServerValue]]]
Top = tuple[tuple[int, float | None], ...]


class Outcome(StrEnum):
    ERROR = "ERROR"
    INPUT_MISMATCH = "INPUT_MISMATCH"
    UNSTABLE = "UNSTABLE"
    CONSISTENT = "CONSISTENT"
    EXPECTED = "EXPECTED"
    ANOMALOUS = "ANOMALOUS"
    UNATTRIBUTED = "UNATTRIBUTED"


@dataclass(frozen=True)
class Group:
    probe: str
    kind: PairKind
    configs: tuple[str, str]


@dataclass(frozen=True)
class Server:
    backend: str
    settings: Mapping[str, ServerValue]


@dataclass(frozen=True)
class Generation:
    prompt_tokens: tuple[int, ...]
    request: Mapping[str, object]
    tokens: tuple[int, ...]
    logprobs: tuple[float | None, ...]
    top_logprobs: tuple[Top | None, ...] = ()
    # Supplied when the generation stopped on EOS and the record identifies that token.
    eos_token_id: int | None = None


@dataclass(frozen=True)
class Side:
    key: str
    generation: Generation | None = None
    error: str | None = None
    repeats: tuple[Generation, ...] = ()


@dataclass(frozen=True)
class Pair:
    group: Group
    case_id: str
    server_a: Server
    server_b: Server
    a: Side
    b: Side
    not_exercised: bool = False
    turn_index: int = 0

    @property
    def keys(self) -> tuple[str, str]:
        return self.a.key, self.b.key


@dataclass(frozen=True)
class Evidence:
    t_star: int | None = None
    token_a: int | None = None
    token_b: int | None = None
    mu_a: float | None = None
    mu_b: float | None = None
    rank_b_in_a: int | None = None
    rank_a_in_b: int | None = None
    d: float | None = None


@dataclass(frozen=True)
class ExcludedSample:
    keys: tuple[str, str]
    outcome: Outcome
    reason: str


@dataclass(frozen=True)
class Calibration:
    delta: float
    delta_prompts: int
    divergent_prompts: int
    prompts: int
    excluded: tuple[ExcludedSample, ...] = ()

    @property
    def r0(self) -> float:
        return self.divergent_prompts / self.prompts


class CalibrationError(ValueError):
    def __init__(self, message: str, excluded: tuple[ExcludedSample, ...] = ()) -> None:
        super().__init__(message)
        self.excluded = excluded


@dataclass(frozen=True)
class Verdict:
    keys: tuple[str, str]
    group: Group
    outcome: Outcome
    evidence: Evidence
    delta: float
    calibration_prompts: int
    reason: str | None = None
    logprob_only: bool = False
    p_value: float | None = None


def _prefix_difference(a: Generation, b: Generation, size: int) -> float | None:
    if not size or min(len(a.logprobs), len(b.logprobs)) < size:
        return None
    largest = 0.0
    for left, right in zip(a.logprobs[:size], b.logprobs[:size], strict=True):
        if left is None or right is None or not (isfinite(left) and isfinite(right)):
            return None
        largest = max(largest, abs(left - right))
    return largest


def _top_at(generation: Generation, index: int) -> Top:
    return (generation.top_logprobs[index] or ()) if index < len(generation.top_logprobs) else ()


def _cross_rank(token: int | None, top: Top) -> int | None:
    return next((rank for rank, (candidate, _) in enumerate(top, 1) if candidate == token), None)


def _measure(a: Generation, b: Generation) -> Evidence:
    index = first_divergence(a.tokens, b.tokens)
    if index is None:
        return Evidence(d=_prefix_difference(a, b, len(a.tokens)))
    token_a = a.tokens[index] if index < len(a.tokens) else a.eos_token_id
    token_b = b.tokens[index] if index < len(b.tokens) else b.eos_token_id
    top_a, top_b = _top_at(a, index), _top_at(b, index)
    return Evidence(
        t_star=index,
        token_a=token_a,
        token_b=token_b,
        mu_a=top_two_margin([logprob for _, logprob in top_a[:2]]),
        mu_b=top_two_margin([logprob for _, logprob in top_b[:2]]),
        rank_b_in_a=_cross_rank(token_b, top_a),
        rank_a_in_b=_cross_rank(token_a, top_b),
        d=_prefix_difference(a, b, index),
    )


def _has_missing_evidence(evidence: Evidence) -> bool:
    if evidence.d is None and evidence.t_star != 0:
        return True
    return evidence.t_star is not None and None in (
        evidence.token_a,
        evidence.token_b,
        evidence.mu_a,
        evidence.mu_b,
    )


def _request_parameters(generation: Generation) -> dict[str, object]:
    return {name: value for name, value in generation.request.items() if name != "cache_prompt"}


def _disagrees_with_repeat(generation: Generation, repeats: tuple[Generation, ...]) -> bool:
    signature = generation.tokens, generation.logprobs
    return any((other.tokens, other.logprobs) != signature for other in repeats)


def _assess(pair: Pair) -> tuple[Evidence, ExcludedSample | None]:
    a, b = pair.a.generation, pair.b.generation
    if pair.a.error is not None or pair.b.error is not None:
        return Evidence(), ExcludedSample(pair.keys, Outcome.ERROR, "record_error")
    if a is None or b is None:
        return Evidence(), ExcludedSample(pair.keys, Outcome.ERROR, "missing_side")
    evidence = _measure(a, b)
    if _has_missing_evidence(evidence):
        return evidence, ExcludedSample(pair.keys, Outcome.ERROR, "missing_evidence")
    if a.prompt_tokens != b.prompt_tokens:
        return evidence, ExcludedSample(pair.keys, Outcome.INPUT_MISMATCH, "prompt_tokens")
    if _request_parameters(a) != _request_parameters(b):
        return evidence, ExcludedSample(pair.keys, Outcome.INPUT_MISMATCH, "request_parameters")
    if _disagrees_with_repeat(a, pair.a.repeats) or _disagrees_with_repeat(b, pair.b.repeats):
        return evidence, ExcludedSample(pair.keys, Outcome.UNSTABLE, "repeat_disagrees")
    return evidence, None


def _contrast(a: Server, b: Server) -> Contrast | None:
    if a.settings.keys() != b.settings.keys():
        return None
    return frozenset(
        (field, frozenset((value, b.settings[field])))
        for field, value in a.settings.items()
        if value != b.settings[field]
    )


def _matching_contrast(probe: Pair, sample: Pair) -> Contrast | None:
    if (
        sample.group.kind != "cross_config"
        or len(
            {
                probe.server_a.backend,
                probe.server_b.backend,
                sample.server_a.backend,
                sample.server_b.backend,
            }
        )
        != 1
    ):
        return None
    contrast = _contrast(sample.server_a, sample.server_b)
    if not contrast:
        return None
    if probe.group.kind == "cross_config":
        return contrast if contrast == _contrast(probe.server_a, probe.server_b) else None
    if len(contrast) != 1 or next(iter(contrast))[0] != "ubatch_size":
        return None
    if probe.group.kind == "model":
        probe_settings = {k: v for k, v in probe.server_a.settings.items() if k != "ubatch_size"}
        sample_settings = {k: v for k, v in sample.server_a.settings.items() if k != "ubatch_size"}
        return contrast if probe_settings == sample_settings else None
    fields = ("flash_attn", "cache_type_k", "cache_type_v")
    if any(
        field not in probe.server_a.settings
        or probe.server_a.settings[field] != sample.server_a.settings.get(field)
        for field in fields
    ):
        return None
    return contrast


def fit_calibration(probe: Pair, candidates: Iterable[Pair]) -> Calibration:
    """Fit one band against matching prompts and retain each excluded sample and reason."""
    samples: dict[tuple[tuple[int, ...], Contrast], Evidence] = {}
    exclusions: list[ExcludedSample] = []
    matched = False
    for sample in candidates:
        contrast = _matching_contrast(probe, sample)
        if contrast is None:
            continue
        matched = True
        # The first hex digit is the high nibble of the first byte.
        if (sha256(sample.case_id.encode()).digest()[0] >> 4) % 2:
            continue
        evidence, excluded = _assess(sample)
        if excluded is None:
            assert sample.a.generation is not None
            samples[sample.a.generation.prompt_tokens, contrast] = evidence
        else:
            exclusions.append(excluded)

    excluded_samples = tuple(exclusions)
    if not matched:
        raise CalibrationError(f"{probe.group}: no matching calibration pairs")
    prompt_count = len({prompt for prompt, _ in samples})
    if prompt_count < 20:
        raise CalibrationError(
            f"{probe.group}: fitting half kept {prompt_count} distinct prompts (requires 20)",
            excluded_samples,
        )
    maxima = sorted(evidence.d for evidence in samples.values() if evidence.d is not None)
    if not maxima:
        raise CalibrationError(f"{probe.group}: no shared-prefix differences", excluded_samples)
    # Integer arithmetic gives the exact nearest rank, including multiples of 100.
    rank = (99 * len(maxima) + 99) // 100
    delta_prompts = {prompt for (prompt, _), evidence in samples.items() if evidence.d is not None}
    divergent = {prompt for (prompt, _), evidence in samples.items() if evidence.t_star is not None}
    return Calibration(
        maxima[rank - 1], len(delta_prompts), len(divergent), prompt_count, excluded_samples
    )


def judge_pair(pair: Pair, calibration: Calibration) -> Verdict:
    evidence, excluded = _assess(pair)
    if excluded is not None:
        return Verdict(
            pair.keys,
            pair.group,
            excluded.outcome,
            evidence,
            calibration.delta,
            calibration.delta_prompts,
            reason=excluded.reason,
        )
    diverged = evidence.t_star is not None
    above_band = any(
        value is not None and value > calibration.delta
        for value in (evidence.d, evidence.mu_a, evidence.mu_b)
    )
    if above_band:
        outcome = Outcome.UNATTRIBUTED if pair.not_exercised else Outcome.ANOMALOUS
    else:
        outcome = Outcome.EXPECTED if diverged else Outcome.CONSISTENT
    return Verdict(
        pair.keys,
        pair.group,
        outcome,
        evidence,
        calibration.delta,
        calibration.delta_prompts,
        logprob_only=above_band and not diverged,
    )


def _fisher_greater(divergent: int, prompts: int, calibration: Calibration) -> Fraction:
    # Condition on the margins of the table and sum the upper hypergeometric tail.
    total_divergent = divergent + calibration.divergent_prompts
    total = prompts + calibration.prompts
    numerator = sum(
        comb(total_divergent, count) * comb(total - total_divergent, prompts - count)
        for count in range(divergent, min(prompts, total_divergent) + 1)
    )
    return Fraction(numerator, comb(total, prompts))


def _group_tests(
    pairs: Sequence[Pair], verdicts: Sequence[Verdict], calibrations: Mapping[Group, Calibration]
) -> dict[Group, Fraction]:
    eligible = {Outcome.CONSISTENT, Outcome.EXPECTED, Outcome.ANOMALOUS}
    groups: dict[Group, dict[tuple[int, ...], bool]] = {}
    for pair, verdict in zip(pairs, verdicts, strict=True):
        if verdict.outcome in eligible:
            assert pair.a.generation is not None
            prompt = pair.a.generation.prompt_tokens
            prompts = groups.setdefault(pair.group, {})
            prompts[prompt] = prompts.get(prompt, False) or verdict.evidence.t_star is not None
    return {
        group: _fisher_greater(sum(prompts.values()), len(prompts), calibrations[group])
        for group, prompts in groups.items()
    }


def judge_pairs(pairs: Sequence[Pair], calibrations: Mapping[Group, Calibration]) -> list[Verdict]:
    """Judge in input order, then apply the rate test across eligible groups."""
    verdicts = [judge_pair(pair, calibrations[pair.group]) for pair in pairs]
    tests = _group_tests(pairs, verdicts, calibrations)
    if not tests:
        return verdicts
    threshold = Fraction(1, 100 * len(tests))
    for index, verdict in enumerate(verdicts):
        p_value = tests.get(verdict.group)
        if p_value is not None:
            if verdict.outcome == Outcome.EXPECTED and p_value <= threshold:
                verdict = replace(verdict, outcome=Outcome.ANOMALOUS, reason="rate")
            verdicts[index] = replace(verdict, p_value=float(p_value))
    return verdicts
