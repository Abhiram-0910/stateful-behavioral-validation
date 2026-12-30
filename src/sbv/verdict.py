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
Endpoint = frozenset[tuple[str, ServerValue]]
Contrast = frozenset[Endpoint]
Top = tuple[tuple[int, float | None], ...]


class Outcome(StrEnum):
    ERROR = "ERROR"
    INPUT_MISMATCH = "INPUT_MISMATCH"
    UNSTABLE = "UNSTABLE"
    CONSISTENT = "CONSISTENT"
    EXPECTED = "EXPECTED"
    ANOMALOUS = "ANOMALOUS"
    UNATTRIBUTED = "UNATTRIBUTED"


ELIGIBLE_OUTCOMES = frozenset({Outcome.CONSISTENT, Outcome.EXPECTED, Outcome.ANOMALOUS})
RATE_ALPHA = Fraction(1, 100)
REPLAY_FIELDS = ("flash_attn", "cache_type_k", "cache_type_v")


@dataclass(frozen=True)
class Group:
    probe: str
    kind: PairKind
    configs: tuple[str, str]
    n_predict: int | None = None
    step_pattern: tuple[str, ...] = ()
    turn_index: int | None = None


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
    non_finite_indexes: frozenset[int] = frozenset()
    stopped_at_eos: bool = False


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
    planned_n_predict: int | None = None
    step_pattern: tuple[str, ...] = ()

    @property
    def keys(self) -> tuple[str, str]:
        return self.a.key, self.b.key

    @property
    def n_predict(self) -> int | None:
        for side in (self.a, self.b):
            if side.generation is not None:
                length = side.generation.request.get("n_predict")
                if type(length) is int:
                    return length
        return self.planned_n_predict

    @property
    def early_eos(self) -> bool:
        length = self.planned_n_predict or self.n_predict
        return length is not None and any(
            generation is not None
            and (generation.stopped_at_eos or generation.eos_token_id is not None)
            and len(generation.tokens) < length
            for generation in (self.a.generation, self.b.generation)
        )

    @property
    def excluded_by_early_eos(self) -> bool:
        if not self.early_eos:
            return False
        _, excluded = _assess(self)
        return excluded is not None and excluded.reason == "early_eos"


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
    non_finite: bool = False

    @property
    def mu(self) -> float | None:
        return (
            max(self.mu_a, self.mu_b) if self.mu_a is not None and self.mu_b is not None else None
        )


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
    delta_mu: float | None = None
    delta_mu_samples: int = 0

    @property
    def r0(self) -> float:
        return self.divergent_prompts / self.prompts


@dataclass(frozen=True)
class CalibrationKey:
    kind: PairKind
    backend: str
    n_predict: int
    settings: Contrast
    step_pattern: tuple[str, ...] = ()
    turn_index: int | None = None


class CalibrationError(ValueError):
    def __init__(self, message: str, excluded: tuple[ExcludedSample, ...] = ()) -> None:
        super().__init__(message)
        self.excluded = excluded


class NoMatchingCalibration(CalibrationError):
    """No candidate has the probe's requested length and configuration contrast."""


@dataclass(frozen=True)
class Verdict:
    keys: tuple[str, str]
    group: Group
    outcome: Outcome
    evidence: Evidence
    delta: float | None
    calibration_prompts: int
    reason: str | None = None
    logprob_only: bool = False
    p_value: float | None = None
    delta_mu: float | None = None
    delta_mu_samples: int = 0

    @property
    def margin_uncalibrated(self) -> bool:
        return self.delta_mu is None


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


def _is_non_finite(value: float | None, marked: bool) -> bool:
    return marked if value is None else not isfinite(value)


def _chosen_non_finite(generation: Generation, stop: int | None = None) -> bool:
    return any(
        _is_non_finite(value, index in generation.non_finite_indexes)
        for index, value in enumerate(generation.logprobs[:stop])
    )


def _side_non_finite(side: Side, divergence: int | None) -> bool:
    generation = side.generation
    assert generation is not None
    # The repeat check uses the entire chosen-token sequence. A comparison without
    # repeats uses the shared prefix and the evidence at the first divergence.
    stop = None if divergence is None or side.repeats else divergence + 1
    if _chosen_non_finite(generation, stop) or any(map(_chosen_non_finite, side.repeats)):
        return True
    return divergence is not None and any(
        _is_non_finite(value, divergence in generation.non_finite_indexes)
        for _, value in _top_at(generation, divergence)[:2]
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
    non_finite = _side_non_finite(pair.a, evidence.t_star) or _side_non_finite(
        pair.b, evidence.t_star
    )
    evidence = replace(evidence, non_finite=non_finite)
    if not non_finite:
        if pair.early_eos:
            return Evidence(), ExcludedSample(pair.keys, Outcome.ERROR, "early_eos")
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
    fields = {field for field, value in a.settings.items() if value != b.settings[field]}
    if not fields:
        return None
    return frozenset(frozenset((field, s.settings[field]) for field in fields) for s in (a, b))


def _is_partition_contrast(contrast: Contrast | None) -> bool:
    return contrast is not None and {field for field, _ in next(iter(contrast))} == {"ubatch_size"}


def _calibration_key(pair: Pair, kind: PairKind) -> CalibrationKey | None:
    backend, length = pair.server_a.backend, pair.n_predict
    if backend != pair.server_b.backend or length is None:
        return None
    if kind == "cross_config":
        contrast = _contrast(pair.server_a, pair.server_b)
        return CalibrationKey(kind, backend, length, contrast) if contrast else None
    fields = pair.server_a.settings.items()
    if kind == "replay":
        if not pair.step_pattern:
            return None
        return CalibrationKey(
            kind,
            backend,
            length,
            frozenset({frozenset(fields)}),
            pair.step_pattern,
            pair.turn_index,
        )
    profile = frozenset((key, value) for key, value in fields if key != "ubatch_size")
    return CalibrationKey(kind, backend, length, frozenset({profile}))


def _candidate_key(sample: Pair, kind: PairKind) -> CalibrationKey | None:
    if kind == "replay":
        return _calibration_key(sample, kind) if sample.group.kind == "replay" else None
    if sample.group.kind != "cross_config":
        return None
    if kind != "cross_config" and not _is_partition_contrast(
        _contrast(sample.server_a, sample.server_b)
    ):
        return None
    return _calibration_key(sample, kind)


def heldout_matching_key(sample: Pair) -> CalibrationKey | None:
    if sample.group.kind == "replay":
        return _calibration_key(sample, "replay")
    cross = _candidate_key(sample, "cross_config")
    if cross is None:
        return None
    contrast = _contrast(sample.server_a, sample.server_b)
    if not _is_partition_contrast(contrast):
        return cross
    # Preserve the Round 2 matching sets when reporting a state-free partition run.
    settings = sample.server_a.settings
    if not set(REPLAY_FIELDS) <= settings.keys():
        return None
    profile = frozenset((key, settings[key]) for key in REPLAY_FIELDS)
    return replace(cross, kind="replay", settings=frozenset({profile}))


def is_fitting_prompt(case_id: str) -> bool:
    # The first hex digit is the high nibble of the first byte.
    return (sha256(case_id.encode()).digest()[0] >> 4) % 2 == 0


def calibration_sample_key(sample: Pair) -> tuple[tuple[int, ...], frozenset[str]]:
    assert sample.a.generation is not None
    return sample.a.generation.prompt_tokens, frozenset(sample.group.configs)


def fit_calibration(probe: Pair, candidates: Iterable[Pair]) -> Calibration:
    """Fit one band against matching prompts and retain each excluded sample and reason."""
    wanted = _calibration_key(probe, probe.group.kind)
    matching = (
        sample
        for sample in candidates
        if wanted is not None and _candidate_key(sample, wanted.kind) == wanted
    )
    return fit_matching_set(probe.group, matching)


def fit_matching_set(group: Group, matching: Iterable[Pair]) -> Calibration:
    """Fit the calibration bands on the fitting half of a selected matching set."""
    samples: dict[tuple[tuple[int, ...], frozenset[str]], Evidence] = {}
    exclusions: list[ExcludedSample] = []
    matched = False
    for sample in matching:
        matched = True
        if not is_fitting_prompt(sample.case_id):
            continue
        evidence, excluded = _assess(sample)
        if excluded is None:
            samples.setdefault(calibration_sample_key(sample), evidence)
        else:
            exclusions.append(excluded)

    excluded_samples = tuple(exclusions)
    if not matched:
        raise NoMatchingCalibration(f"{group}: no matching calibration pairs")
    prompt_count = len({prompt for prompt, _ in samples})
    if prompt_count < 20:
        raise CalibrationError(
            f"{group}: fitting half kept {prompt_count} distinct prompts (requires 20)",
            excluded_samples,
        )
    maxima = [value for evidence in samples.values() if (value := evidence.d) is not None]
    if not maxima:
        raise CalibrationError(f"{group}: no shared-prefix differences", excluded_samples)
    margins = [value for evidence in samples.values() if (value := evidence.mu) is not None]
    delta_prompts = {prompt for (prompt, _), evidence in samples.items() if evidence.d is not None}
    divergent = {prompt for (prompt, _), evidence in samples.items() if evidence.t_star is not None}
    return Calibration(
        max(maxima),
        len(delta_prompts),
        len(divergent),
        prompt_count,
        excluded_samples,
        delta_mu=max(margins) if len(margins) >= 20 else None,
        delta_mu_samples=len(margins),
    )


def above_band(value: float | None, band: float | None) -> bool:
    return value is not None and band is not None and value > band


def judge_pair(pair: Pair, calibration: Calibration | None) -> Verdict:
    evidence, excluded = _assess(pair)
    verdict = Verdict(pair.keys, pair.group, Outcome.ERROR, evidence, None, 0)
    if calibration is not None:
        verdict = replace(
            verdict,
            delta=calibration.delta,
            calibration_prompts=calibration.delta_prompts,
            delta_mu=calibration.delta_mu,
            delta_mu_samples=calibration.delta_mu_samples,
        )
    diverged = evidence.t_star is not None
    if evidence.non_finite:
        return replace(
            verdict,
            outcome=Outcome.ANOMALOUS,
            reason="non_finite",
            logprob_only=not diverged,
        )
    if calibration is None:
        reason = (
            "early_eos"
            if excluded is not None and excluded.reason == "early_eos"
            else "no_matching_calibration"
        )
        return replace(verdict, reason=reason)
    if excluded is not None:
        return replace(verdict, outcome=excluded.outcome, reason=excluded.reason)
    exceeds = above_band(evidence.d, calibration.delta) or above_band(
        evidence.mu, calibration.delta_mu
    )
    if exceeds:
        outcome = Outcome.UNATTRIBUTED if pair.not_exercised else Outcome.ANOMALOUS
    else:
        outcome = Outcome.EXPECTED if diverged else Outcome.CONSISTENT
    return replace(verdict, outcome=outcome, logprob_only=exceeds and not diverged)


def _fisher_greater(divergent: int, prompts: int, calibration: Calibration) -> Fraction:
    # Condition on the margins of the table and sum the upper hypergeometric tail.
    total_divergent = divergent + calibration.divergent_prompts
    total = prompts + calibration.prompts
    numerator = sum(
        comb(total_divergent, count) * comb(total - total_divergent, prompts - count)
        for count in range(divergent, min(prompts, total_divergent) + 1)
    )
    return Fraction(numerator, comb(total, prompts))


def rate_tests(
    pairs: Sequence[Pair], verdicts: Sequence[Verdict], calibrations: Mapping[Group, Calibration]
) -> dict[Group, Fraction]:
    groups: dict[Group, dict[tuple[int, ...], bool]] = {}
    for pair, verdict in zip(pairs, verdicts, strict=True):
        if pair.group in calibrations and verdict.outcome in ELIGIBLE_OUTCOMES:
            assert pair.a.generation is not None
            prompt = pair.a.generation.prompt_tokens
            prompts = groups.setdefault(pair.group, {})
            prompts[prompt] = prompts.get(prompt, False) or verdict.evidence.t_star is not None
    return {
        group: _fisher_greater(sum(prompts.values()), len(prompts), calibrations[group])
        for group, prompts in groups.items()
    }


def judge_pairs(
    pairs: Sequence[Pair], calibrations: Mapping[Group, Calibration | None]
) -> list[Verdict]:
    """Judge in input order, then apply the rate test across eligible groups."""
    verdicts = [judge_pair(pair, calibrations[pair.group]) for pair in pairs]
    tests = rate_tests(
        pairs, verdicts, {group: band for group, band in calibrations.items() if band is not None}
    )
    if not tests:
        return verdicts
    threshold = RATE_ALPHA / len(tests)
    for index, verdict in enumerate(verdicts):
        p_value = tests.get(verdict.group)
        if p_value is not None and verdict.reason != "early_eos":
            if verdict.outcome == Outcome.EXPECTED and p_value <= threshold:
                verdict = replace(verdict, outcome=Outcome.ANOMALOUS, reason="rate")
            verdicts[index] = replace(verdict, p_value=float(p_value))
    return verdicts
