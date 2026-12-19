"""Score the held-out half of each calibration matching set."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction

from sbv.verdict import (
    ELIGIBLE_OUTCOMES,
    Calibration,
    CalibrationError,
    CalibrationKey,
    Group,
    Pair,
    Verdict,
    above_band,
    calibration_sample_key,
    fit_calibration,
    heldout_matching_key,
    is_fitting_prompt,
    judge_pair,
    rate_tests,
)


@dataclass(frozen=True)
class BandCounts:
    false_positives: int
    total: int


@dataclass(frozen=True)
class HeldoutSet:
    key: CalibrationKey
    group: Group
    calibration: Calibration
    prefix: BandCounts
    margin: BandCounts
    combined: BandCounts
    excluded: int


def _count_band(values: Iterable[float | None], limit: float | None) -> BandCounts:
    applicable = [value for value in values if value is not None and limit is not None]
    return BandCounts(sum(above_band(value, limit) for value in applicable), len(applicable))


def _score_set(
    key: CalibrationKey,
    group: Group,
    calibration: Calibration,
    verdicts: Sequence[Verdict],
    excluded: int,
) -> HeldoutSet:
    evidence = [verdict.evidence for verdict in verdicts]
    prefix = _count_band((item.d for item in evidence), calibration.delta)
    margin = _count_band((item.mu for item in evidence), calibration.delta_mu)
    flagged = sum(
        above_band(item.d, calibration.delta) or above_band(item.mu, calibration.delta_mu)
        for item in evidence
    )
    return HeldoutSet(
        key, group, calibration, prefix, margin, BandCounts(flagged, len(evidence)), excluded
    )


def _evaluate_set(
    key: CalibrationKey, samples: Sequence[Pair]
) -> tuple[HeldoutSet, list[Pair], list[Verdict]]:
    representative = samples[0]
    group = Group("held-out", key.kind, representative.group.configs, key.n_predict)
    band = fit_calibration(replace(representative, group=group), samples)
    eligible_pairs = []
    eligible_verdicts = []
    seen: set[tuple[tuple[int, ...], frozenset[str]]] = set()
    excluded = 0
    for sample in samples:
        if is_fitting_prompt(sample.case_id):
            continue
        pair = replace(sample, group=group)
        verdict = judge_pair(pair, band)
        if verdict.outcome not in ELIGIBLE_OUTCOMES:
            excluded += 1
            continue
        # Keep the original sample's exact configuration pair when removing repeats.
        identity = calibration_sample_key(sample)
        if identity not in seen:
            seen.add(identity)
            eligible_pairs.append(pair)
            eligible_verdicts.append(verdict)
    return (
        _score_set(key, group, band, eligible_verdicts, excluded),
        eligible_pairs,
        eligible_verdicts,
    )


def evaluate_heldout(samples: Iterable[Pair]) -> tuple[list[HeldoutSet], dict[Group, Fraction]]:
    """Use the same fitting and Fisher tests as probe verdicts on the held-out half."""
    grouped: dict[CalibrationKey, list[Pair]] = {}
    for sample in samples:
        key = heldout_matching_key(sample)
        if key is None:
            raise CalibrationError(
                f"{sample.keys}, turn {sample.turn_index}: no held-out matching set"
            )
        grouped.setdefault(key, []).append(sample)
    if not grouped:
        raise CalibrationError("no configuration pairs for held-out calibration")

    sets = []
    heldout_pairs: list[Pair] = []
    heldout_verdicts: list[Verdict] = []
    for key, matching in grouped.items():
        score, pairs, verdicts = _evaluate_set(key, matching)
        sets.append(score)
        heldout_pairs.extend(pairs)
        heldout_verdicts.extend(verdicts)
    return sets, rate_tests(
        heldout_pairs, heldout_verdicts, {item.group: item.calibration for item in sets}
    )
