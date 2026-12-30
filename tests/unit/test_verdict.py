"""T4 verdicts and calibration on synthetic generations."""

from dataclasses import replace
from hashlib import sha256
from itertools import combinations, islice, product

import pytest

from sbv.tally import Tally
from sbv.verdict import (
    Calibration,
    CalibrationError,
    Generation,
    Group,
    Outcome,
    Pair,
    Server,
    Side,
    fit_calibration,
    judge_pair,
    judge_pairs,
)

CPU_A = Server("cpu", {"flash_attn": "off", "cache_type_k": "f16", "cache_type_v": "f16"})
CPU_B = Server("cpu", {**CPU_A.settings, "flash_attn": "on"})
GROUP = Group("P3", "cross_config", ("a", "b"))
BAND = Calibration(
    delta=0.25,
    delta_prompts=20,
    divergent_prompts=0,
    prompts=20,
    delta_mu=0.25,
    delta_mu_samples=20,
)
TOP_A = ((10, -0.5), (20, -0.75), (30, -1.0))
TOP_B = ((20, -0.5), (10, -0.625))
BASE = Generation((1, 2), {"n_predict": 3, "seed": 42}, (9, 10, 11), (-0.5, -0.5, -0.5))


def pair(case_id: str = "probe") -> Pair:
    generation = (
        BASE if case_id == "probe" else replace(BASE, prompt_tokens=tuple(case_id.encode()))
    )
    return Pair(
        GROUP,
        case_id,
        CPU_A,
        CPU_B,
        Side(f"a:{case_id}", generation),
        Side(f"b:{case_id}", generation),
    )


def same_tokens(pair_: Pair, difference: float) -> Pair:
    assert pair_.b.generation is not None
    result = replace(pair_.b.generation, logprobs=(-0.5 - difference, -0.5, -0.5))
    return replace(pair_, b=replace(pair_.b, generation=result))


def divergent(pair_: Pair, *, first: bool = False) -> Pair:
    assert pair_.a.generation is not None and pair_.b.generation is not None
    a = replace(pair_.a.generation, top_logprobs=(TOP_A, TOP_A))
    b = replace(
        pair_.b.generation,
        tokens=(20, 20, 33) if first else (9, 20, 33),
        top_logprobs=(TOP_B, TOP_B),
    )
    return replace(pair_, a=replace(pair_.a, generation=a), b=replace(pair_.b, generation=b))


def fitting_pairs(count: int) -> list[Pair]:
    # Bit 4 of the first byte is the parity bit of the first hexadecimal digit.
    fitting = (
        f"case-{i}" for i in range(count * 5) if not sha256(f"case-{i}".encode()).digest()[0] & 16
    )
    return [pair(case_id) for case_id in islice(fitting, count)]


@pytest.mark.parametrize("fault", ["record_error", "missing_side", "missing_evidence"])
def test_error_precedes_input_mismatch(fault: str) -> None:
    a = pair().a
    if fault == "record_error":
        a = replace(a, error="failed to complete")
    elif fault == "missing_side":
        a = replace(a, generation=None)
    else:
        a = replace(a, generation=replace(BASE, logprobs=(None, -0.5, -0.5)))
    b = replace(pair().b, generation=replace(BASE, prompt_tokens=(99,)))
    verdict = judge_pair(replace(pair(), a=a, b=b), BAND)
    assert (verdict.outcome, verdict.reason) == (Outcome.ERROR, fault)


@pytest.mark.parametrize(
    "generation",
    [
        replace(BASE, prompt_tokens=(3,)),
        replace(BASE, request={"n_predict": 4, "seed": 42}),
        replace(BASE, request={"n_predict": 3, "seed": 43}),
    ],
    ids=["prompt_tokens", "n_predict", "seed"],
)
def test_input_mismatch_precedes_unstable(generation: Generation) -> None:
    sample = pair()
    b = replace(sample.b, generation=generation, repeats=(replace(BASE, tokens=(1, 2, 3)),))
    verdict = judge_pair(replace(sample, b=b), BAND)
    assert verdict.outcome == Outcome.INPUT_MISMATCH
    assert verdict.reason in {"prompt_tokens", "request_parameters"}


@pytest.mark.parametrize(
    "repeat",
    [replace(BASE, tokens=(9, 10, 12)), replace(BASE, logprobs=(-0.5000000000000001, -0.5, -0.5))],
    ids=["token_id", "exact_chosen_logprob"],
)
def test_unstable_repeat(repeat: Generation) -> None:
    sample = pair()
    verdict = judge_pair(replace(sample, a=replace(sample.a, repeats=(repeat,))), BAND)
    assert (verdict.outcome, verdict.reason) == (Outcome.UNSTABLE, "repeat_disagrees")


def test_consistent_at_delta_ignores_cache_prompt_and_repeat_top_k() -> None:
    sample = same_tokens(pair(), 0.25)
    a = replace(
        sample.a,
        generation=replace(BASE, request={**BASE.request, "cache_prompt": True}),
        repeats=(replace(BASE, top_logprobs=(TOP_A,)),),
    )
    verdict = judge_pair(replace(sample, a=a), BAND)
    assert verdict.outcome == Outcome.CONSISTENT
    assert verdict.evidence.d == verdict.delta == 0.25
    assert verdict.evidence.t_star is None


def test_expected_at_margin_boundary_keeps_evidence() -> None:
    sample = divergent(pair())
    verdict = judge_pair(sample, BAND)
    assert verdict.outcome == Outcome.EXPECTED
    assert verdict.keys == (sample.a.key, sample.b.key)
    assert verdict.group == GROUP
    assert verdict.calibration_prompts == 20
    assert (verdict.delta_mu, verdict.delta_mu_samples, verdict.margin_uncalibrated) == (
        0.25,
        20,
        False,
    )
    evidence = verdict.evidence
    assert (evidence.t_star, evidence.token_a, evidence.token_b) == (1, 10, 20)
    assert (evidence.mu_a, evidence.mu_b) == (0.25, 0.125)
    assert (evidence.rank_b_in_a, evidence.rank_a_in_b, evidence.d) == (2, 2, 0.0)


def test_anomalous_margin_keeps_absent_cross_rank_null() -> None:
    sample = divergent(pair())
    b = replace(BASE, tokens=(9, 20, 33), top_logprobs=(None, ((20, -0.5), (30, -1.0))))
    verdict = judge_pair(replace(sample, b=replace(sample.b, generation=b)), BAND)
    assert verdict.outcome == Outcome.ANOMALOUS
    assert verdict.evidence.rank_a_in_b is None
    assert not verdict.logprob_only


def test_anomalous_prefix_at_in_band_divergence() -> None:
    sample = divergent(pair())
    b = replace(BASE, tokens=(9, 20, 33), logprobs=(-1.0, None, None), top_logprobs=(None, TOP_B))
    verdict = judge_pair(replace(sample, b=replace(sample.b, generation=b)), BAND)
    assert verdict.outcome == Outcome.ANOMALOUS
    assert verdict.evidence.d == 0.5
    assert not verdict.logprob_only


def test_anomalous_logprob_only() -> None:
    verdict = judge_pair(same_tokens(pair(), 0.5), BAND)
    assert verdict.outcome == Outcome.ANOMALOUS
    assert verdict.logprob_only


def test_unattributed_when_state_not_exercised() -> None:
    sample = same_tokens(pair(), 0.5)
    group = replace(GROUP, kind="replay", configs=("a", "a"))
    verdict = judge_pair(replace(sample, group=group, not_exercised=True), BAND)
    assert verdict.outcome == Outcome.UNATTRIBUTED
    assert verdict.logprob_only


def test_token_zero_uses_only_margin() -> None:
    sample = divergent(pair(), first=True)
    assert judge_pair(sample, replace(BAND, delta=0.125)).outcome == Outcome.EXPECTED
    verdict = judge_pair(sample, replace(BAND, delta=0.5, delta_mu=0.125))
    assert verdict.outcome == Outcome.ANOMALOUS
    assert verdict.evidence.t_star == 0
    assert verdict.evidence.d is None


@pytest.mark.parametrize("top", [None, TOP_A[:1], ((10, -0.5), (20, None))])
def test_missing_top_two_is_error(top: tuple[tuple[int, float | None], ...] | None) -> None:
    sample = divergent(pair())
    verdict = judge_pair(
        replace(sample, a=replace(sample.a, generation=replace(BASE, top_logprobs=(None, top)))),
        BAND,
    )
    assert (verdict.outcome, verdict.reason) == (Outcome.ERROR, "missing_evidence")
    assert verdict.evidence.t_star == 1


@pytest.mark.parametrize("missing", [None, float("-inf"), float("inf"), float("nan")])
def test_tally_and_verdict_require_the_same_top_two(missing: float | None) -> None:
    sample = divergent(pair(), first=True)
    top = ((9, -0.5), (20, missing), (30, -1.0))
    sample = replace(sample, a=replace(sample.a, generation=replace(BASE, top_logprobs=(top,))))
    turns = []
    for side in (sample.a, sample.b):
        assert side.generation is not None
        generation = side.generation
        candidates = generation.top_logprobs[0]
        assert candidates is not None
        turns.append(
            {
                "prompt_token_ids": generation.prompt_tokens,
                "generated_token_ids": generation.tokens,
                "top_logprobs": [[{"id": token, "logprob": value} for token, value in candidates]],
            }
        )
    a, b = turns
    assert "margin unknown vs 0.125" in next(Tally().compare("pair", a, b))
    verdict = judge_pair(sample, BAND)
    assert (verdict.evidence.mu_a, verdict.evidence.mu_b) == (None, 0.125)
    expected = (
        (Outcome.ERROR, "missing_evidence")
        if missing is None
        else (Outcome.ANOMALOUS, "non_finite")
    )
    assert (verdict.outcome, verdict.reason) == expected


def test_non_finite_chosen_logprob_in_prefix_is_anomalous_without_state_evidence() -> None:
    sample = pair()
    a = replace(sample.a, generation=replace(BASE, logprobs=(float("-inf"), -0.5, -0.5)))
    verdict = judge_pair(replace(sample, a=a, not_exercised=True), BAND)
    assert (verdict.outcome, verdict.reason) == (Outcome.ANOMALOUS, "non_finite")
    assert verdict.logprob_only and verdict.evidence.d is None


def test_non_finite_chosen_logprob_is_anomalous_before_early_eos() -> None:
    sample = pair()
    stopped = replace(BASE, tokens=(9,), logprobs=(float("nan"),), stopped_at_eos=True)
    sample = replace(sample, a=replace(sample.a, generation=stopped))

    verdict = judge_pair(sample, BAND)

    assert (verdict.outcome, verdict.reason) == (Outcome.ANOMALOUS, "non_finite")


def test_non_finite_chosen_logprob_used_in_repeat_is_anomalous() -> None:
    sample = divergent(pair(), first=True)
    assert sample.a.generation is not None
    repeat = replace(sample.a.generation, logprobs=(-0.5, float("nan"), -0.5))
    verdict = judge_pair(replace(sample, a=replace(sample.a, repeats=(repeat,))), BAND)
    assert (verdict.outcome, verdict.reason) == (Outcome.ANOMALOUS, "non_finite")


@pytest.mark.parametrize("have_top", [True, False], ids=["with_top", "without_top"])
def test_unequal_length_eos_at_planned_limit(have_top: bool) -> None:
    sample = divergent(pair())
    top = ((2, -0.5), (20, -0.625)) if have_top else None
    a = replace(BASE, tokens=(9,), logprobs=(-0.5,), eos_token_id=2, top_logprobs=(None, top))
    verdict = judge_pair(
        replace(sample, a=replace(sample.a, generation=a), planned_n_predict=1), BAND
    )
    assert (verdict.evidence.t_star, verdict.evidence.token_a, verdict.evidence.token_b) == (
        1,
        2,
        20,
    )
    assert verdict.outcome == (Outcome.EXPECTED if have_top else Outcome.ERROR)
    assert verdict.reason == (None if have_top else "missing_evidence")


def test_unequal_length_without_eos_evidence_is_error() -> None:
    sample = divergent(pair())
    a = replace(BASE, tokens=(9,), logprobs=(-0.5,), top_logprobs=(None, TOP_A))
    verdict = judge_pair(replace(sample, a=replace(sample.a, generation=a)), BAND)
    assert (verdict.outcome, verdict.reason) == (Outcome.ERROR, "missing_evidence")
    assert verdict.evidence.token_a is None


def test_calibration_matches_exact_changed_values_in_either_order() -> None:
    matching = [same_tokens(sample, 0.25) for sample in fitting_pairs(20)]
    matching[0] = replace(matching[0], server_a=CPU_B, server_b=CPU_A)
    poison = same_tokens(fitting_pairs(1)[0], 1.0)
    different_value = replace(CPU_B, settings={**CPU_B.settings, "flash_attn": "auto"})
    additional_field = replace(CPU_B, settings={**CPU_B.settings, "cache_type_k": "q8_0"})
    cuda_a, cuda_b = replace(CPU_A, backend="cuda"), replace(CPU_B, backend="cuda")
    mismatches = [
        replace(poison, server_b=different_value),
        replace(poison, server_b=additional_field),
        replace(poison, server_a=cuda_a, server_b=cuda_b),
    ]
    assert fit_calibration(pair(), [*matching, *mismatches]) == replace(
        BAND, delta_mu=None, delta_mu_samples=0
    )


def test_p4_calibration_keeps_each_batch_size_of_the_joint_diagonal() -> None:
    cache_types = ("f16", "q8_0")
    matrix = [
        Server(
            "cpu", {"flash_attn": "on", "cache_type_k": k, "cache_type_v": v, "ubatch_size": size}
        )
        for size, k, v in product((512, 64, 16), cache_types, cache_types)
    ]
    # At each batch size, the other diagonal has a larger gap. The wanted diagonal's
    # biggest gap comes from 512, so keeping only the last batch size also fails.
    shifts = [0.0, 2.0, 0.0, 0.75, 0.0, 2.0, 0.0, 0.5, 0.0, 2.0, 0.0, 0.25]
    probe = replace(pair(), server_a=matrix[0], server_b=matrix[3])
    samples = []
    for a, b in combinations(range(len(matrix)), 2):
        for prompt in fitting_pairs(20):
            samples.append(
                replace(
                    prompt,
                    group=replace(GROUP, configs=(str(a), str(b))),
                    server_a=matrix[a],
                    server_b=matrix[b],
                    a=replace(prompt.a, generation=same_tokens(prompt, shifts[a]).b.generation),
                    b=same_tokens(prompt, shifts[b]).b,
                )
            )
    assert fit_calibration(probe, samples).delta == 0.75
    assert fit_calibration(probe, reversed(samples)).delta == 0.75


def test_calibration_with_different_n_predict_has_no_match() -> None:
    samples = []
    for sample in fitting_pairs(20):
        assert sample.a.generation is not None
        generation = replace(sample.a.generation, request={**BASE.request, "n_predict": 64})
        samples.append(
            replace(
                sample,
                a=replace(sample.a, generation=generation),
                b=replace(sample.b, generation=generation),
            )
        )
    with pytest.raises(CalibrationError, match="no matching calibration pairs"):
        fit_calibration(pair(), samples)


def test_delta_is_fitting_only_maximum() -> None:
    samples = [same_tokens(sample, 0.25) for sample in fitting_pairs(100)]
    samples[-2] = same_tokens(samples[-2], 0.5)
    samples[-1] = same_tokens(samples[-1], 1.0)
    # SHA-256 of "b" begins with 3. The held-out outlier cannot raise the band.
    calibration = fit_calibration(pair(), [*samples, same_tokens(pair("b"), 2.0)])
    assert (calibration.delta, calibration.delta_prompts, calibration.r0) == (1.0, 100, 0.0)


def at_margin(sample: Pair, mu: float, *, first: bool = False) -> Pair:
    sample = divergent(sample, first=first)
    assert sample.a.generation is not None
    top = ((10, -0.5), (20, -0.5 - mu))
    a = replace(sample.a.generation, top_logprobs=(top, top))
    return replace(sample, a=replace(sample.a, generation=a))


@pytest.mark.parametrize("count, threshold", [(19, None), (20, 1.0), (100, 1.0)])
def test_delta_mu_uses_only_fitting_divergence_margins(count: int, threshold: float | None) -> None:
    prompts = fitting_pairs(count + 1)
    margins = [0.25] * (count - 2) + [0.75, 1.0]
    samples = [
        at_margin(p, mu, first=index == 0)
        for index, (p, mu) in enumerate(zip(prompts[:-1], margins, strict=True))
    ]
    samples.extend((prompts[-1], at_margin(pair("b"), 3.0)))  # "b" hashes to the held-out half.
    calibration = fit_calibration(pair(), samples)
    assert calibration.delta == 0.0
    assert (calibration.delta_mu, calibration.delta_mu_samples) == (threshold, count)


def test_both_bands_match_the_old_nearest_rank_below_100_values() -> None:
    values = [index / 128 for index in range(32, 131)]
    samples = [
        at_margin(same_tokens(sample, value), value)
        for sample, value in zip(fitting_pairs(99), values, strict=True)
    ]
    for count in range(20, 100):
        calibration = fit_calibration(pair(), samples[:count])
        previous_rank = (99 * count + 99) // 100
        previous_band = sorted(values[:count])[previous_rank - 1]
        assert (calibration.delta, calibration.delta_mu) == (previous_band, previous_band)


@pytest.mark.parametrize("side", ["a", "b"])
def test_eos_uses_planned_length_and_accepts_eos_at_the_limit(side: str) -> None:
    sample = pair()
    original = sample.a if side == "a" else sample.b
    stopped = replace(original, generation=replace(BASE, stopped_at_eos=True))
    sample = replace(sample, a=stopped) if side == "a" else replace(sample, b=stopped)
    early = judge_pair(replace(sample, planned_n_predict=4), BAND)
    assert (early.outcome, early.reason) == (Outcome.ERROR, "early_eos")
    assert judge_pair(replace(sample, planned_n_predict=3), BAND).outcome == Outcome.CONSISTENT


def test_delta_mu_counts_each_exact_contrast_for_a_prompt_once() -> None:
    prompts = fitting_pairs(20)
    samples = [
        replace(
            at_margin(prompt, 0.5) if index < 10 else prompt,
            group=replace(GROUP, configs=(f"a-{size}", f"b-{size}")),
            server_a=replace(CPU_A, settings={**CPU_A.settings, "ubatch_size": size}),
            server_b=replace(CPU_B, settings={**CPU_B.settings, "ubatch_size": size}),
        )
        for size in (512, 64)
        for index, prompt in enumerate(prompts)
    ]
    result = fit_calibration(pair(), [*samples, samples[0]])
    assert (result.delta_mu, result.delta_mu_samples, result.divergent_prompts) == (0.5, 20, 10)


def test_margin_uncalibrated_still_uses_prefix_band_and_rate() -> None:
    band = replace(BAND, delta_mu=None, delta_mu_samples=19)
    samples = [at_margin(pair("a"), 1.0, first=True), at_margin(pair("b"), 1.0)]
    verdict = judge_pair(samples[0], band)
    assert verdict.outcome == Outcome.EXPECTED
    assert (verdict.delta_mu, verdict.delta_mu_samples, verdict.margin_uncalibrated) == (
        None,
        19,
        True,
    )
    assert [result.reason for result in judge_pairs(samples, {GROUP: band})] == ["rate", "rate"]
    assert samples[1].b.generation is not None
    shifted = replace(samples[1].b.generation, logprobs=(-1.0, -0.5, -0.5))
    assert (
        judge_pair(replace(samples[1], b=replace(samples[1].b, generation=shifted)), band).outcome
        == Outcome.ANOMALOUS
    )


def test_token_zero_calibration_contributes_to_rate_only() -> None:
    samples = fitting_pairs(100)
    samples[-2] = same_tokens(samples[-2], 1.0)
    samples[-1] = divergent(samples[-1], first=True)
    calibration = fit_calibration(pair(), samples)
    assert (calibration.delta, calibration.delta_prompts, calibration.r0) == (1.0, 99, 0.01)


def test_model_pools_ubatch_contrasts_per_prompt_with_no_repeat_weight() -> None:
    servers = [Server("cpu", {**CPU_A.settings, "ubatch_size": size}) for size in (512, 64, 16)]
    probe = replace(
        pair(), group=replace(GROUP, kind="model"), server_a=servers[0], server_b=servers[0]
    )
    rows = [replace(item, server_a=servers[0], server_b=servers[1]) for item in fitting_pairs(99)]
    # Keep both contrasts for one prompt while rejecting outliers from other server profiles.
    other_group = replace(GROUP, configs=("a", "c"))
    other = replace(rows[0], group=other_group, server_b=servers[2])
    outlier = same_tokens(other, 1.0)
    second_outlier = same_tokens(replace(rows[1], group=other_group, server_b=servers[2]), 0.5)
    first_divergent = divergent(rows[0], first=True)
    second_divergent = divergent(
        replace(
            rows[0],
            group=replace(GROUP, configs=("b", "c")),
            server_a=servers[1],
            server_b=servers[2],
        ),
        first=True,
    )
    wrong_fa = [
        replace(server, settings={**server.settings, "flash_attn": "on"}) for server in servers
    ]
    wrong = replace(same_tokens(rows[1], 2.0), server_a=wrong_fa[0], server_b=wrong_fa[1])
    calibration = fit_calibration(
        probe,
        [*rows[1:], first_divergent, second_divergent, outlier, second_outlier, outlier, wrong],
    )
    assert (calibration.prompts, calibration.divergent_prompts, calibration.delta_prompts) == (
        99,
        1,
        99,
    )
    assert calibration.delta == 1.0


def test_model_calibration_uses_ubatch_contrasts_of_the_same_configuration() -> None:
    left = Server("cpu", {**CPU_A.settings, "threads": 2, "ubatch_size": 512})
    right = replace(left, settings={**left.settings, "ubatch_size": 64})
    probe = replace(pair(), group=replace(GROUP, kind="model"), server_a=left, server_b=left)
    good = [replace(item, server_a=left, server_b=right) for item in fitting_pairs(20)]
    wrong = same_tokens(good[0], 2.0)
    wrong = replace(
        wrong,
        server_a=replace(left, settings={**left.settings, "threads": 4}),
        server_b=replace(right, settings={**right.settings, "threads": 4}),
    )
    assert fit_calibration(probe, [*good, wrong]).delta == 0.0


def test_calibration_lists_invalid_samples_without_using_them() -> None:
    samples = fitting_pairs(23)
    a, b, c = samples[-3:]
    invalid = [
        replace(a, a=replace(a.a, generation=None)),
        replace(b, b=replace(b.b, generation=replace(BASE, prompt_tokens=(99,)))),
        replace(c, a=replace(c.a, repeats=(replace(BASE, tokens=(3, 4, 5)),))),
    ]
    calibration = fit_calibration(pair(), [*samples[:20], *invalid])
    assert calibration.prompts == calibration.delta_prompts == 20
    assert [(item.keys, item.outcome, item.reason) for item in calibration.excluded] == [
        ((a.a.key, a.b.key), Outcome.ERROR, "missing_side"),
        ((b.a.key, b.b.key), Outcome.INPUT_MISMATCH, "prompt_tokens"),
        ((c.a.key, c.b.key), Outcome.UNSTABLE, "repeat_disagrees"),
    ]


def test_empty_calibration_fails() -> None:
    with pytest.raises(CalibrationError, match="no matching"):
        fit_calibration(pair(), [])


def test_calibration_requires_twenty_eligible_fitting_prompts() -> None:
    samples = fitting_pairs(20)
    invalid = replace(samples[-1], a=replace(samples[-1].a, generation=None))
    with pytest.raises(CalibrationError, match="19 distinct prompts") as raised:
        fit_calibration(pair(), [*samples[:-1], invalid])
    assert raised.value.excluded[0].keys == (invalid.a.key, invalid.b.key)
    assert raised.value.excluded[0].reason == "missing_side"


def test_calibration_does_not_count_the_same_prompt_under_two_case_ids() -> None:
    samples = fitting_pairs(20)
    duplicate = replace(samples[0], case_id=samples[-1].case_id)
    with pytest.raises(CalibrationError, match="19 distinct prompts"):
        fit_calibration(pair(), [*samples[:-1], duplicate])


def test_calibration_with_only_token_zero_divergences_has_no_delta() -> None:
    with pytest.raises(CalibrationError, match="no shared-prefix differences"):
        fit_calibration(pair(), [divergent(sample, first=True) for sample in fitting_pairs(20)])


def test_rate_counts_prompts_once_and_counts_any_eligible_divergence() -> None:
    sample = pair("same-prompt")
    repeat = divergent(replace(sample, case_id="same-prompt-under-another-case"))
    invalid = replace(divergent(pair("another")), b=Side("missing"))
    verdicts = judge_pairs([sample, *[repeat] * 10, invalid], {GROUP: BAND})
    assert all(item.p_value == pytest.approx(1 / 21) for item in verdicts)
    assert verdicts[0].outcome == Outcome.CONSISTENT
    assert all(item.outcome == Outcome.EXPECTED for item in verdicts[1:-1])


def test_fisher_uses_right_tail_with_nonzero_calibration_rate() -> None:
    samples = [divergent(pair("different")), replace(pair("same"), case_id="different")]
    results = judge_pairs(samples, {GROUP: replace(BAND, divergent_prompts=1)})
    # From 22 prompts with 2 divergences, at least one of the 2 draws diverges.
    assert results[0].p_value == pytest.approx((2 * 20 + 1) / 231)


def test_rate_upgrade_bonferroni_counts_only_groups_with_eligible_prompts() -> None:
    probe = [divergent(pair("one")), divergent(pair("two"))]
    eligible = replace(GROUP, probe="eligible")
    ineligible = replace(GROUP, probe="ineligible")
    second = replace(pair(), group=eligible)
    error = replace(pair(), group=ineligible, b=Side("missing"))
    verdicts = judge_pairs([*probe, second, error], {GROUP: BAND, eligible: BAND, ineligible: BAND})
    assert [(item.outcome, item.reason) for item in verdicts[:2]] == [
        (Outcome.ANOMALOUS, "rate")
    ] * 2
    assert verdicts[0].p_value == pytest.approx(1 / 231)
    assert verdicts[2].p_value == 1.0
    assert verdicts[3].p_value is None
    third = replace(eligible, probe="third")
    corrected = judge_pairs(
        [*probe, second, replace(second, group=third)], {GROUP: BAND, eligible: BAND, third: BAND}
    )
    assert [item.outcome for item in corrected[:2]] == [Outcome.EXPECTED] * 2
