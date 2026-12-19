"""State replay matching and exact held-out intervals on synthetic data."""

from dataclasses import replace
from hashlib import sha256

import pytest

from sbv.heldout import clopper_pearson_upper, evaluate_heldout
from sbv.verdict import CalibrationError, Generation, Group, Pair, Server, Side, fit_calibration

PATTERN = ("complete", "save", "restore", "complete")
PROFILE = Server("cpu", {"flash_attn": "off", "threads": 2, "ubatch_size": 512})


def replay_pair(case: str, prompt: int, difference: float = 0.25, **settings: int) -> Pair:
    length = settings.get("n_predict", 8)
    left = Generation((prompt,), {"n_predict": length}, (23,), (-0.5,))
    right = replace(left, logprobs=(-0.5 - difference,))
    return Pair(
        Group("probe", "replay", ("probe-cfg", "probe-cfg")),
        case,
        PROFILE,
        PROFILE,
        Side(f"{case}:state", left),
        Side(f"{case}:replay", right),
        turn_index=settings.get("turn_index", 1),
        step_pattern=PATTERN,
    )


def state_samples(n_predict: int = 8) -> list[Pair]:
    pairs = []
    for i in range(80):
        name = f"fresh-{i}"
        sample = replay_pair(name, i, n_predict=n_predict)
        pairs.append(
            replace(sample, group=Group("reference", "replay", ("fixed-cfg", "fixed-cfg")))
        )
    return pairs


def test_state_calibration_ignores_case_and_configuration_ids() -> None:
    probe = replay_pair("original-prompt", 99)
    band = fit_calibration(probe, state_samples())
    assert band.delta == 0.25
    assert band.prompts == sum(
        sha256(p.case_id.encode()).digest()[0] & 0x10 == 0 for p in state_samples()
    )


@pytest.mark.parametrize(
    "mismatch",
    ["backend", "configuration", "step_pattern", "turn_index", "n_predict", "cross_config"],
)
def test_state_calibration_rejects_a_different_matching_set(mismatch: str) -> None:
    samples = state_samples(n_predict=16 if mismatch == "n_predict" else 8)
    if mismatch == "backend":
        server = replace(PROFILE, backend="cuda")
        samples = [replace(sample, server_a=server, server_b=server) for sample in samples]
    elif mismatch == "configuration":
        server = replace(PROFILE, settings={**PROFILE.settings, "threads": 8})
        samples = [replace(sample, server_a=server, server_b=server) for sample in samples]
    elif mismatch == "step_pattern":
        samples = [
            replace(sample, step_pattern=("complete", "save", "erase", "restore", "complete"))
            for sample in samples
        ]
    elif mismatch == "turn_index":
        samples = [replace(sample, turn_index=0) for sample in samples]
    elif mismatch == "cross_config":
        smaller = replace(PROFILE, settings={**PROFILE.settings, "ubatch_size": 64})
        samples = [
            replace(sample, group=replace(sample.group, kind="cross_config"), server_b=smaller)
            for sample in samples
        ]
    with pytest.raises(CalibrationError, match="no matching calibration pairs"):
        fit_calibration(replay_pair("original", 99), samples)


def test_heldout_replay_rates_are_fitted_per_turn() -> None:
    matching = [replace(sample, step_pattern=(*PATTERN, "complete")) for sample in state_samples()]
    second_turn = [
        replace(
            sample,
            turn_index=2,
            b=Side(sample.b.key, Generation((i,), {"n_predict": 8}, (23,), (-1.0,))),
        )
        for i, sample in enumerate(matching)
    ]
    sets, rates = evaluate_heldout([*matching, *second_turn])
    assert [item.calibration.delta for item in sets] == [0.25, 0.5]
    assert len(rates) == 2
    assert all(item.combined.false_positives == 0 for item in sets)


def test_zero_misses_need_at_least_59_observations_to_meet_five_percent() -> None:
    assert clopper_pearson_upper(0, 58) == pytest.approx(1 - 0.05 ** (1 / 58))
    assert clopper_pearson_upper(0, 58) > 0.05
    assert clopper_pearson_upper(0, 59) <= 0.05


def test_exact_upper_bound_inverts_the_one_sided_binomial_tail() -> None:
    upper = clopper_pearson_upper(1, 10)
    assert (1 - upper) ** 10 + 10 * upper * (1 - upper) ** 9 == pytest.approx(0.05)
    assert clopper_pearson_upper(10, 10) == 1.0
