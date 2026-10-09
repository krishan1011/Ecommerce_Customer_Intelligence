import numpy as np
import pytest

from src.uplift import qini_coefficient, simulated_outcomes, two_proportion_sample_size


def test_two_proportion_power_known_textbook_value():
    assert two_proportion_sample_size(0.10, 0.15) == 686


def test_scipy_power_formula_matches_statsmodels():
    statsmodels = pytest.importorskip("statsmodels.stats.power")
    from statsmodels.stats.proportion import proportion_effectsize

    expected = statsmodels.NormalIndPower().solve_power(
        effect_size=proportion_effectsize(0.10, 0.15), alpha=0.05, power=0.8, ratio=1
    )
    actual = two_proportion_sample_size(0.10, 0.15)
    assert abs(actual - expected) / expected < 0.02


def test_simulated_outcomes_are_reproducible_and_flagged():
    p = np.full(1000, 0.01)
    t = np.arange(1000) % 2 == 0
    eligible = np.arange(1000) % 3 == 0
    one = simulated_outcomes(p, t, eligible, 0.5, seed=3)
    repeated = simulated_outcomes(p, t, eligible, 0.5, seed=3)
    assert all(np.array_equal(one[key], repeated[key]) for key in one)
    other = simulated_outcomes(p, t, eligible, 0.5, seed=4)
    assert not np.array_equal(one["SIMULATED_outcome"], other["SIMULATED_outcome"])
    assert all("SIMULATED" in name for name in one)


def test_oracle_qini_exceeds_random_on_synthetic_strong_effect():
    rng = np.random.default_rng(22)
    n = 5000
    treatment = rng.binomial(1, 0.5, n)
    eligible = rng.random(n) < 0.25
    tau = eligible.astype(float) * 0.6
    y = rng.binomial(1, 0.05 + treatment * tau)
    oracle = qini_coefficient(y, treatment, tau)
    random = qini_coefficient(y, treatment, rng.random(n))
    assert oracle > random
