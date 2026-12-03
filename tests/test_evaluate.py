import numpy as np

from retail_ltv.evaluate import bootstrap_diff, normalized_gini, pr_auc


def test_gini_perfect_and_reversed():
    a = np.array([0, 1, 5, 10, 50.0])
    assert np.isclose(normalized_gini(a, a), 1.0)
    assert normalized_gini(a, -a) < 0


def test_bootstrap_flags_clear_winner_and_tie():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 2000)
    good = y + rng.normal(0, 0.3, len(y))
    noise = rng.normal(0, 1, len(y))
    assert bootstrap_diff(pr_auc, y, good, noise, n=200)["verdict"] == "supported"
    assert bootstrap_diff(pr_auc, y, noise, good, n=200)["verdict"] == "baseline wins"
    assert bootstrap_diff(pr_auc, y, noise, noise, n=200)["verdict"] == "not supported (tie)"
