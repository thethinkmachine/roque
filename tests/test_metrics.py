import numpy as np
import pytest

from roque.metrics import bootstrap_mean_ci, classification_metrics, threshold_for_share


def test_threshold_extremes():
    x = np.array([0.1, 0.2, 0.8])
    assert np.isinf(threshold_for_share(x, 0))
    assert threshold_for_share(x, 1) == -np.inf


def test_classification_metrics():
    m = classification_metrics([0, 1, 0, 1], [0.1, 0.9, 0.2, 0.8])
    assert m["accuracy"] == 1.0
    assert m["brier"] < 0.05


def test_bootstrap_ci_brackets_the_mean():
    values = np.random.default_rng(0).normal(0.5, 0.1, size=200)
    mean, low, high = bootstrap_mean_ci(values)
    assert low <= mean <= high


def test_cluster_bootstrap_is_wider_when_rows_repeat_within_prompts():
    # 20 prompts, each contributing 10 identical rows. Row resampling treats 200 rows as
    # independent and understates uncertainty; cluster resampling should not.
    rng = np.random.default_rng(3)
    per_prompt = rng.normal(0.5, 0.2, size=20)
    values = np.repeat(per_prompt, 10)
    groups = np.repeat(np.arange(20), 10)
    _, row_low, row_high = bootstrap_mean_ci(values)
    _, cl_low, cl_high = bootstrap_mean_ci(values, groups=groups)
    assert (cl_high - cl_low) > (row_high - row_low)


def test_cluster_bootstrap_with_one_group_has_zero_width():
    values = np.array([0.2, 0.4, 0.6])
    mean, low, high = bootstrap_mean_ci(values, groups=["p", "p", "p"])
    assert low == pytest.approx(mean) and high == pytest.approx(mean)


def test_groups_must_match_values():
    with pytest.raises(ValueError, match="same length"):
        bootstrap_mean_ci([0.1, 0.2], groups=["a"])
