"""Confidence curves (uqbench.figures)."""

import numpy as np
import pandas as pd
import pytest

from uqbench.figures import CUTOFFS, confidence_curve, mean_and_interval, method_outputs


def test_curve_starts_at_the_rmse_of_all_molecules_and_falls_for_a_perfect_ranking():
    generator = np.random.default_rng(0)
    y = generator.normal(size=500)
    prediction = y + generator.normal(size=500)
    curve = confidence_curve(y, prediction, np.abs(prediction - y))
    assert len(curve) == len(CUTOFFS)
    assert curve[0] == pytest.approx(np.sqrt(((prediction - y) ** 2).mean()))
    assert (np.diff(curve) <= 0).all()


def test_cutoff_removes_that_fraction_of_the_most_uncertain_molecules():
    y = np.zeros(100)
    prediction = np.arange(1.0, 101.0)  # error grows with the index
    curve = confidence_curve(y, prediction, np.arange(100.0))
    half = np.sqrt((np.arange(1.0, 51.0) ** 2).mean())  # cutoff 0.5 keeps the 50 most certain (nearest quantile)
    assert curve[25] == pytest.approx(half, rel=0.05)


def test_infinite_uncertainty_is_removed_first_and_nan_is_refused():
    y = np.zeros(4)
    prediction = np.array([1.0, 1.0, 1.0, 10.0])
    curve = confidence_curve(y, prediction, np.array([1.0, 2.0, 3.0, np.inf]))
    assert curve[0] > 5 and curve[-1] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        confidence_curve(y, prediction, np.array([1.0, 2.0, np.nan, 3.0]))


def test_quantile_method_uses_midpoint_and_width():
    table = pd.DataFrame({"quantile_0.3173_lower": [1.0, 2.0], "quantile_0.3173_upper": [3.0, 8.0]})
    prediction, uncertainty = method_outputs(table, "quantile", 0.3173)
    assert prediction.tolist() == [2.0, 5.0] and uncertainty.tolist() == [2.0, 6.0]


def test_interval_is_students_t_over_the_repeats():
    curves = pd.DataFrame({"method": "MVE", "cutoff": 0.0, "repeat": range(5), "rmse": [1.0, 2.0, 3.0, 4.0, 5.0]})
    summary = mean_and_interval(curves).iloc[0]
    assert summary["mean"] == 3.0
    assert summary["half_width"] == pytest.approx(2.7764 * np.std([1, 2, 3, 4, 5], ddof=1) / np.sqrt(5), rel=1e-4)
