"""Figures of the manuscript (uqbench.figures)."""

import numpy as np
import pandas as pd
import pytest

from uqbench import figures
from uqbench.figures import BENCHMARK, COLORS, CUTOFFS, FIGURES, LEVELS


def test_curve_starts_at_the_rmse_of_all_molecules_and_falls_for_a_perfect_ranking():
    generator = np.random.default_rng(0)
    y = generator.normal(size=500)
    prediction = y + generator.normal(size=500)
    curve = figures.confidence_curve(y, prediction, np.abs(prediction - y))
    assert len(curve) == len(CUTOFFS)
    assert curve[0] == pytest.approx(np.sqrt(((prediction - y) ** 2).mean()))
    assert (np.diff(curve) <= 0).all()


def test_curve_is_the_one_of_the_original_notebook():
    generator = np.random.default_rng(1)
    y, prediction = generator.normal(size=(2, 333))
    uncertainty = np.round(generator.random(333), 2)  # with ties
    expected = []
    for cutoff in CUTOFFS:
        kept = uncertainty <= np.quantile(uncertainty, 1 - cutoff, method="nearest")
        expected.append(np.sqrt(((prediction - y)[kept] ** 2).mean()))
    assert figures.confidence_curve(y, prediction, uncertainty) == pytest.approx(np.array(expected))


def test_infinite_uncertainty_is_removed_first_and_nan_is_refused():
    y = np.zeros(4)
    prediction = np.array([1.0, 1.0, 1.0, 10.0])
    curve = figures.confidence_curve(y, prediction, np.array([1.0, 2.0, 3.0, np.inf]))
    assert curve[0] > 5 and curve[-1] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        figures.confidence_curve(y, prediction, np.array([1.0, 2.0, np.nan, 3.0]))


def test_calibration_curve_of_a_calibrated_normal_model_is_the_diagonal():
    generator = np.random.default_rng(2)
    sigma = generator.uniform(0.5, 2.0, size=20000)
    y = generator.normal(scale=sigma)
    curve = figures.calibration_curve(y, np.zeros_like(y), sigma**2)
    assert curve[0] == 0 and curve[-1] == 1
    assert np.abs(curve - LEVELS).max() < 0.02


def test_quantile_outputs_use_the_midpoint_and_the_calibrated_half_width():
    y = np.array([2.0, 5.0, 2.0, 5.0, 9.0])
    table = pd.DataFrame({"y": y, "quantile_0.5_lower": [1.0, 2.0, 1.0, 2.0, 0.0], "quantile_0.5_upper": [3.0, 8.0, 3.0, 4.0, 4.0]})
    calibration = np.array([False, False, True, True, True])
    outputs = figures.quantile_outputs(table, calibration, 0.5)
    z = figures.normal_quantile(0.5)
    assert outputs["QR"][0].tolist() == [2.0, 5.0, 2.0, 3.0, 2.0]
    assert outputs["QR"][1][:2] == pytest.approx([(1 / z) ** 2, (3 / z) ** 2])
    # Calibration scores -1, 1 and 5: the ceil(4 x 0.5) = 2nd smallest is 1.
    assert outputs["CQR"][1][:2] == pytest.approx([(2 / z) ** 2, (4 / z) ** 2])


def test_interval_is_students_t_over_the_repeats():
    mean, half_width = figures.mean_and_interval(np.array([[1.0], [2.0], [3.0], [4.0], [5.0]]))
    assert mean[0] == 3.0
    assert half_width[0] == pytest.approx(2.7764 * np.std([1, 2, 3, 4, 5], ddof=1) / np.sqrt(5), rel=1e-4)
    low, high = figures.interval_ends([1.0, 2.0, 3.0, 4.0, 5.0])
    assert (low + high) / 2 == pytest.approx(3.0) and high - low == pytest.approx(2 * half_width[0])


def test_colors_follow_the_order_of_the_original_figures():
    assert BENCHMARK == ("Dropout", "Ensemble", "MVE", "Evidential", "CQR", "QR")
    assert [COLORS[label] for label in BENCHMARK] == ["C0", "C1", "C2", "C3", "C4", "C5"]


def test_every_figure_names_known_datasets(tmp_path):
    from pathlib import Path

    from uqbench.config import load_config

    datasets = load_config(Path(__file__).parents[1])["datasets"]
    for name in FIGURES:
        assert set(figures.figure_datasets(name)) <= set(datasets), name


def test_bars_average_draws_and_normalize_rmse(tmp_path):
    rows = []
    for _, dataset, _ in figures.BAR_GROUPS["2"]:
        for method, kind, rmse in [("dropout", "raw", 1.0), ("ensemble", "raw", 1.0), ("mve", "raw", 1.0), ("evidential", "raw", 1.0), ("quantile", "conformal", 6.0), ("quantile", "raw", 9.0)]:
            for repeat in range(2):
                for draw in range(2):
                    rows.append({"dataset": dataset, "target": "y", "repeat": repeat, "protocol": "exchangeable", "draw": draw, "method": method, "calibration": kind, "rmse": rmse + draw})
    (tmp_path / figures.results_dir("cluster")).mkdir(parents=True)
    pd.DataFrame(rows).to_csv(tmp_path / figures.results_dir("cluster") / "metrics_sigma.csv", index=False)
    values = figures.bar_values(tmp_path, "rmse", "2", "cluster")
    assert set(values["method"]) == {"Dropout", "Ensemble", "MVE", "Evidential", "CQR"}  # no QR in this chart
    hlm = values[values["label"] == "HLM"]
    assert len(hlm) == 10  # 5 methods x 2 repeats, draws averaged
    assert hlm["values"].mean() == pytest.approx(1.0)
    assert hlm.loc[hlm["method"] == "CQR", "values"].iloc[0] == pytest.approx(6.5 / 2.5)


def test_coverage_is_averaged_over_draws_per_level(tmp_path):
    rows = []
    for _, dataset, _ in figures.GROUPS["tdc"]:
        alphas = [0.5, 0.1] if dataset == "ppbr" else [0.5]  # datasets differ in their levels
        for method, kind in figures.COVERAGE_METHODS.values():
            for alpha in alphas:
                for repeat in range(2):
                    for draw in range(2):
                        rows.append({"dataset": dataset, "target": "y", "repeat": repeat, "protocol": "exchangeable", "draw": draw, "method": method, "calibration": kind, "alpha": alpha, "coverage": 0.4 + 0.2 * draw})
                        rows.append(rows[-1] | {"protocol": "shift", "coverage": 0.0})
    (tmp_path / figures.results_dir("random")).mkdir(parents=True)
    pd.DataFrame(rows).to_csv(tmp_path / figures.results_dir("random") / "metrics_interval.csv", index=False)
    values = figures.coverage_values(tmp_path, "tdc", "random")
    assert set(values["method"]) == {"QR"}
    assert values["coverage"].tolist() == pytest.approx([0.5] * len(values))  # draws averaged, shift left out
    ppbr = values[(values["panel"] == "PPBR") & (values["method"] == "QR")]
    assert sorted(ppbr["nominal"].unique()) == pytest.approx([0.5, 0.9])
    assert figures.metric_table("coverage_tdc") == "interval" and figures.metric_table("auce_1") == "sigma"
    assert figures.metric_table("cal_tdc") is None
    assert figures.reads_predictions("coverage_tdc") and figures.reads_predictions("cal_tdc")
    assert not figures.reads_predictions("auce_1")
