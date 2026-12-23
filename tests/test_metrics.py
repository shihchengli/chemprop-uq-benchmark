import math

import numpy as np
import pandas as pd
import pytest

from uqbench.metrics import (
    conformal_quantile,
    confidence_curve_area,
    draws,
    evaluate_draw,
    interval_metrics,
    interval_sigma,
    normal_quantile,
    sigma_metrics,
    summarize,
)


def test_normal_quantile():
    assert normal_quantile(0.6827) == pytest.approx(1.0, abs=1e-4)
    assert normal_quantile(0.95) == pytest.approx(1.95996, abs=1e-5)


def test_conformal_quantile_is_the_finite_sample_one():
    scores = np.arange(1.0, 10.0)  # 9 scores
    assert conformal_quantile(scores, 0.5) == 5.0  # ceil(10 * 0.5) = 5th smallest
    assert conformal_quantile(scores, 0.1) == 9.0  # ceil(10 * 0.9) = 9th smallest
    assert conformal_quantile(scores, 0.05) == math.inf  # needs the 10th of 9
    assert conformal_quantile(np.array([1.0, np.nan, 2.0]), 0.5) == 2.0  # not a number counts as infinite


def test_interval_metrics():
    y = np.array([0.0, 1.0, 5.0, -2.0])
    result = interval_metrics(y, np.array([-1.0, 0.0, 0.0, 0.0]), np.array([1.0, 2.0, 2.0, 2.0]), alpha=0.1)
    assert result["coverage"] == 0.5
    assert result["mean_width"] == 2.0 and result["median_width"] == 2.0
    assert result["interval_score"] == pytest.approx(2.0 + 20 * (3.0 + 2.0) / 4)


def test_sigma_metrics_of_a_calibrated_normal_model():
    generator = np.random.default_rng(0)
    sigma = generator.uniform(0.5, 2.0, 20000)
    y = generator.normal(0.0, sigma)
    result = sigma_metrics(y, np.zeros_like(y), sigma, ence_bins=50)
    assert result["miscalibration_area"] < 0.01 and result["ence"] < 0.1
    assert result["nll"] == pytest.approx(np.mean(np.log(2 * np.pi * sigma**2) / 2 + y**2 / (2 * sigma**2)))
    assert result["spearman"] > 0.2 and result["confidence_curve_area"] > 0
    overconfident = sigma_metrics(y, np.zeros_like(y), sigma / 3, ence_bins=50)
    assert overconfident["miscalibration_area"] > 0.2
    assert overconfident["rmse"] == result["rmse"]


def test_confidence_curve_of_a_perfect_ranking_has_no_area():
    error = np.linspace(0.0, 1.0, 101)
    assert sigma_metrics(error, np.zeros(101), error + 1e-9, ence_bins=10)["confidence_curve_area"] == pytest.approx(0)


def predictions(n=4000, seed=1, alphas=(0.3173, 0.1)):
    """Make model outputs for normal data whose models are all three times too confident."""
    generator = np.random.default_rng(seed)
    sigma = generator.uniform(0.5, 2.0, n)
    table = pd.DataFrame(
        {
            "id": [f"m{index // 2}" for index in range(n)],  # every molecule has two rows
            "subset": np.repeat([0, 1], n // 2),
            "y": generator.normal(0.0, sigma),
        }
    )
    for index in range(5):
        table[f"ensemble_{index}"] = generator.normal(0.0, sigma / 3)
    for method in ("dropout", "mve"):
        table[f"{method}_mean"] = 0.0
        table[f"{method}_var"] = (sigma / 3) ** 2
    table["evidential_mean"], table["evidential_v"] = 0.0, 1.0
    table["evidential_alpha"], table["evidential_beta"] = 2.0, (sigma / 3) ** 2 / 2  # total variance (sigma / 3)**2
    for alpha in alphas:
        table[f"quantile_{alpha}_lower"] = -normal_quantile(1 - alpha) * sigma / 3
        table[f"quantile_{alpha}_upper"] = normal_quantile(1 - alpha) * sigma / 3
    return table


def test_draws_move_whole_molecules_and_are_reproducible():
    table = predictions(400)
    exchangeable = list(draws(table, "exchangeable", 3, "example/repeat_0"))
    assert [draw for draw, _, _ in exchangeable] == [0, 1, 2]
    for _, calibration, test in exchangeable:
        assert not set(table["id"][calibration]) & set(table["id"][test])
        assert calibration.sum() == test.sum() == 200
    assert not np.array_equal(exchangeable[0][1], exchangeable[1][1])
    again = list(draws(table, "exchangeable", 3, "example/repeat_0"))
    assert all(np.array_equal(first[1], second[1]) for first, second in zip(exchangeable, again))
    shift = list(draws(table, "shift", 3, "example/repeat_0"))
    assert len(shift) == 2
    assert set(table["subset"][shift[0][1]]) == {0} and set(table["subset"][shift[0][2]]) == {1}
    assert np.array_equal(shift[1][1], shift[0][2])


def test_calibration_repairs_overconfident_models():
    table = predictions()
    _, calibration, test = next(draws(table, "exchangeable", 1, "example/repeat_0"))
    sigma_rows, interval_rows = evaluate_draw(table, calibration, test, [0.3173, 0.1], 0.3173, 50)
    sigma = pd.DataFrame(sigma_rows).set_index(["method", "calibration"])
    interval = pd.DataFrame(interval_rows).set_index(["method", "calibration", "alpha"])
    assert len(sigma) == 4 * 3 + 2 and len(interval) == 2 * len(sigma)
    for method in ("dropout", "mve", "evidential", "quantile"):
        assert interval.loc[(method, "raw", 0.1), "coverage"] < 0.5  # three times too narrow
        assert interval.loc[(method, "conformal", 0.1), "coverage"] == pytest.approx(0.9, abs=0.03)
        assert interval.loc[(method, "conformal", 0.3173), "coverage"] == pytest.approx(0.6827, abs=0.04)
        assert sigma.loc[(method, "raw"), "miscalibration_area"] > 0.2
        assert sigma.loc[(method, "conformal"), "miscalibration_area"] < 0.03
    for method in ("dropout", "mve", "evidential"):
        assert interval.loc[(method, "scaled", 0.1), "coverage"] == pytest.approx(0.9, abs=0.03)
        assert sigma.loc[(method, "scaled"), "sharpness"] == pytest.approx(3 * sigma.loc[(method, "raw"), "sharpness"], rel=0.1)
    assert sigma.loc[("mve", "raw"), "rmse"] == sigma.loc[("mve", "scaled"), "rmse"]  # the predictions are not changed


def test_summary_averages_draws_before_repeats():
    table = pd.DataFrame(
        {
            "dataset": "a", "target": "t", "repeat": [0, 0, 1], "protocol": "shift", "draw": [0, 1, 0],
            "method": "mve", "calibration": "raw", "n_test": 5, "rmse": [1.0, 3.0, 4.0],
        }
    )  # fmt: skip
    keys = ["dataset", "target", "repeat", "protocol", "draw", "method", "calibration"]
    (row,) = summarize(table, keys).itertuples()
    assert row.repeats == 2 and row.rmse_mean == 3.0 and row.rmse_std == pytest.approx(2**0.5)  # the sample standard deviation (n - 1) of 2.0 and 4.0


def test_tables_are_assembled_from_the_files_of_the_repeats(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from uqbench import metrics

    folds = [SimpleNamespace(dataset=dataset, repeat=repeat) for dataset in ("b", "a") for repeat in (0, 1)]
    monkeypatch.setattr(metrics, "manifest_folds", lambda root, scheme: [(fold.dataset, fold.repeat) for fold in folds])
    reports = tmp_path / metrics.scheme_reports_dir("cluster")
    for fold in folds[:3]:  # the last repeat has not been evaluated
        for name, extra in (("sigma", ""), ("interval", ",alpha")):
            path = metrics.fold_file(tmp_path, fold.dataset, fold.repeat, name)
            path.parent.mkdir(parents=True, exist_ok=True)
            keys = f"{fold.dataset},y,{fold.repeat},shift,0,mve,raw"
            path.write_text(f"dataset,target,repeat,protocol,draw,method,calibration{extra},rmse\n{keys}{extra and ',0.1'},{fold.repeat + 1}\n")
    metrics.write_tables(tmp_path)
    table = pd.read_csv(tmp_path / metrics.results_dir("cluster") / "metrics_sigma.csv")
    assert list(zip(table["dataset"], table["repeat"])) == [("b", 0), ("b", 1), ("a", 0)]
    summary = pd.read_csv(reports / "metrics_sigma_summary.csv")
    assert summary["rmse_mean"].tolist() == [1.5, 1.0] and summary["repeats"].tolist() == [2, 1]
    assert len(pd.read_csv(reports / "metrics_interval_summary.csv")) == 2


def test_quantile_levels_are_read_from_the_prediction_columns():
    from uqbench.metrics import quantile_levels

    columns = ["id", "y", "quantile_0.3173_lower", "quantile_0.3173_upper", "quantile_0.05_lower", "quantile_0.05_upper", "mve_mean"]
    assert quantile_levels(pd.DataFrame(columns=columns)) == [0.05, 0.3173]


def test_conformal_calibration_of_variance_methods_moves_the_interval_ends():
    table = predictions()
    _, calibration, test = next(draws(table, "exchangeable", 1, "example/repeat_0"))
    y, sigma = table["y"].to_numpy(), np.sqrt(table["mve_var"].to_numpy())
    for alpha in (0.3173, 0.1):  # the recipe of conformal quantile regression on the normal interval
        z = normal_quantile(1 - alpha)
        shift = conformal_quantile(np.maximum(-z * sigma - y, y - z * sigma)[calibration], alpha)
        assert np.mean(np.abs(y[test]) <= z * sigma[test] + shift) == pytest.approx(0.9 if alpha == 0.1 else 0.6827, abs=0.04)
    _, interval_rows = evaluate_draw(table, calibration, test, [0.3173, 0.1], 0.3173, 50)
    widths = {row["method"]: row["mean_width"] for row in interval_rows if row["calibration"] == "conformal" and row["alpha"] == 0.1}
    z = normal_quantile(0.9)
    shift = conformal_quantile(np.maximum(-z * sigma - y, y - z * sigma)[calibration], 0.1)
    assert widths["mve"] == pytest.approx(np.mean(2 * (z * sigma[test] + shift)))


def test_a_repeat_is_evaluated_from_its_prediction_files_alone(tmp_path, capsys, monkeypatch):
    """The analysis needs the prediction files and their manifest: no models, folds or datasets."""
    import yaml

    from uqbench import metrics, store

    (tmp_path / "config").mkdir()
    settings = {"redraws": 1, "sigma_alpha": 0.3173, "ence_bins": 50}
    (tmp_path / "config" / "analysis.yaml").write_text(yaml.safe_dump(settings))
    table = predictions(n=400)
    table.insert(2, "target", "y_name")
    keys = ["id", "subset", "target", "y"]
    store.write_keys(tmp_path, "cluster", "example", 0, table[keys], {})
    models = list(dict.fromkeys(store.model_of_column(name) for name in table if name not in keys))
    for model in models:
        columns = table[[name for name in table if name not in keys and store.model_of_column(name) == model]]
        store.write_model(tmp_path, "cluster", "example", 0, model, columns, {})
    store.write_manifest(tmp_path, "cluster", [("example", 0, model) for model in models])
    from types import SimpleNamespace

    def configured(root, datasets, repeats, scheme):  # the models of the configuration
        return [SimpleNamespace(model=model) for model in models]

    monkeypatch.setattr(metrics, "list_jobs", configured)
    assert metrics.metrics_job(tmp_path, "example", 0)
    metrics.write_tables(tmp_path)
    sigma = pd.read_csv(metrics.fold_file(tmp_path, "example", 0, "sigma"))
    assert set(sigma["method"]) == {"ensemble", "dropout", "mve", "evidential", "quantile"}
    assert set(sigma["draw"][sigma["protocol"] == "exchangeable"]) == {0}
    assert (tmp_path / metrics.scheme_reports_dir("cluster") / "metrics_sigma_summary.csv").exists()

    assert not metrics.metrics_job(tmp_path, "example", 1)  # a repeat without predictions
    assert "uqbench results pull" in capsys.readouterr().out
    (tmp_path / store.model_file("cluster", "example", 0, "mve")).write_text("mve_mean,mve_var\n")
    assert not metrics.metrics_job(tmp_path, "example", 0)  # an altered file
    assert "differs from the manifest" in capsys.readouterr().out


def test_calibration_of_a_variance_method_keeps_its_ranking_where_intervals_collapse():
    """An underconfident model gets a negative shift, and its narrowest intervals lose all their width.

    Those molecules have no standard deviation, but they are still the ones the
    method is most confident about: the rank correlation is that of the raw method.
    """
    table = predictions()
    table["mve_var"] = 81 * table["mve_var"]  # three times too wide where it was three times too narrow
    _, calibration, test = next(draws(table, "exchangeable", 1, "example/repeat_0"))
    sigma_rows, _ = evaluate_draw(table, calibration, test, [0.3173, 0.1], 0.3173, 50)
    rows = {row["calibration"]: row for row in sigma_rows if row["method"] == "mve"}
    assert rows["conformal"]["n_unusable_sigma"] > 0 and rows["raw"]["n_unusable_sigma"] == 0
    assert rows["conformal"]["spearman"] == pytest.approx(rows["raw"]["spearman"])
    assert rows["raw"]["spearman"] > 0.2


def with_inverted_pairs(table, alphas=(0.3173, 0.1), every=7):
    """Return the table with the two bounds of every ``every``-th row interchanged: the same intervals, written the wrong way round."""
    table = table.copy()
    rows = np.arange(len(table)) % every == 0
    for alpha in alphas:
        lower, upper = f"quantile_{alpha}_lower", f"quantile_{alpha}_upper"
        table.loc[rows, [lower, upper]] = table.loc[rows, [upper, lower]].to_numpy()
    return table


def varied_widths(n=4000, seed=3):
    """Predictions whose quantile intervals differ in width from molecule to molecule, so that an order of the bounds matters."""
    table = predictions(n=n, seed=seed)
    rng = np.random.default_rng(seed)
    for alpha in (0.3173, 0.1):
        half = rng.uniform(0.05, 1.5, n)
        table[f"quantile_{alpha}_lower"], table[f"quantile_{alpha}_upper"] = -half, half
    return table


def test_a_pair_of_quantile_bounds_in_the_wrong_order_is_the_same_interval_as_in_the_right_order():
    table = varied_widths()
    inverted = with_inverted_pairs(table)
    assert (inverted["quantile_0.3173_lower"] > inverted["quantile_0.3173_upper"]).sum() > 100
    _, calibration, test = next(draws(table, "exchangeable", 1, "example/repeat_0"))
    ordered = evaluate_draw(table, calibration, test, [0.3173, 0.1], 0.3173, 50)
    wrong_way = evaluate_draw(inverted, calibration, test, [0.3173, 0.1], 0.3173, 50)
    pd.testing.assert_frame_equal(pd.DataFrame(wrong_way[0]), pd.DataFrame(ordered[0]))  # the measures of the standard deviation
    pd.testing.assert_frame_equal(pd.DataFrame(wrong_way[1]), pd.DataFrame(ordered[1]))  # and those of the intervals


def test_the_standard_deviation_of_a_quantile_interval_is_its_half_width_over_the_normal_quantile():
    table = varied_widths()
    _, calibration, test = next(draws(table, "exchangeable", 1, "example/repeat_0"))
    sigma_rows, _ = evaluate_draw(table, calibration, test, [0.3173, 0.1], 0.3173, 50)
    raw = next(row for row in sigma_rows if row["method"] == "quantile" and row["calibration"] == "raw")
    half = table["quantile_0.3173_upper"].to_numpy()[test]
    expected = np.sqrt(np.mean((half / normal_quantile(1 - 0.3173)) ** 2))
    assert raw["sharpness"] == pytest.approx(expected, rel=1e-12)  # not the half-width itself, which differs by a factor 1.00002


def test_interval_sigma_gives_no_standard_deviation_to_an_empty_interval_and_ranks_it_first():
    lower, upper = np.array([0.0, 1.0, 2.0, 5.0]), np.array([2.0, 1.0, 1.0, 5.5])
    sigma, half = interval_sigma(lower, upper, 0.3173)
    z = normal_quantile(1 - 0.3173)
    assert half.tolist() == [1.0, 0.0, -0.5, 0.25]  # signed: the empty ones are below the narrowest interval
    assert sigma[[0, 3]] == pytest.approx([1.0 / z, 0.25 / z]) and np.isnan(sigma[[1, 2]]).all()


def test_calibration_of_quantile_regression_keeps_its_ranking_where_intervals_collapse():
    table = varied_widths()
    for alpha in (0.3173, 0.1):  # intervals nine times too wide: the conformal shift is negative and the narrowest ones vanish
        table[f"quantile_{alpha}_lower"] *= 9
        table[f"quantile_{alpha}_upper"] *= 9
    _, calibration, test = next(draws(table, "exchangeable", 1, "example/repeat_0"))
    sigma_rows, _ = evaluate_draw(table, calibration, test, [0.3173, 0.1], 0.3173, 50)
    rows = {row["calibration"]: row for row in sigma_rows if row["method"] == "quantile"}
    assert rows["conformal"]["n_unusable_sigma"] > 0 and rows["raw"]["n_unusable_sigma"] == 0
    assert rows["conformal"]["spearman"] == pytest.approx(rows["raw"]["spearman"])


def test_the_confidence_curve_area_ranks_an_emptied_interval_as_the_most_confident_one_like_the_rank_correlation_does():
    rng = np.random.default_rng(4)
    y = np.zeros(200)
    mean = rng.normal(0, 1, 200)
    half = rng.uniform(0.2, 2.0, 200) * (1 + np.abs(mean))  # the wider, the larger the error: a ranking that works
    emptied = half < 0.6
    sigma = np.where(emptied, np.nan, half)  # an emptied interval has no standard deviation ...
    ranking = np.where(emptied, half - 0.6, half)  # ... and ranks below every interval that is not empty
    area = sigma_metrics(y, mean, sigma, 10, ranking)["confidence_curve_area"]
    assert area == pytest.approx(confidence_curve_area(np.abs(mean - y), ranking))  # the molecules are ranked by the signed width
    assert area != pytest.approx(confidence_curve_area(np.abs(mean - y), sigma))  # not by a standard deviation that these lack
