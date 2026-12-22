import math

import numpy as np
import pandas as pd
import pytest

from uqbench.metrics import normal_quantile
from uqbench.scenario_metrics import group_rows

N = 6000


def predictions(seed: int = 0, noise_high: float = 3.0) -> pd.DataFrame:
    """Held-back molecules: a calibration half (subset 0) and a test half (subset 1), two noise groups."""
    rng = np.random.default_rng(seed)
    high = rng.random(N) < 0.5
    sigma = np.where(high, noise_high, 1.0)
    truth = rng.normal(0, 5, N)
    y = truth + sigma * rng.standard_normal(N)
    return pd.DataFrame(
        {
            "id": [f"m{i}" for i in range(N)],
            "subset": np.repeat([0, 1], N // 2),
            "target": "t",
            "y": y,
            "y_clean": truth,
            "in_domain": True,
            "high_noise": high,
            "has_nitrogen": high,
            "heavy_atoms": 9,
            "mve_mean": truth,  # a perfect mean: the error is the noise
            "mve_var": np.where(high, noise_high, 1.0) ** 2,
            "quantile_0.3173_lower": truth - sigma * 0.5,  # intervals that are too narrow
            "quantile_0.3173_upper": truth + sigma * 0.5,
        }
    )


def rows(table: pd.DataFrame, **kwargs) -> pd.DataFrame:
    return pd.DataFrame(group_rows(table, sigma_alpha=0.3173, **kwargs))


def pick(frame: pd.DataFrame, **match) -> pd.Series:
    selected = frame
    for key, value in match.items():
        selected = selected[selected[key] == value]
    assert len(selected) == 1, match
    return selected.iloc[0]


def test_the_test_molecules_are_measured_and_the_calibration_ones_are_not():
    result = rows(predictions())
    assert pick(result, method="mve", calibration="raw", grouping="all")["n"] == N // 2


def test_the_mean_standard_deviation_follows_the_noise_group_for_a_variance_method():
    result = rows(predictions())
    high = pick(result, method="mve", calibration="raw", grouping="noise", group="True")
    low = pick(result, method="mve", calibration="raw", grouping="noise", group="False")
    assert high["mean_sigma"] == pytest.approx(3.0) and low["mean_sigma"] == pytest.approx(1.0)
    assert high["n"] + low["n"] == N // 2


def test_the_conformal_correction_is_taken_from_the_calibration_molecules_only():
    table = predictions()
    plain = pick(rows(table), method="quantile", calibration="conformal", grouping="all")
    table.loc[table["subset"] == 1, "y"] += 100.0  # a change of the test labels must not change the correction
    shifted = pick(rows(table), method="quantile", calibration="conformal", grouping="all")
    assert shifted["delta"] == plain["delta"] and plain["delta"] > 0
    assert shifted["coverage"] < plain["coverage"]


def test_a_conformalized_interval_covers_about_the_nominal_level_on_exchangeable_molecules():
    result = pick(rows(predictions(seed=3)), method="mve", calibration="conformal", grouping="all")
    assert result["coverage"] == pytest.approx(1 - 0.3173, abs=0.03)
    assert result["delta_coverage"] == pytest.approx(result["coverage"] - (1 - 0.3173))


def test_the_raw_quantile_intervals_undercover_and_have_no_correction():
    raw = pick(rows(predictions()), method="quantile", calibration="raw", grouping="all")
    assert raw["coverage"] == pytest.approx(0.383, abs=0.03) and math.isnan(raw["delta"])  # half a standard deviation each side


def test_groups_outside_the_domain_are_reported_apart_from_those_inside():
    table = predictions()
    table.loc[table.index % 4 == 0, "in_domain"] = False
    result = rows(table)
    inside = pick(result, method="mve", calibration="raw", grouping="domain", group="True")
    outside = pick(result, method="mve", calibration="raw", grouping="domain", group="False")
    assert inside["n"] + outside["n"] == N // 2 and outside["n"] > 0


def test_the_error_is_measured_against_the_label_of_the_test_molecules():
    table = predictions()
    result = pick(rows(table), method="mve", calibration="raw", grouping="all")
    test = table[table["subset"] == 1]
    assert result["mae"] == pytest.approx((test["mve_mean"] - test["y"]).abs().mean())


def test_a_model_that_is_not_in_the_table_is_not_reported():
    result = rows(predictions())
    assert set(result["method"]) == {"mve", "quantile"}
    assert {"raw", "conformal"} == set(result["calibration"])


def test_molecules_without_a_standard_deviation_are_counted_and_left_out_of_the_mean():
    table = predictions()
    table.loc[table.index[N // 2], "mve_var"] = np.inf
    row = pick(rows(table), method="mve", calibration="raw", grouping="all")
    assert row["n_unusable_sigma"] == 1 and row["n_infinite_sigma"] == 1 and math.isfinite(row["mean_sigma"])


def test_an_interval_of_no_width_is_unusable_but_not_infinite():
    table = predictions()
    column = [name for name in table if name.startswith("quantile_") and name.endswith("_upper")][0]
    table.loc[table.index[N // 2], column] = table.loc[table.index[N // 2], column.replace("_upper", "_lower")]  # the interval collapses
    row = pick(rows(table), method="quantile", calibration="raw", grouping="all")
    assert row["n_unusable_sigma"] == 1 and row["n_infinite_sigma"] == 0


def test_h298_bins_are_given_by_the_clean_value():
    table = predictions()
    result = rows(table)
    bins = result[(result["grouping"] == "h298_bin") & (result["method"] == "mve") & (result["calibration"] == "raw")]
    assert bins["n"].sum() == N // 2


def test_bins_are_also_reported_inside_and_outside_the_domain_separately():
    table = predictions()
    table["y_clean"] = np.where(np.arange(N) % 2 == 0, -361.0, -331.0)  # two bins of 30
    table.loc[table.index % 4 == 0, "in_domain"] = False
    result = rows(table)
    bins = result[(result["grouping"] == "domain_bin") & (result["method"] == "mve") & (result["calibration"] == "raw")]
    assert set(bins["group"]) == {"True|-360", "False|-360", "True|-330"}
    assert bins["n"].sum() == N // 2


def test_a_pair_of_quantile_bounds_in_the_wrong_order_is_the_same_interval_as_in_the_right_order():
    table = predictions()
    inverted = table.copy()
    rows_ = np.arange(len(table)) % 5 == 0
    lower, upper = "quantile_0.3173_lower", "quantile_0.3173_upper"
    inverted.loc[rows_, [lower, upper]] = inverted.loc[rows_, [upper, lower]].to_numpy()
    assert (inverted[lower] > inverted[upper]).sum() > 100
    pd.testing.assert_frame_equal(rows(inverted), rows(table))


def test_the_standard_deviation_of_a_quantile_interval_is_its_half_width_over_the_normal_quantile():
    table = predictions()
    row = pick(rows(table), method="quantile", calibration="raw", grouping="all")
    test = table[table["subset"] == 1]
    half = ((test["quantile_0.3173_upper"] - test["quantile_0.3173_lower"]) / 2).to_numpy()
    z = normal_quantile(1 - 0.3173)
    assert row["mean_sigma"] == pytest.approx(half.mean() / z, rel=1e-12)


def test_the_standard_deviation_of_a_conformalized_quantile_interval_is_its_calibrated_half_width_over_the_normal_quantile():
    from uqbench.metrics import conformal_quantile

    table = predictions()
    row = pick(rows(table), method="quantile", calibration="conformal", grouping="all")
    calibration, test = table[table["subset"] == 0], table[table["subset"] == 1]
    lower, upper = "quantile_0.3173_lower", "quantile_0.3173_upper"
    shift = conformal_quantile(np.maximum(calibration[lower] - calibration["y"], calibration["y"] - calibration[upper]).to_numpy(), 0.3173)
    sigma = ((test[upper] - test[lower]) / 2 + shift).to_numpy() / normal_quantile(1 - 0.3173)
    assert row["delta"] == pytest.approx(shift) and row["mean_sigma"] == pytest.approx(sigma[sigma > 0].mean(), rel=1e-12)
