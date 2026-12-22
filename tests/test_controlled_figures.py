import numpy as np
import pandas as pd
import pytest

from uqbench.controlled_figures import CONTROLLED_FIGURES, MIN_BIN, PARITY_EDGES, bin_series, controlled_figures_all, draw_controlled, label_of, noise_values, parity_points
from uqbench.metrics import conformal_quantile, normal_quantile
from uqbench.store import PredictionError

LABELS = [("ensemble", "raw"), ("dropout", "raw"), ("evidential", "raw"), ("mve", "raw"), ("quantile", "raw"), ("mve", "conformal"), ("quantile", "conformal")]


def metrics(scenarios: dict[str, str]) -> pd.DataFrame:
    """A table of measures: noise groups for the 'noise' scenarios, bins inside and outside the domain for the others."""
    rows = []
    for scenario, kind in scenarios.items():
        for method, calibration in LABELS:
            base = {"scenario": scenario, "method": method, "calibration": calibration, "n_calibration": 100, "n_unusable_sigma": 0,
                    "rmse": 0.2, "rms_sigma": 0.3, "coverage": 0.68, "delta_coverage": 0.0, "delta": np.nan}  # fmt: skip
            if kind == "noise":
                for group, sigma in (("True", 20.0), ("False", 2.0)):
                    rows.append(base | {"grouping": "noise", "group": group, "n": 500, "mae": sigma, "mean_sigma": sigma * 0.9})
            else:
                for domain in (True, False):
                    for centre, n in ((-360, 500), (-330, 80), (-300, 10)):
                        rows.append(base | {"grouping": "domain_bin", "group": f"{domain}|{centre}", "n": n, "mae": 0.1 * (not domain) + 0.05, "mean_sigma": 0.08})
    return pd.DataFrame(rows)


@pytest.fixture
def root(tmp_path):
    scenarios = {name: "noise" for name in ("noise20_nitrogen", "noise20_half")}
    scenarios |= {name: "bins" for name in ("heavy_atoms_h298", "values_split_h298", "nitrogen_free_h298", "qm9_noise5", "qm9_noise5_nitrogen")}
    table = metrics(scenarios)
    (tmp_path / "results" / "controlled").mkdir(parents=True)
    table.to_csv(tmp_path / "results" / "controlled" / "metrics_groups.csv", index=False)
    return tmp_path


def test_the_methods_of_the_noise_figures_are_in_the_sequence_of_the_manuscript():
    from uqbench.controlled_figures import LABELS as DRAWN

    assert list(DRAWN.values()) == ["Ensemble", "Dropout", "Evidential", "MVE", "QR", "CMVE", "CQR"]


def test_methods_are_named_as_in_the_manuscript():
    assert [label_of(*pair) for pair in LABELS] == ["Ensemble", "Dropout", "Evidential", "MVE", "QR", "CMVE", "CQR"]


def test_the_noise_values_are_the_mean_standard_deviation_of_each_group_and_method(root):
    table = pd.read_csv(root / "results" / "controlled" / "metrics_groups.csv")
    values = noise_values(table, "noise20_nitrogen")
    assert set(values["method"]) == {"Ensemble", "Dropout", "MVE", "CMVE", "Evidential", "QR", "CQR"}
    high = values[(values["method"] == "CQR") & (values["group"] == "high")]
    assert high["mean_sigma"].iloc[0] == pytest.approx(18.0)


def test_methods_that_are_conformalized_but_not_drawn_are_left_out(root):
    """The measures hold the conformalized version of every method; the figures draw CMVE and CQR only."""
    table = pd.read_csv(root / "results" / "controlled" / "metrics_groups.csv")
    extra = table[(table["scenario"] == "noise20_half") & (table["method"] == "mve") & (table["calibration"] == "conformal")]
    more = pd.concat([extra.assign(method=method) for method in ("ensemble", "dropout", "evidential")])
    values = noise_values(pd.concat([table, more], ignore_index=True), "noise20_half")
    assert set(values["method"]) == {"Ensemble", "Dropout", "MVE", "CMVE", "Evidential", "QR", "CQR"}
    assert len(values) == len(noise_values(table, "noise20_half"))


def test_bins_with_few_molecules_are_left_out_of_the_curves(root):
    table = pd.read_csv(root / "results" / "controlled" / "metrics_groups.csv")
    series = bin_series(table, "heavy_atoms_h298")
    assert MIN_BIN > 10 and set(series["centre"]) == {-360, -330}
    assert set(series["domain"]) == {True, False}


@pytest.mark.parametrize("name", list(CONTROLLED_FIGURES))
def test_every_controlled_figure_is_written_in_four_formats(root, name):
    files = draw_controlled(root, name)
    assert sorted(path.suffix for path in files) == [".csv", ".pdf", ".png", ".svg"]
    assert all(path.exists() and path.stat().st_size > 0 for path in files)
    assert all(path.parent == root / "figures" / "controlled" for path in files)


def test_the_numbers_of_a_figure_are_written_with_it(root):
    csv = next(path for path in draw_controlled(root, "noise-ga") if path.suffix == ".csv")
    numbers = pd.read_csv(csv)
    assert {"scenario", "method", "group", "mean_sigma"} <= set(numbers)


ALPHA = 0.3173


def held_back(n_calibration=300, n_test=600, seed=0) -> pd.DataFrame:
    """The predictions of a scenario with a quantile model: calibration rows (subset 0), then test rows (subset 1)."""
    rng = np.random.default_rng(seed)
    n = n_calibration + n_test
    y = rng.uniform(-120, 120, n)
    centre = y + rng.normal(0, 3, n)
    half = rng.uniform(1, 4, n)
    return pd.DataFrame({
        "id": [f"m{i}" for i in range(n)], "subset": [0] * n_calibration + [1] * n_test, "target": "h298",
        "y": y, "y_clean": y, "has_nitrogen": rng.random(n) < 0.5,
        f"quantile_{ALPHA}_lower": centre - half, f"quantile_{ALPHA}_upper": centre + half,
    })  # fmt: skip


@pytest.fixture(autouse=True)
def fake_predictions(monkeypatch):
    monkeypatch.setattr("uqbench.controlled_figures.load_predictions", lambda root, scenario, repeat, scheme: held_back())


def test_the_points_of_a_parity_plot_are_test_molecules_of_the_chosen_group_with_cqr_error_bars():
    table = held_back()
    points = parity_points(table, True, seed=42)
    chosen = table.loc[points.index]
    assert len(points) > 40 and (chosen["subset"] == 1).all() and chosen["has_nitrogen"].all()
    assert points["target"].tolist() == chosen["y_clean"].tolist()
    lower, upper = chosen[f"quantile_{ALPHA}_lower"], chosen[f"quantile_{ALPHA}_upper"]
    assert points["prediction"].tolist() == pytest.approx(((lower + upper) / 2).tolist())
    calibration = table[table["subset"] == 0]
    shift = conformal_quantile(np.maximum(calibration[f"quantile_{ALPHA}_lower"] - calibration["y"], calibration["y"] - calibration[f"quantile_{ALPHA}_upper"]).to_numpy(), ALPHA)
    z = normal_quantile(1 - ALPHA)  # about 1: the interval at 68.27 % is one standard deviation
    assert (points["sigma"] * z - (upper - lower) / 2).tolist() == pytest.approx([shift] * len(points))


def test_a_parity_plot_has_one_molecule_of_every_bin_of_the_target_enthalpy_that_has_any():
    table = held_back()
    points = parity_points(table, False, seed=42)
    assert len(PARITY_EDGES) == 51 and PARITY_EDGES[0] == -100 and PARITY_EDGES[-1] == 100  # 50 bins of 4 kcal/mol: the axis of the figure
    bins = np.digitize(points["target"], PARITY_EDGES)
    assert len(set(bins)) == len(points) and bins.min() >= 1 and bins.max() <= 50  # no two in a bin, all inside the axis
    test = table[(table["subset"] == 1) & ~table["has_nitrogen"]]
    occupied = np.unique(np.digitize(test["y_clean"], PARITY_EDGES))
    assert set(bins) == {b for b in occupied if 1 <= b <= 50}  # a bin without molecules has no point, every other one has
    assert points["target"].is_monotonic_increasing  # in the order of the bins


def test_the_points_of_a_parity_plot_are_the_same_every_time_and_can_come_from_all_molecules():
    table = held_back()
    assert parity_points(table, False, seed=42).equals(parity_points(table, False, seed=42))
    assert not parity_points(table, False, seed=42).index.equals(parity_points(table, False, seed=7).index)
    everything = parity_points(table, None, seed=42)
    assert set(table.loc[everything.index, "has_nitrogen"]) == {True, False}


def test_the_parity_figure_has_three_panels_with_at_most_a_molecule_per_bin(root):
    csv = next(path for path in draw_controlled(root, "parity-ga") if path.suffix == ".csv")
    numbers = pd.read_csv(csv)
    sizes = numbers.groupby("panel").size()
    assert set(sizes.index) == {"a", "b", "c"} and sizes.between(40, 50).all()
    assert {"panel", "target", "prediction", "sigma"} <= set(numbers)


def test_a_figure_that_lacks_a_scenario_says_which(root):
    table = pd.read_csv(root / "results" / "controlled" / "metrics_groups.csv")
    table[table["scenario"] != "noise20_half"].to_csv(root / "results" / "controlled" / "metrics_groups.csv", index=False)
    with pytest.raises(ValueError, match="noise20_half"):
        draw_controlled(root, "noise-ga")


def test_the_command_reports_missing_predictions_and_goes_on_to_say_so(root, monkeypatch, capsys):
    def absent(root, scenario, repeat, scheme):
        raise PredictionError(f"controlled {scenario} repeat {repeat}: no predictions")

    monkeypatch.setattr("uqbench.controlled_figures.load_predictions", absent)
    assert controlled_figures_all(root, ["parity-ga"]) is False
    assert "noise20_nitrogen" in capsys.readouterr().out
