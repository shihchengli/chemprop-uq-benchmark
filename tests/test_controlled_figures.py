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
        "y": y, "y_clean": y, "has_nitrogen": rng.random(n) < 0.5, "heavy_atoms": rng.integers(1, 10, n),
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


# --- the figures of the notebooks, from the controlled experiments (QM9 scenarios) -------------------------


def qm9_table(seed=0, n_calibration=300, n_test=900) -> pd.DataFrame:
    """Predictions of a QM9 scenario: enthalpies between -600 and -100, 1 to 9 heavy atoms, a noisy and a clean label."""
    rng = np.random.default_rng(seed)
    n = n_calibration + n_test
    y = rng.uniform(-600, -100, n)
    centre = y + rng.normal(0, 3, n) * (1 + (y > -350))  # larger errors above -350
    half = rng.uniform(1, 4, n) * (1 + 4 * (y > -350))
    heavy = rng.integers(1, 10, n)
    return pd.DataFrame({
        "id": [f"m{i}" for i in range(n)], "subset": [0] * n_calibration + [1] * n_test, "target": "h298",
        "y": y, "y_clean": y, "heavy_atoms": heavy, "in_domain": heavy >= 7, "has_nitrogen": rng.random(n) < 0.5,
        f"quantile_{ALPHA}_lower": centre - half, f"quantile_{ALPHA}_upper": centre + half,
    })  # fmt: skip


def cqr_test_points(table: pd.DataFrame) -> pd.DataFrame:
    """The test molecules with the CQR prediction and standard deviation, computed here from the definition."""
    calibration, test = table[table["subset"] == 0], table[table["subset"] == 1]
    lower, upper = f"quantile_{ALPHA}_lower", f"quantile_{ALPHA}_upper"
    shift = conformal_quantile(np.maximum(calibration[lower] - calibration["y"], calibration["y"] - calibration[upper]).to_numpy(), ALPHA)
    z = normal_quantile(1 - ALPHA)
    return test.assign(prediction=(test[lower] + test[upper]) / 2, sigma=((test[upper] - test[lower]) / 2 + shift) / z)


@pytest.fixture
def qm9(monkeypatch):
    tables = {name: qm9_table(seed) for seed, name in enumerate(("qm9_noise5", "qm9_noise5_nitrogen", "nitrogen_free_h298", "heavy_atoms_h298", "values_split_h298"))}
    monkeypatch.setattr("uqbench.controlled_figures.load_predictions", lambda root, scenario, repeat, scheme: tables[scenario])
    return tables


def numbers_of(root, name) -> pd.DataFrame:
    return pd.read_csv(next(path for path in draw_controlled(root, name) if path.suffix == ".csv"))


def test_the_figures_of_the_notebooks_are_registered_for_their_scenarios():
    assert CONTROLLED_FIGURES["error-curve-qm9"].scenarios == ("qm9_noise5", "qm9_noise5_nitrogen", "nitrogen_free_h298")
    assert CONTROLLED_FIGURES["noise-qm9-avg"].scenarios == ("heavy_atoms_h298", "values_split_h298")
    assert CONTROLLED_FIGURES["noise-qm9-scatter"].scenarios == ("heavy_atoms_h298", "values_split_h298")


def test_the_confidence_curves_of_the_three_scenarios_rank_by_the_cqr_standard_deviation(root, qm9):
    numbers = numbers_of(root, "error-curve-qm9")
    assert list(numbers.columns) == ["curve", "x", "rmse"]
    assert numbers["curve"].unique().tolist() == ["Noise added to all molecules", "Noise added to N-containing only", "No added noise, trained on N-free only"]
    assert numbers.groupby("curve").size().tolist() == [50] * 3  # the 50 cutoffs of the confidence percentile
    points = cqr_test_points(qm9["qm9_noise5"])
    first = numbers[numbers["curve"] == "Noise added to all molecules"].iloc[0]
    assert first["x"] == 0 and first["rmse"] == pytest.approx(np.sqrt(((points["prediction"] - points["y"]) ** 2).mean()))  # all molecules kept
    last = numbers[numbers["curve"] == "Noise added to all molecules"].iloc[-1]
    kept = points[points["sigma"] <= points["sigma"].quantile(1 - last["x"], interpolation="nearest")]
    assert last["rmse"] == pytest.approx(np.sqrt(((kept["prediction"] - kept["y"]) ** 2).mean()))


def test_the_averages_by_heavy_atoms_and_by_enthalpy_bin_use_the_standard_deviation_not_the_variance(root, qm9):
    numbers = numbers_of(root, "noise-qm9-avg")
    assert list(numbers.columns) == ["panel", "series", "x", "mean", "std", "n"]
    left = numbers[numbers["panel"] == "heavy atoms"]
    assert set(left["series"]) == {"1-6 heavy atoms: MAE", "1-6 heavy atoms: mean σ", "7-9 heavy atoms: MAE", "7-9 heavy atoms: mean σ"}
    points = cqr_test_points(qm9["heavy_atoms_h298"])
    group = points[points["heavy_atoms"] == 5]
    mae = left[(left["series"] == "1-6 heavy atoms: MAE") & (left["x"] == 5)].iloc[0]
    unc = left[(left["series"] == "1-6 heavy atoms: mean σ") & (left["x"] == 5)].iloc[0]
    assert mae["mean"] == pytest.approx((group["prediction"] - group["y"]).abs().mean(), rel=1e-5) and mae["n"] == len(group)
    assert unc["mean"] == pytest.approx(group["sigma"].mean(), rel=1e-5) and unc["std"] == pytest.approx(group["sigma"].std(), rel=1e-5)  # sigma, not sigma squared
    right = numbers[numbers["panel"] == "enthalpy"]
    values = cqr_test_points(qm9["values_split_h298"])
    centre = (np.round(values["y"] / 30) * 30)
    above = values[(centre == -300)]
    one = right[(right["series"] == "H298 > -350 Ha: MAE") & (right["x"] == -300)].iloc[0]
    assert one["mean"] == pytest.approx((above["prediction"] - above["y"]).abs().mean(), rel=1e-5) and one["n"] == len(above)
    assert (right["n"] > 1).all()  # a bin with one molecule has no standard deviation and is left out
    assert set(right["series"]) == {"H298 > -350 Ha: MAE", "H298 > -350 Ha: mean σ", "H298 < -350 Ha: MAE", "H298 < -350 Ha: mean σ"}


def test_the_scatter_plots_show_every_test_molecule_with_its_standard_deviation(root, qm9, monkeypatch):
    seen = {}
    monkeypatch.setattr("uqbench.controlled_figures.save", lambda fig, root, name, numbers, scheme: seen.update(fig=fig, numbers=numbers) or [])
    draw_controlled(root, "noise-qm9-scatter")
    fig, numbers = seen["fig"], seen["numbers"]
    assert fig.get_size_inches().tolist() == [7.0, 7.0] and len(fig.axes) == 4
    heavy = cqr_test_points(qm9["heavy_atoms_h298"])
    lower_left = fig.axes[2]  # absolute error against the predicted uncertainty, heavy atoms
    assert sum(len(c.get_offsets()) for c in lower_left.collections) == len(heavy)
    x = np.concatenate([c.get_offsets()[:, 0] for c in lower_left.collections])
    np.testing.assert_allclose(np.sort(x), np.sort(heavy["sigma"].to_numpy()))  # the standard deviation, not its square
    assert len(numbers) == len(heavy) + len(cqr_test_points(qm9["values_split_h298"]))  # every molecule, in the numbers too


def drawn(monkeypatch, name):
    """Draw a figure without writing it and return the figure."""
    seen = {}
    monkeypatch.setattr("uqbench.controlled_figures.save", lambda fig, root, name, numbers, scheme: seen.update(fig=fig) or [])
    draw_controlled(None, name)
    return seen["fig"]


@pytest.mark.parametrize("name", ["error-curve-qm9", "noise-qm9-avg", "noise-qm9-scatter"])
def test_the_figures_of_the_notebooks_have_the_style_of_the_other_figures(qm9, monkeypatch, name):
    fig = drawn(monkeypatch, name)
    for ax in fig.axes:
        assert all(spine.get_visible() for spine in ax.spines.values())  # boxed, as the figures of the selected datasets
        assert ax.xaxis.label.get_fontsize() == 8 and ax.yaxis.label.get_fontsize() == 8
        assert ax.get_legend() is None or ax.get_legend().get_texts()[0].get_fontsize() == 7
        assert ax.get_legend() is None or not ax.get_legend().get_frame_on()


def test_the_legend_of_the_enthalpy_panel_gives_the_unit(qm9, monkeypatch):
    fig = drawn(monkeypatch, "noise-qm9-avg")
    texts = [text.get_text() for text in fig.axes[1].get_legend().get_texts()]
    assert len(texts) == 4 and all("Ha" in text for text in texts)


def test_the_sizes_of_the_figures_of_the_notebooks_are_the_sizes_they_are_printed_at(qm9, monkeypatch):
    assert drawn(monkeypatch, "error-curve-qm9").get_size_inches().tolist() == [3.0, 2.6]  # 0.43 of the line, the size of one panel of the other figures
    assert drawn(monkeypatch, "noise-qm9-avg").get_size_inches().tolist() == [5.0, 2.4]  # two panels as wide and as tall as the panels of the other figures


def test_the_confidence_curves_of_the_scenarios_span_the_whole_confidence_percentile_axis(qm9, monkeypatch):
    ax = drawn(monkeypatch, "error-curve-qm9").axes[0]
    assert ax.get_xlim() == (0.0, 1.0)
    assert list(ax.get_xticks()) == pytest.approx([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])


def test_the_title_of_the_confidence_curves_of_the_scenarios_is_centred_and_bold(qm9, monkeypatch):
    ax = drawn(monkeypatch, "error-curve-qm9").axes[0]
    assert ax.get_title(loc="center") == "QM9 Enthalpy" and ax.get_title(loc="left") == ""
    assert ax.title.get_fontweight() == "bold"


def test_the_points_of_cqr_do_not_depend_on_the_order_of_the_two_bounds():
    from uqbench.controlled_figures import cqr_points

    table = qm9_table()
    inverted = table.copy()
    flipped = np.arange(len(table)) % 4 == 0
    lower, upper = f"quantile_{ALPHA}_lower", f"quantile_{ALPHA}_upper"
    inverted.loc[flipped, [lower, upper]] = table.loc[flipped, [upper, lower]].to_numpy()
    pd.testing.assert_frame_equal(cqr_points(inverted), cqr_points(table))


def test_an_empty_cqr_interval_has_no_standard_deviation_and_is_ranked_as_the_most_confident():
    from uqbench.controlled_figures import cqr_points

    table = qm9_table()
    table["y"] = (table[f"quantile_{ALPHA}_lower"] + table[f"quantile_{ALPHA}_upper"]) / 2  # no error: every score is minus the half-width, the shift is negative
    points = cqr_points(table)
    assert (points["uncertainty"] < 0).any()
    assert (points.loc[points["uncertainty"] < 0, "sigma"] == 0).all() and (points["sigma"] >= 0).all()
    assert points["sigma"].to_numpy() == pytest.approx(np.maximum(points["uncertainty"], 0).to_numpy())


def test_the_confidence_curve_of_a_scenario_ranks_the_emptied_intervals_by_their_signed_width(root, monkeypatch):
    from uqbench.controlled_figures import confidence_values
    from uqbench.figures import confidence_curve

    table = qm9_table()
    lower, upper = f"quantile_{ALPHA}_lower", f"quantile_{ALPHA}_upper"
    table["y"] = (table[lower] + table[upper]) / 2 + np.random.default_rng(5).normal(0, 0.3, len(table))  # the shift is negative: some intervals are emptied
    monkeypatch.setattr("uqbench.controlled_figures.load_predictions", lambda root, scenario, repeat, scheme: table)
    figure = CONTROLLED_FIGURES["error-curve-qm9"]
    curve = confidence_values(root, figure).query("curve == @figure.titles[0]")["rmse"].to_numpy()
    calibration, test = table[table["subset"] == 0], table[table["subset"] == 1]
    shift = conformal_quantile(np.maximum(calibration[lower] - calibration["y"], calibration["y"] - calibration[upper]).to_numpy(), ALPHA)
    width = ((test[upper] - test[lower]) / 2 + shift).to_numpy()
    assert (width < 0).sum() > 10  # several emptied intervals, which differ in how far past nothing they are
    assert curve == pytest.approx(confidence_curve(test["y"].to_numpy(), ((test[lower] + test[upper]) / 2).to_numpy(), width))
