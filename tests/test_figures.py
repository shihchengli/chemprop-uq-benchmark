"""Figures of the manuscript (uqbench.figures)."""

from pathlib import Path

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


def test_methods_follow_the_sequence_of_the_manuscript_and_have_the_colors_of_the_main_text():
    assert BENCHMARK == ("Ensemble", "Dropout", "Evidential", "MVE", "QR", "CQR")
    assert figures.UNCALIBRATED == ("Ensemble", "Dropout", "Evidential", "MVE", "QR")
    assert (*figures.UNCALIBRATED, *figures.CONFORMAL) == ("Ensemble", "Dropout", "Evidential", "MVE", "QR", "CMVE", "CQR")
    # The color belongs to the method, not to its place in the sequence.
    assert COLORS == figures.FOREST_COLORS | {"CQR": figures.FOREST_COLORS["QR"]}  # the calibrated method has the color of its counterpart
    assert set(COLORS) == set(BENCHMARK)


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
    assert set(values["method"]) == {"Ensemble", "Dropout", "Evidential", "MVE", "CQR"}  # no QR in this chart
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
    assert figures.metric_table("cal_lower-N") is None
    # QR at the levels its models were trained at, between the extremes (0, 0) and (1, 1).
    nominal, per_repeat = figures.trained_level_curve(values, "PPBR", "QR")
    assert nominal.tolist() == pytest.approx([0, 0.5, 0.9, 1])
    assert per_repeat.tolist() == [pytest.approx([0, 0.5, 0.5, 1])] * 2
    nominal, per_repeat = figures.trained_level_curve(values, "PPBR", "QR", ends=False)  # the levels alone
    assert nominal.tolist() == pytest.approx([0.5, 0.9]) and per_repeat.tolist() == [pytest.approx([0.5, 0.5])] * 2
    assert figures.reads_predictions("coverage_tdc") and figures.reads_predictions("cal_lower-N")
    assert not figures.reads_predictions("auce_1")


def test_the_curves_of_the_larger_datasets_show_only_uncalibrated_methods():
    uncalibrated = ("Ensemble", "Dropout", "Evidential", "MVE", "QR")
    assert figures.curve_labels(FIGURES["rmse_higher-N"]) == uncalibrated
    assert figures.curve_labels(FIGURES["cal_higher-N"]) == uncalibrated
    assert figures.curve_labels(FIGURES["rmse_lower-N"]) == ("Ensemble", "Dropout", "Evidential", "MVE", "CQR")
    assert figures.curve_labels(FIGURES["cal_lower-N"]) == BENCHMARK


def test_the_calibration_curves_of_the_larger_datasets_draw_qr_at_its_trained_levels():
    """QR has a model per level, so its curve is made of those levels and not of one model and a normal law."""
    assert FIGURES["cal_higher-N"].qr_levels and not FIGURES["cal_lower-N"].qr_levels
    assert figures.metric_table("cal_higher-N") == "interval" and figures.reads_predictions("cal_higher-N")


def test_every_figure_says_which_metric_table_it_reads():
    for name in FIGURES:
        assert figures.metric_table(name) in (None, "sigma", "interval"), name
    assert figures.metric_table(figures.DISTRIBUTION) is None


def test_calibrated_methods_are_solid_in_the_color_of_their_dashed_uncalibrated_counterparts(tmp_path):
    figure = FIGURES["cal_higher-N"]
    assert figure.conformal == ("CMVE", "CQR")
    styles = figures.curve_styles(figure)
    assert list(styles) == ["Ensemble", "Dropout", "Evidential", "MVE", "QR", "CMVE", "CQR"]
    assert {styles[label]["linestyle"] for label in ("Ensemble", "Dropout", "Evidential", "MVE", "QR")} == {"--"}
    assert styles["CMVE"] == {"color": COLORS["MVE"], "linestyle": "-"}
    assert styles["CQR"] == {"color": COLORS["QR"], "linestyle": "-"}
    usual = figures.curve_styles(FIGURES["cal_lower-N"])  # CQR is the only calibrated method of the other figures
    assert usual == {label: {"color": COLORS[label], "linestyle": "-" if label == "CQR" else "--"} for label in BENCHMARK}

    # The calibrated methods are read from the interval table, at the levels of the quantile models.
    rows = []
    for _, dataset, _ in figures.GROUPS["higher-N"]:
        for method, kind, coverage in (("quantile", "raw", 0.7), ("quantile", "conformal", 0.9), ("mve", "conformal", 0.91)):
            for repeat in range(2):
                rows.append({"dataset": dataset, "target": "y", "repeat": repeat, "protocol": "exchangeable", "draw": 0, "method": method, "calibration": kind, "alpha": 0.1, "coverage": coverage})
    (tmp_path / figures.results_dir("cluster")).mkdir(parents=True)
    pd.DataFrame(rows).to_csv(tmp_path / figures.results_dir("cluster") / "metrics_interval.csv", index=False)
    values = figures.coverage_values(tmp_path, "higher-N", "cluster", figures.level_methods(figure))
    assert set(values["method"]) == {"QR", "CQR"}  # CMVE is a curve at every level
    nominal, per_repeat = figures.trained_level_curve(values, "Enamine", "CQR")
    assert nominal.tolist() == pytest.approx([0, 0.9, 1]) and per_repeat.tolist() == [pytest.approx([0, 0.9, 1])] * 2


@pytest.mark.parametrize("group", ["higher-N", "tdc", "adme", "qm9_co_training"])
def test_the_groups_drawn_before_and_after_calibration(group):
    uncalibrated = ("Ensemble", "Dropout", "Evidential", "MVE", "QR")
    assert figures.curve_labels(FIGURES[f"rmse_{group}"]) == uncalibrated
    calibration = FIGURES[f"cal_{group}"]
    assert figures.curve_labels(calibration) == uncalibrated
    assert calibration.qr_levels and calibration.conformal == ("CMVE", "CQR")
    assert figures.metric_table(f"cal_{group}") == "interval" and figures.metric_table(f"rmse_{group}") is None


def test_a_legend_that_does_not_fit_in_a_panel_goes_in_one_row_under_the_panels():
    assert FIGURES["cal_tdc"].legend_row and not FIGURES["cal_higher-N"].legend_row
    plt = figures.use_original_style()
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), squeeze=False)
    for label in ("Dropout", "QR", "CQR"):
        axes[0][0].plot([0, 1], [0, 1], label=label)
    axes[0][0].plot([0, 1], [0, 1], "k--")  # the diagonal has no entry
    figures.legend_under(fig, axes[0][0])
    (legend,) = fig.legends
    assert [text.get_text() for text in legend.get_texts()] == ["Dropout", "QR", "CQR"]
    assert legend._ncols == 3 and axes[0][0].get_legend() is None
    assert all(ax.get_position().y0 > 0.15 for ax in axes[0])  # room for the row under the axis labels
    plt.close(fig)


def test_the_summary_of_the_rmse_shows_only_uncalibrated_methods(tmp_path):
    uncalibrated = ("Ensemble", "Dropout", "Evidential", "MVE", "QR")
    assert FIGURES["rmse_1"].methods == uncalibrated
    assert FIGURES["rmse_2"].methods == uncalibrated and FIGURES["rmse_1"].conformal == FIGURES["rmse_2"].conformal == ()  # as for the other datasets
    rows = []
    for _, dataset, _ in figures.BAR_GROUPS["1"]:
        for method, kind, rmse in [("dropout", "raw", 1.0), ("ensemble", "raw", 1.0), ("mve", "raw", 1.0), ("evidential", "raw", 1.0), ("quantile", "conformal", 6.0), ("quantile", "raw", 11.0)]:
            for repeat in range(2):
                rows.append({"dataset": dataset, "target": "y", "repeat": repeat, "protocol": "exchangeable", "draw": 0, "method": method, "calibration": kind, "rmse": rmse})
    (tmp_path / figures.results_dir("cluster")).mkdir(parents=True)
    pd.DataFrame(rows).to_csv(tmp_path / figures.results_dir("cluster") / "metrics_sigma.csv", index=False)
    values = figures.bar_values(tmp_path, "rmse", "1", "cluster", uncalibrated)
    assert set(values["method"]) == set(uncalibrated)
    lipo = values[values["label"] == "Lipo"]
    assert lipo["values"].mean() == pytest.approx(1.0)  # normalized over the methods shown
    assert lipo.loc[lipo["method"] == "QR", "values"].iloc[0] == pytest.approx(11 / 3)  # the uncalibrated model


def test_the_legend_of_the_rmse_summary_is_one_row_above_the_bars(tmp_path, monkeypatch):
    rows = []
    for _, dataset, _ in figures.BAR_GROUPS["1"]:
        for method, kind, rmse in [("dropout", "raw", 1.0), ("ensemble", "raw", 1.2), ("mve", "raw", 0.9), ("evidential", "raw", 1.4), ("quantile", "raw", 1.0)]:
            for repeat in range(3):
                rows.append({"dataset": dataset, "target": "y", "repeat": repeat, "protocol": "exchangeable", "draw": 0, "method": method, "calibration": kind, "rmse": rmse + 0.2 * repeat})
    (tmp_path / figures.results_dir("cluster")).mkdir(parents=True)
    pd.DataFrame(rows).to_csv(tmp_path / figures.results_dir("cluster") / "metrics_sigma.csv", index=False)
    drawn = []
    monkeypatch.setattr(figures, "save", lambda fig, *rest: drawn.append(fig) or [])
    figures.bars_figure(tmp_path, "rmse_1", "cluster")
    (ax,) = drawn[0].axes
    legend = ax.get_legend()
    assert [text.get_text() for text in legend.get_texts()] == ["Ensemble", "Dropout", "Evidential", "MVE", "QR"]
    assert legend._ncols == 5
    drawn[0].canvas.draw()
    box = legend.get_window_extent().transformed(ax.transData.inverted())
    tops = [bar.get_height() for bar in ax.patches] + [line.get_ydata().max() for line in ax.lines]
    assert box.y0 > max(tops)  # the legend is clear of the bars and of their error bars
    assert ax.get_ylim()[1] < 1.25 * max(tops)  # and the bars fill most of the height


SEVEN = ("Ensemble", "Dropout", "Evidential", "MVE", "QR", "CMVE", "CQR")


def sigma_table(tmp_path, column, group="1"):
    """A metric table with every method before and after calibration, for the datasets of a summary."""
    kinds = [("dropout", "raw", 1.0), ("ensemble", "raw", 1.2), ("mve", "raw", 0.9), ("evidential", "raw", 1.4)]
    kinds += [("quantile", "raw", 1.0), ("mve", "conformal", 0.3), ("quantile", "conformal", 0.2), ("mve", "scaled", 7.0)]
    rows = []
    for _, dataset, _ in figures.BAR_GROUPS[group]:
        for method, kind, value in kinds:
            for repeat in range(3):
                rows.append({"dataset": dataset, "target": "y", "repeat": repeat, "protocol": "exchangeable", "draw": 0, "method": method, "calibration": kind, column: value + 0.1 * repeat})
    (tmp_path / figures.results_dir("cluster")).mkdir(parents=True)
    pd.DataFrame(rows).to_csv(tmp_path / figures.results_dir("cluster") / "metrics_sigma.csv", index=False)


@pytest.mark.parametrize("measure", ["spmn", "auce", "ence", "nll"])
def test_the_summaries_of_the_uncertainty_show_the_methods_before_and_after_calibration(tmp_path, monkeypatch, measure):
    figure = FIGURES[f"{measure}_1"]
    assert figures.bar_methods(figure) == SEVEN
    assert figures.bar_methods(FIGURES[f"{measure}_2"]) == SEVEN and figures.bar_methods(FIGURES["rmse_1"]) == SEVEN[:5]  # the ADME datasets too
    styles = figures.bar_styles(figure)
    assert list(styles) == list(SEVEN)
    assert all(styles[label]["hatch"] for label in SEVEN[:5])  # hatched, as the dashed lines of the curves
    assert styles["CMVE"] == {"color": COLORS["MVE"], "hatch": None} and styles["CQR"] == {"color": COLORS["QR"], "hatch": None}

    sigma_table(tmp_path, figures.BAR_MEASURES[measure][0])
    values = figures.bar_values(tmp_path, measure, "1", "cluster", figures.bar_methods(figure))
    means = values.groupby("method")["values"].mean()
    assert means["CMVE"] == pytest.approx(0.4) and means["CQR"] == pytest.approx(0.3) and means["MVE"] == pytest.approx(1.0)

    drawn = []
    monkeypatch.setattr(figures, "save", lambda fig, *rest: drawn.append(fig) or [])
    figures.bars_figure(tmp_path, f"{measure}_1", "cluster")
    (ax,) = drawn[0].axes
    legend = ax.get_legend()
    assert [text.get_text() for text in legend.get_texts()] == list(SEVEN) and legend._ncols == 7
    bars = dict(zip(SEVEN, ax.containers, strict=True))
    assert all(bar.get_hatch() for label in SEVEN[:5] for bar in bars[label])
    assert not any(bar.get_hatch() for label in SEVEN[5:] for bar in bars[label])
    assert bars["CMVE"][0].get_facecolor() == bars["MVE"][0].get_facecolor()
    assert bars["CQR"][0].get_facecolor() == bars["QR"][0].get_facecolor()
    assert [(patch.get_hatch() or "") != "" for patch in legend.get_patches()] == [True] * 5 + [False] * 2
    drawn[0].canvas.draw()
    box = legend.get_window_extent().transformed(ax.transData.inverted())
    tops = [bar.get_height() for bar in ax.patches] + [line.get_ydata().max() for line in ax.lines]
    assert box.y0 > max(tops)


def test_the_bar_charts_of_the_adme_datasets_are_drawn_as_those_of_the_other_datasets():
    for measure in ("spmn", "auce", "ence", "nll"):
        assert figures.bar_styles(FIGURES[f"{measure}_2"]) == figures.bar_styles(FIGURES[f"{measure}_1"])  # uncalibrated hatched, calibrated plain
    assert FIGURES["auce_2"].legend_row and FIGURES["rmse_2"].legend_row


def test_the_rmse_of_every_dataset_in_two_panels(tmp_path, monkeypatch):
    import yaml

    figure = FIGURES["rmse-15-datasets"]
    every = [*figures.BAR_GROUPS["1"], *figures.BAR_GROUPS["2"]]
    assert sorted(figures.BAR_GROUPS["all"]) == sorted(every) and len(figures.figure_datasets("rmse-15-datasets")) == 15
    # in the order of the dataset table of the manuscript, which has the model of all targets of QM9
    # (the charts show the model of one) and the dataset of the noise study (not in the charts)
    rows = yaml.safe_load((Path(__file__).parents[1] / "config" / "table.yaml").read_text())["rows"]
    table = ["qm9_dipole" if row["dataset"] == "qm9" else row["dataset"] for row in rows if row["dataset"] != "enthalpy_noise"]
    assert figures.figure_datasets("rmse-15-datasets") == table
    assert figures.bar_methods(figure) == SEVEN[:5] and figures.metric_table("rmse-15-datasets") == "sigma"

    sigma_table(tmp_path, "rmse", "all")
    saved = []
    monkeypatch.setattr(figures, "save", lambda fig, root, name, numbers, scheme: saved.append((fig, numbers)) or [])
    figures.bars_figure(tmp_path, "rmse-15-datasets", "cluster")
    fig, numbers = saved[0]
    titles = [title for title, _, _ in figures.BAR_GROUPS["all"]]
    assert list(dict.fromkeys(numbers["label"])) == titles
    assert numbers.groupby("label")["values"].mean().tolist() == pytest.approx([1.0] * 15)  # normalized per dataset
    # Fifteen datasets in one row are too crowded on a page: two panels, in a figure
    # that is narrower than the charts of one panel, so that its text is larger in print.
    top, bottom = fig.axes
    assert [tick.get_text() for tick in top.get_xticklabels()] == titles[:8]
    assert [tick.get_text() for tick in bottom.get_xticklabels()] == titles[8:]
    assert top.get_ylim() == bottom.get_ylim()
    assert fig.get_figwidth() <= 10
    (legend,) = fig.legends  # one legend for both panels, in a row above them
    assert [text.get_text() for text in legend.get_texts()] == list(SEVEN[:5]) and legend._ncols == 5
    assert top.get_legend() is None and bottom.get_legend() is None
    fig.canvas.draw()
    assert legend.get_window_extent().y0 > top.get_window_extent().y1  # above the upper panel, not over its bars
    for panel in (top, bottom):
        boxes = [tick.get_window_extent() for tick in panel.get_xticklabels()]
        gaps = [right.x0 - left.x1 for left, right in zip(boxes, boxes[1:])]
        assert min(gaps) > 0.5 * min(box.height for box in boxes)  # the names stand well apart


def test_the_names_of_the_datasets_in_the_figures():
    names = {dataset: title for group in (*figures.GROUPS.values(), *figures.BAR_GROUPS.values()) for title, dataset, _ in group}
    assert names["freesolv"] == "FreeSolv" and names["mdr1_mdck_er"] == "ER"
    titles = {title for group in (*figures.GROUPS.values(), *figures.BAR_GROUPS.values()) for title, _, _ in group}
    assert not titles & {"Freesolv", "MDR1-MDCK ER"}


def test_a_figure_is_written_as_pdf_png_and_svg_with_its_numbers(tmp_path):
    def draw():
        plt = figures.use_original_style()
        fig, ax = plt.subplots()
        ax.plot([0, 1], [0, 1], label="QR")
        ax.fill_between([0, 1], [0, 0.5], [0.5, 1], alpha=0.3)
        ax.set_xlabel("Expected CDF")
        ax.legend()
        return figures.save(fig, tmp_path, "example", pd.DataFrame({"x": [0, 1]}), "cluster")

    files = draw()
    assert [path.name for path in files] == ["example.pdf", "example.png", "example.svg", "example.csv"]
    assert all(path.parent == tmp_path / "figures" / "cluster" and path.stat().st_size > 0 for path in files)
    first = files[2].read_text()
    assert "Expected CDF" in first  # the text stays text, to be edited in a drawing program
    draw()
    assert files[2].read_text() == first  # nothing of the moment of writing in the file


# --- forest plots: one row per dataset, the mean of each method and its interval ----------------

LANES = ("Ensemble", "Dropout", "Evidential", "MVE", "QR", "CMVE", "CQR")


def forest_table(tmp_path):
    """A metric table with every measure of the forest plots, for every dataset, and the settings of the analysis."""
    import shutil

    kinds = [("dropout", "raw", 1.0), ("ensemble", "raw", 1.2), ("mve", "raw", 0.9), ("evidential", "raw", 1.4)]
    kinds += [("quantile", "raw", 1.0), ("mve", "conformal", 0.3), ("quantile", "conformal", 0.2), ("mve", "scaled", 7.0)]
    rows = []
    for position, (_, dataset, _) in enumerate(figures.BAR_GROUPS["all"]):
        for method, kind, value in kinds:
            for repeat in range(3):
                number = (1 + position) * (value + 0.1 * repeat)
                measures = {column: number for column, _, _ in figures.BAR_MEASURES.values()}
                rows.append({"dataset": dataset, "target": "y", "repeat": repeat, "protocol": "exchangeable", "draw": 0, "method": method, "calibration": kind} | measures)
    (tmp_path / figures.results_dir("cluster")).mkdir(parents=True)
    pd.DataFrame(rows).to_csv(tmp_path / figures.results_dir("cluster") / "metrics_sigma.csv", index=False)
    (tmp_path / "config").mkdir()
    shutil.copy(Path(__file__).parents[1] / "config" / "analysis.yaml", tmp_path / "config" / "analysis.yaml")


def test_the_forest_plots_are_drawn_from_the_metric_table_of_every_dataset():
    for name, measures, methods in (("rmse-spmn", ("rmse", "spmn"), SEVEN[:5]), ("calibration", ("auce", "ence", "nll"), LANES)):
        figure = FIGURES[name]
        assert isinstance(figure, figures.Forest) and figure.measures == measures and figure.methods == methods
        assert figures.metric_table(name) == "sigma" and not figures.reads_predictions(name)
        assert sorted(figures.figure_datasets(name)) == sorted(figures.TABLE_ORDER)


def test_the_rows_of_a_forest_plot_are_the_datasets_from_the_largest_to_the_smallest():
    sizes = pd.read_csv(Path(__file__).parents[1] / "data" / "reports" / "cleanup_summary.csv", index_col="dataset")["data_points"]
    expected = sorted(figures.TABLE_ORDER, key=lambda dataset: -sizes[dataset])
    assert list(figures.SIZE_ORDER) == expected
    assert [dataset for _, dataset, _ in figures.forest_panels()] == expected
    assert set(figures.RMSE_UNITS) == set(figures.TABLE_ORDER)  # what the value 1.0 of the normalized RMSE is, in each


def test_bar_values_as_measured_and_refusing_values_that_are_not_finite(tmp_path):
    forest_table(tmp_path)
    plain = figures.bar_values(tmp_path, "rmse", "all", "cluster", SEVEN[:5], normalize=False)
    first = figures.BAR_GROUPS["all"][0][0]
    assert plain[plain["label"] == first].groupby("method")["values"].mean()["Evidential"] == pytest.approx(1.5)
    table = pd.read_csv(tmp_path / figures.results_dir("cluster") / "metrics_sigma.csv")
    table.loc[(table["method"] == "evidential") & (table["repeat"] == 0), "ence"] = np.nan
    table.to_csv(tmp_path / figures.results_dir("cluster") / "metrics_sigma.csv", index=False)
    assert (figures.bar_values(tmp_path, "ence", "all", "cluster", LANES)["values"] == 0).any()  # the bar charts, as before
    with pytest.raises(ValueError, match="not finite"):
        figures.bar_values(tmp_path, "ence", "all", "cluster", LANES, strict=True)


def test_the_last_row_of_a_forest_plot_is_the_mean_over_the_datasets_in_each_repeat(tmp_path):
    forest_table(tmp_path)
    names, cube = figures.forest_values(tmp_path, "spmn", "cluster", SEVEN[:5])
    assert names == [title for title, _, _ in figures.forest_panels()] and cube.shape == (15, 3, 5)
    rows = figures.forest_rows(names, cube, SEVEN[:5])
    assert list(dict.fromkeys(rows["dataset"])) == [*names, "Mean"] and len(rows) == 16 * 5
    mean = rows[(rows["dataset"] == "Mean") & (rows["method"] == "Dropout")].iloc[0]
    per_repeat = cube[:, :, SEVEN.index("Dropout")].mean(axis=0)
    expected, half_width = figures.mean_and_interval(per_repeat[:, None])
    assert mean["mean"] == pytest.approx(expected[0]) and mean["half_width"] == pytest.approx(half_width[0])
    assert per_repeat.tolist() == pytest.approx([8 * (1.0 + 0.1 * repeat) for repeat in range(3)])


def drawn_forest(tmp_path, monkeypatch, name):
    import matplotlib

    forest_table(tmp_path)
    saved = []
    monkeypatch.setattr(figures, "save", lambda fig, root, name, numbers, scheme: saved.append((fig, numbers)) or [])
    figures.use_original_style()
    before = dict(matplotlib.rcParams)
    figures.draw_figure(tmp_path, name, "cluster")
    assert dict(matplotlib.rcParams) == before  # the style of these figures is not left for the next one
    return saved[0]


def test_the_forest_plot_of_the_rmse_and_the_rank_correlation(tmp_path, monkeypatch):
    fig, numbers = drawn_forest(tmp_path, monkeypatch, "rmse-spmn")
    assert tuple(fig.get_size_inches()) == pytest.approx((7.0, 4.55))  # the width of a two-column page
    text, *panels = fig.axes
    written = [item.get_text() for item in text.texts]
    names = [title for title, _, _ in figures.forest_panels()]
    assert [word for word in written if word in names] == names and {"Dataset", "RMSE at 1.0", "Mean"} <= set(written)
    assert "kcal/mol/atom" in written and "% bound" in written  # the unit of what 1.0 stands for
    headings = [item.get_text() for panel in panels for item in panel.texts]
    assert headings == ["(a) Normalized RMSE", "(b) Uncertainty–error rank correlation"]
    (legend,) = fig.legends
    assert [item.get_text() for item in legend.get_texts()] == ["Ensemble", "Dropout", "Evidential", "MVE", "QR (68.27%)"]
    assert set(numbers["measure"]) == {"rmse", "spmn", "rmse_at_1.0"}
    scale = numbers[numbers["measure"] == "rmse_at_1.0"].set_index("dataset")
    position = names.index("QM7")
    assert scale.loc["QM7", "mean"] == pytest.approx((1 + [d for _, d, _ in figures.BAR_GROUPS["all"]].index("qm7")) * 1.2)
    assert scale.loc["QM7", "unit"] == "kcal/mol/atom" and position == list(figures.SIZE_ORDER).index("qm7")
    rmse = numbers[(numbers["measure"] == "rmse") & (numbers["dataset"] != "Mean")]
    assert rmse.groupby("dataset")["mean"].mean().tolist() == pytest.approx([1.0] * 15)  # normalized per dataset


def test_the_forest_plot_of_the_calibration_measures(tmp_path, monkeypatch):
    from matplotlib.colors import to_hex

    fig, numbers = drawn_forest(tmp_path, monkeypatch, "calibration")
    assert tuple(fig.get_size_inches()) == pytest.approx((7.0, 6.9))
    text, *panels = fig.axes
    headings = [item.get_text() for panel in panels for item in panel.texts]
    assert headings == ["(a) Miscalibration area", "(b) ENCE", "(c) Negative log likelihood"]
    # The largest values are far from the others: nearly linear axes near zero, logarithmic far from it.
    assert [panel.get_xscale() for panel in panels] == ["linear", "asinh", "asinh"]
    (legend,) = fig.legends
    labels = [item.get_text() for item in legend.get_texts()]
    assert labels == ["Ensemble", "Dropout", "Evidential", "MVE", "QR (68.27%)", "CMVE", "CQR (68.27%)"]
    markers = {label: container.lines[0] for label, container in zip(LANES, panels[0].containers, strict=True)}
    for calibrated, counterpart in (("CMVE", "MVE"), ("CQR", "QR")):  # filled circles in the color of the uncalibrated method, which is open
        assert markers[calibrated].get_markerfacecolor() == markers[calibrated].get_markeredgecolor() == markers[counterpart].get_markeredgecolor()
        assert to_hex(markers[counterpart].get_markerfacecolor()) == "#ffffff"
    assert all(to_hex(markers[label].get_markerfacecolor()) == "#ffffff" for label in SEVEN[:5])  # every uncalibrated method is open
    colors = {"Dropout": "#0072b2", "Ensemble": "#d55e00", "MVE": "#009e73", "Evidential": "#56b4e9", "QR": "#e69f00"}  # of the method, wherever it is
    assert {label: to_hex(markers[label].get_color()) for label in SEVEN[:5]} == colors
    assert set(numbers["measure"]) == {"auce", "ence", "nll"} and set(numbers["method"]) == set(LANES)
    assert len(numbers) == 3 * 16 * 7


# --- the curves of six selected datasets, for the main text ----------------------------------------

SELECTED = ("enamine", "ld50", "lipo", "solubility", "clearance", "freesolv")
RAW_METHODS = ("Ensemble", "Dropout", "Evidential", "MVE", "QR")


def test_the_selected_figures_are_the_raw_methods_on_six_datasets_from_the_largest_to_the_smallest():
    assert [dataset for _, dataset, _ in figures.GROUPS["selected"]] == list(SELECTED)
    assert [figures.SIZE_ORDER.index(dataset) for dataset in SELECTED] == sorted(figures.SIZE_ORDER.index(dataset) for dataset in SELECTED)
    assert figures.SELECTED_METHODS == RAW_METHODS  # the confidence curves show no calibrated method
    for name in ("rmse_selected", "cal_selected"):
        assert figures.figure_datasets(name) == list(SELECTED) and figures.reads_predictions(name)
    assert figures.metric_table("rmse_selected") is None  # QR is ranked by its interval width, from the predictions
    assert figures.metric_table("cal_selected") == "interval"  # QR at the levels its models were trained at


def drawn_selected(monkeypatch, name):
    """Draw a selected figure from made-up curves. Return the figure, its numbers and the requests for curves."""
    requests, saved = [], []

    def curves(root, kind, dataset, target, labels, levels, scheme):
        requests.append((kind, dataset, tuple(labels), dict(levels)))
        points = len(figures.CUTOFFS if kind == "rmse" else figures.LEVELS)
        base = np.linspace(1.0, 0.2, points) if kind == "rmse" else np.linspace(0.0, 1.0, points)
        return {label: base + 0.01 * np.arange(3)[:, None] + 0.02 * position for position, label in enumerate(labels)}

    def coverage(root, group, scheme, methods=None):
        requests.append(("coverage", tuple(methods)))
        rows = [(title, label, 1 - nominal, nominal, repeat, nominal - 0.05 + 0.01 * repeat) for title, _, _ in figures.GROUPS[group] for label in methods for nominal in (0.2, 0.5, 0.9) for repeat in range(3)]
        return pd.DataFrame(rows, columns=["panel", "method", "alpha", "nominal", "repeat", "coverage"])

    def conformalized(root, dataset, target, scheme):
        requests.append(("conformalized", dataset))
        return np.linspace(0.0, 1.0, len(figures.LEVELS)) + 0.01 * np.arange(3)[:, None]

    monkeypatch.setattr(figures, "panel_curves", curves)
    monkeypatch.setattr(figures, "conformalized_curve", conformalized)
    monkeypatch.setattr(figures, "coverage_values", coverage)
    monkeypatch.setattr(figures, "dataset_sizes", lambda root: {"enamine": 49699, "ld50": 7342, "lipo": 4200, "solubility": 2173, "clearance": 1245, "freesolv": 642} | {dataset: 1000 + position for position, dataset in enumerate(figures.SIZE_ORDER) if dataset not in ("enamine", "ld50", "lipo", "solubility", "clearance", "freesolv")})
    monkeypatch.setattr(figures, "load_analysis", lambda root: {"sigma_alpha": 0.3173})
    monkeypatch.setattr(figures, "save", lambda fig, root, name, numbers, scheme: saved.append((fig, numbers)) or [])
    figures.use_original_style()
    import matplotlib

    before = dict(matplotlib.rcParams)
    figures.draw_figure(Path("."), name, "cluster")
    assert dict(matplotlib.rcParams) == before  # the style of these figures is not left for the next one
    return *saved[0], requests


def test_the_confidence_curves_of_the_selected_datasets_rank_qr_by_its_interval_width(monkeypatch):
    fig, numbers, requests = drawn_selected(monkeypatch, "rmse_selected")
    assert [request[1] for request in requests] == list(SELECTED)
    assert all(kind == "rmse" and labels == RAW_METHODS and levels == {"QR": 0.3173} for kind, _, labels, levels in requests)
    assert fig.get_size_inches().tolist() == [7.0, 4.5]
    assert fig.axes[0].get_subplotspec().get_gridspec().get_geometry() == (2, 3)
    assert [ax.get_title(loc="left") for ax in fig.axes] == ["(a) Enamine (49,699)", "(b) LD50 (7,342)", "(c) Lipo (4,200)", "(d) Solubility (2,173)", "(e) Clearance (1,245)", "(f) FreeSolv (642)"]
    assert set(numbers["method"]) == set(RAW_METHODS) and set(numbers["panel"]) == {"Enamine", "LD50", "Lipo", "Solubility", "Clearance", "FreeSolv"}
    assert list(numbers.columns) == ["panel", "method", "x", "mean", "half_width"]  # as in the other figures of curves
    assert len(numbers) == 6 * 5 * len(figures.CUTOFFS)
    assert [ax.get_xlabel() for ax in fig.axes] == ["", "", "", *["Confidence percentile"] * 3]  # under the last row only
    assert [ax.get_ylabel() for ax in fig.axes] == ["RMSE", "", "", "RMSE", "", ""]  # beside the first column only


def test_the_calibration_curve_of_qr_is_made_of_its_trained_levels(monkeypatch):
    fig, numbers, requests = drawn_selected(monkeypatch, "cal_selected")
    curves = [request for request in requests if request[0] not in ("coverage", "conformalized")]
    assert curves and all(kind == "cal" and labels == ("Ensemble", "Dropout", "Evidential", "MVE") and levels == {} for kind, _, labels, levels in curves)
    assert ("coverage", ("QR", "CQR")) in requests  # the two quantile methods are read at the levels of their models
    qr = numbers[(numbers["method"] == "QR") & (numbers["panel"] == "LD50")]
    assert qr["x"].tolist() == pytest.approx([0.2, 0.5, 0.9])  # the levels of its models and nothing else: no corners added
    assert qr["mean"].tolist() == pytest.approx([0.2 - 0.04, 0.5 - 0.04, 0.9 - 0.04])  # the coverage there, as the intervals give it
    assert len(numbers[(numbers["method"] == "MVE") & (numbers["panel"] == "LD50")]) == len(figures.LEVELS)
    assert len(numbers[(numbers["method"] == "CMVE") & (numbers["panel"] == "LD50")]) == len(figures.LEVELS)  # a curve, not markers
    cqr = numbers[(numbers["method"] == "CQR") & (numbers["panel"] == "LD50")]
    assert cqr["x"].tolist() == pytest.approx([0.2, 0.5, 0.9])
    assert fig.get_size_inches().tolist() == [7.0, 5.1]
    assert all(ax.get_aspect() == 1 for ax in fig.axes)  # square panels, the diagonal is at 45 degrees


def test_the_quantile_methods_are_markers_with_error_bars_and_the_others_curves_with_a_band_in_the_calibration_curves(monkeypatch):
    from matplotlib.collections import PolyCollection

    fig, _, _ = drawn_selected(monkeypatch, "cal_selected")
    for ax in fig.axes:
        assert sum(isinstance(collection, PolyCollection) for collection in ax.collections) == 5  # a band for each method but QR and CQR
        by_label = {container.get_label(): container for container in ax.containers}
        assert set(by_label) == {"QR", "CQR"} and all(container.has_yerr for container in by_label.values())
        for label, container in by_label.items():
            assert container.lines[0].get_marker() == "o" and container.lines[0].get_xdata().tolist() == pytest.approx([0.2, 0.5, 0.9])


def test_uncalibrated_methods_are_dashed_with_open_circles_and_calibrated_ones_solid_with_filled_circles(monkeypatch):
    from matplotlib.colors import to_hex

    fig, _, _ = drawn_selected(monkeypatch, "cal_selected")
    ax = fig.axes[0]
    lines = {line.get_label(): line for line in ax.lines}
    assert {label: lines[label].get_linestyle() for label in ("Ensemble", "Dropout", "Evidential", "MVE")} == dict.fromkeys(("Ensemble", "Dropout", "Evidential", "MVE"), "--")
    assert lines["CMVE"].get_linestyle() == "-" and lines["CMVE"].get_marker() in ("None", "", None)
    by_label = {container.get_label(): container.lines[0] for container in ax.containers}
    assert by_label["QR"].get_linestyle() == "--" and to_hex(by_label["QR"].get_markerfacecolor()) == "#ffffff"
    assert by_label["CQR"].get_linestyle() == "-" and by_label["CQR"].get_markerfacecolor() == by_label["CQR"].get_markeredgecolor()
    assert by_label["CMVE" if "CMVE" in by_label else "CQR"].get_color() == figures.FOREST_COLORS["QR"]  # a calibrated method has the color of its counterpart
    assert lines["CMVE"].get_color() == figures.FOREST_COLORS["MVE"]


def test_the_diagonal_of_perfect_calibration_is_black_and_dotted(monkeypatch):
    fig, _, _ = drawn_selected(monkeypatch, "cal_selected")
    for ax in fig.axes:
        (diagonal,) = [line for line in ax.lines if list(line.get_xdata()) == [0, 1] and list(line.get_ydata()) == [0, 1]]
        assert diagonal.get_color() == "black" and diagonal.get_linestyle() == ":"


def test_every_confidence_curve_of_the_selected_datasets_is_dashed_because_none_is_calibrated(monkeypatch):
    fig, _, _ = drawn_selected(monkeypatch, "rmse_selected")
    for ax in fig.axes:
        assert [line.get_linestyle() for line in ax.lines] == ["--"] * 5


def test_the_calibration_curve_of_cmve_is_the_coverage_of_its_conformalized_normal_interval(monkeypatch):
    errors = np.array([0.5, 1.0, 1.5, 2.0, 0.1, 0.9, 1.6, 3.0])  # four molecules to calibrate on, four to test on
    table = pd.DataFrame({"id": range(8), "y": errors, "mve_mean": 0.0, "mve_var": 1.0})
    calibration = np.array([True] * 4 + [False] * 4)
    monkeypatch.setattr(figures, "load_analysis", lambda root: {"redraws": 1})
    monkeypatch.setattr(figures, "load_training", lambda root: {"repeats": 2})
    monkeypatch.setattr(figures, "target_table", lambda root, dataset, target, repeat, scheme: table)
    monkeypatch.setattr(figures, "draws", lambda table, protocol, redraws, name: [(0, calibration, ~calibration)])
    curve = figures.conformalized_curve(Path("."), "enamine", None, "cluster")
    assert curve.shape == (2, len(LEVELS))
    # level 0.5: z = 0.6745, scores |e| - z, the 3rd smallest of 4 is 0.8255, so the half width is 1.5 and two of four test errors are within it
    assert curve[0][50] == pytest.approx(0.5)
    # level 0.9: the calibration set is too small for it, so the interval is infinite and holds every molecule
    assert curve[0][90] == pytest.approx(1.0)
    assert curve[:, 0].tolist() == [0.0, 0.0] and curve[:, -1].tolist() == [1.0, 1.0]  # the ends of every curve


def test_the_legend_of_the_confidence_curves_gives_the_nominal_coverage_of_qr_as_in_the_forest_plots(monkeypatch):
    fig, numbers, _ = drawn_selected(monkeypatch, "rmse_selected")
    legend = [text.get_text() for text in fig.legends[0].get_texts()]
    assert legend == ["Ensemble", "Dropout", "Evidential", "MVE", "QR (68.27%)"]
    assert set(numbers["method"]) == set(RAW_METHODS)  # the numbers keep the names of the methods


def test_the_legend_of_the_calibration_curves_has_no_single_level_for_qr(monkeypatch):
    fig, _, _ = drawn_selected(monkeypatch, "cal_selected")
    assert [text.get_text() for text in fig.legends[0].get_texts()] == ["Ensemble", "Dropout", "Evidential", "MVE", "QR", "CMVE", "CQR"]  # no single level for QR and CQR: they span the levels of their models


# --- the calibration residuals of MVE, CMVE, QR and CQR on the six selected datasets ---------------------

RESIDUAL_METHODS = ("MVE", "QR", "CMVE", "CQR")
RESIDUAL_SOURCES = {"MVE": ("mve", "raw"), "QR": ("quantile", "raw"), "CMVE": ("mve", "conformal"), "CQR": ("quantile", "conformal")}
OFFSET = {"MVE": -0.10, "QR": -0.20, "CMVE": 0.0, "CQR": 0.01}  # made-up difference between observed and nominal coverage


def drawn_residuals(monkeypatch):
    """Draw the residual figure from made-up coverages. Return the figure, its numbers and the requests."""
    requests, saved = [], []

    def coverage(root, group, scheme, methods=None):
        requests.append((group, dict(methods)))
        rows = [
            (title, label, 1 - nominal, nominal, repeat, nominal + OFFSET[label] + 0.01 * (repeat - 1))
            for title, _, _ in figures.GROUPS[group]
            for label in methods
            for nominal in (0.2, 0.5, 0.9)
            for repeat in range(3)
        ]
        return pd.DataFrame(rows, columns=["panel", "method", "alpha", "nominal", "repeat", "coverage"])

    monkeypatch.setattr(figures, "coverage_values", coverage)
    monkeypatch.setattr(figures, "dataset_sizes", lambda root: {"enamine": 49699, "ld50": 7342, "lipo": 4200, "solubility": 2173, "clearance": 1245, "freesolv": 642})
    monkeypatch.setattr(figures, "save", lambda fig, root, name, numbers, scheme: saved.append((fig, numbers)) or [])
    figures.use_original_style()
    import matplotlib

    before = dict(matplotlib.rcParams)
    figures.draw_figure(Path("."), "cal_residual_selected", "cluster")
    assert dict(matplotlib.rcParams) == before  # the style of this figure is not left for the next one
    return *saved[0], requests


def test_the_residual_figure_is_registered_for_the_six_selected_datasets_and_reads_the_interval_table():
    assert figures.figure_datasets("cal_residual_selected") == list(SELECTED)
    assert figures.metric_table("cal_residual_selected") == "interval" and figures.reads_predictions("cal_residual_selected")


def test_the_residuals_are_the_observed_minus_the_nominal_coverage_at_the_levels_of_each_method(monkeypatch):
    _, numbers, requests = drawn_residuals(monkeypatch)
    assert requests == [("selected", RESIDUAL_SOURCES)]
    assert list(numbers.columns) == ["panel", "method", "x", "mean", "half_width"]
    assert set(numbers["method"]) == set(RESIDUAL_METHODS) and len(numbers) == 6 * 4 * 3
    mve = numbers[(numbers["method"] == "MVE") & (numbers["panel"] == "Lipo")]
    assert mve["x"].tolist() == pytest.approx([0.2, 0.5, 0.9])  # the levels, with no corner points: the residual is 0 there
    assert mve["mean"].tolist() == pytest.approx([OFFSET["MVE"]] * 3)  # the 3 repeats are -0.01, 0, +0.01 around the offset
    assert mve["half_width"].tolist() == pytest.approx([0.0248] * 3, abs=1e-3)  # t(0.975, 2) * 0.01 / sqrt(3)


def test_the_residual_figure_is_a_grid_of_six_panels_with_the_labels_of_the_forest_plots(monkeypatch):
    fig, _, _ = drawn_residuals(monkeypatch)
    assert fig.get_size_inches().tolist() == [7.0, 4.5]
    assert fig.axes[0].get_subplotspec().get_gridspec().get_geometry() == (2, 3)
    assert [ax.get_title(loc="left") for ax in fig.axes] == ["(a) Enamine (49,699)", "(b) LD50 (7,342)", "(c) Lipo (4,200)", "(d) Solubility (2,173)", "(e) Clearance (1,245)", "(f) FreeSolv (642)"]
    assert [ax.get_xlabel() for ax in fig.axes] == ["", "", "", *["Nominal coverage"] * 3]
    assert [ax.get_ylabel() for ax in fig.axes] == ["Observed − nominal coverage", "", "", "Observed − nominal coverage", "", ""]
    assert [text.get_text() for text in fig.legends[0].get_texts()] == list(RESIDUAL_METHODS)


def test_every_panel_has_a_dotted_line_at_zero_and_the_same_range_that_holds_all_the_data(monkeypatch):
    fig, numbers, _ = drawn_residuals(monkeypatch)
    low, high = (numbers["mean"] - numbers["half_width"]).min(), (numbers["mean"] + numbers["half_width"]).max()
    for ax in fig.axes:
        zero = [line for line in ax.lines if line.get_linestyle() == ":" and list(line.get_ydata()) == [0, 0]]
        assert len(zero) == 1 and zero[0].get_color() == "black"
        assert ax.get_ylim() == fig.axes[0].get_ylim()  # shared, so the panels can be compared
        assert ax.get_ylim()[0] <= low and ax.get_ylim()[1] >= high  # nothing is cut off


def test_raw_methods_have_open_markers_on_dashed_lines_and_conformalized_ones_filled_markers_on_solid_lines(monkeypatch):
    fig, _, _ = drawn_residuals(monkeypatch)
    handles = dict(zip(RESIDUAL_METHODS, fig.legends[0].legend_handles))
    for label, handle in handles.items():
        base = {"CMVE": "MVE", "CQR": "QR"}.get(label, label)
        assert handle.get_color() == figures.FOREST_COLORS[base]  # a method and its conformalized version share the color
        raw = label in ("MVE", "QR")
        assert handle.get_linestyle() == ("--" if raw else "-")
        assert (handle.get_markerfacecolor() == figures.FOREST_COLORS[base]) == (not raw)
    assert len(fig.axes[0].containers) == 4  # an error bar per method


# --- the axes of the figures of the selected datasets are boxed, as in the original figures ----------------


def test_the_panels_of_the_selected_figures_are_boxed_as_in_the_original_figures(monkeypatch):
    drawn = [drawn_selected(monkeypatch, "rmse_selected")[0], drawn_selected(monkeypatch, "cal_selected")[0], drawn_residuals(monkeypatch)[0]]
    for fig in drawn:
        for ax in fig.axes:
            assert all(spine.get_visible() for spine in ax.spines.values())  # the forest plots are open; these are not


def test_the_axes_of_the_calibration_curves_are_named_as_the_coverage_they_show(monkeypatch):
    fig, _, _ = drawn_selected(monkeypatch, "cal_selected")  # the fraction inside a central interval, as in the residual figure
    assert [ax.get_xlabel() for ax in fig.axes] == ["", "", "", *["Nominal coverage"] * 3]
    assert [ax.get_ylabel() for ax in fig.axes] == ["Observed coverage", "", "", "Observed coverage", "", ""]


def test_the_confidence_curves_of_the_selected_datasets_span_the_whole_confidence_percentile_axis(monkeypatch):
    fig, _, _ = drawn_selected(monkeypatch, "rmse_selected")
    for ax in fig.axes:
        assert ax.get_xlim() == (0.0, 1.0)  # the curves stop at 0.98, the axis goes to 1.0
        assert list(ax.get_xticks()) == pytest.approx([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])


def quantile_table(n=400, seed=0):
    rng = np.random.default_rng(seed)
    half = rng.uniform(0.05, 1.5, n)
    centre = rng.normal(0, 1, n)
    return pd.DataFrame({"y": centre + rng.normal(0, 0.6, n), "quantile_0.3173_lower": centre - half, "quantile_0.3173_upper": centre + half}), np.arange(n) % 2 == 0


def test_a_pair_of_quantile_bounds_in_the_wrong_order_gives_the_same_outputs_as_in_the_right_order():
    table, calibration = quantile_table()
    inverted = table.copy()
    flipped = np.arange(len(table)) % 6 == 0
    inverted.loc[flipped, ["quantile_0.3173_lower", "quantile_0.3173_upper"]] = table.loc[flipped, ["quantile_0.3173_upper", "quantile_0.3173_lower"]].to_numpy()
    ordered, wrong_way = figures.quantile_outputs(table, calibration, 0.3173), figures.quantile_outputs(inverted, calibration, 0.3173)
    for label in ("QR", "CQR"):
        for expected, found in zip(ordered[label], wrong_way[label]):
            assert found == pytest.approx(expected, rel=1e-12, nan_ok=True)


def test_the_outputs_have_the_standard_deviation_to_rank_by_and_the_variance_that_follows_from_it():
    table, calibration = quantile_table()
    table["y"] = (table["quantile_0.3173_lower"] + table["quantile_0.3173_upper"]) / 2  # no error: every score is minus the half-width, the shift is negative
    outputs = figures.quantile_outputs(table, calibration, 0.3173)
    z = figures.normal_quantile(1 - 0.3173)
    half = ((table["quantile_0.3173_upper"] - table["quantile_0.3173_lower"]) / 2).to_numpy()
    prediction, variance, uncertainty = outputs["QR"]
    assert uncertainty == pytest.approx(half / z) and variance == pytest.approx((half / z) ** 2)
    prediction, variance, uncertainty = outputs["CQR"]
    assert (uncertainty < 0).any() and (uncertainty > 0).any()  # the narrowest intervals are narrowed past nothing
    assert np.array_equal(variance, np.maximum(uncertainty, 0) ** 2)  # an empty interval has no variance, and is not wide
    assert np.array_equal(np.argsort(uncertainty, kind="stable"), np.argsort(half, kind="stable"))  # the same ranking as QR


def test_every_method_gives_its_standard_deviation_with_its_variance():
    table, calibration = quantile_table()
    table["mve_mean"], table["mve_var"] = 0.0, np.linspace(0.5, 2.0, len(table))
    outputs = figures.method_outputs(table, calibration, ("MVE", "QR", "CQR"), {"QR": 0.3173, "CQR": 0.3173})
    prediction, variance, uncertainty = outputs["MVE"]
    assert uncertainty == pytest.approx(np.sqrt(variance)) and len(outputs["QR"]) == len(outputs["CQR"]) == 3


def test_the_confidence_curve_of_cqr_ranks_by_the_signed_standard_deviation(monkeypatch, tmp_path):
    table, _ = quantile_table(n=600)
    table["id"] = [f"m{i}" for i in range(len(table))]
    table["subset"] = 0
    table["y"] = (table["quantile_0.3173_lower"] + table["quantile_0.3173_upper"]) / 2 + np.random.default_rng(1).normal(0, 0.05, len(table))
    monkeypatch.setattr(figures, "target_table", lambda *args: table)
    monkeypatch.setattr(figures, "load_analysis", lambda root: {"redraws": 1})
    monkeypatch.setattr(figures, "load_training", lambda root: {"repeats": 1})
    curve = figures.panel_curves(tmp_path, "rmse", "example", None, ("CQR",), {"CQR": 0.3173}, "random")["CQR"][0]
    _, calibration, test = next(figures.draws(table, "exchangeable", 1, "example/repeat_0"))
    y, lower, upper = table["y"].to_numpy(), table["quantile_0.3173_lower"].to_numpy(), table["quantile_0.3173_upper"].to_numpy()
    shift = figures.conformal_quantile(np.maximum(lower - y, y - upper)[calibration], 0.3173)
    width = (upper - lower) / 2 + shift  # negative where the shift empties the interval
    assert (width[test] < 0).any()
    expected = figures.confidence_curve(y[test], ((lower + upper) / 2)[test], width[test])
    assert curve == pytest.approx(expected)


# --- the figures of the original style follow the rules of the main text -----------------------------


def drawn_curves(monkeypatch, name):
    """Draw a figure of curves in the original style from made-up curves. Return the figure and its numbers."""
    saved = []

    def curves(root, kind, dataset, target, labels, levels, scheme):
        points = len(figures.CUTOFFS if kind == "rmse" else figures.LEVELS)
        base = np.linspace(1.0, 0.2, points) if kind == "rmse" else np.linspace(0.0, 1.0, points)
        return {label: base + 0.01 * np.arange(3)[:, None] + 0.02 * position for position, label in enumerate(labels)}

    def coverage(root, group, scheme, methods=None):
        rows = [(title, label, 1 - nominal, nominal, repeat, nominal - 0.05 + 0.01 * repeat) for title, _, _ in figures.GROUPS[group] for label in (methods or figures.COVERAGE_METHODS) for nominal in (0.2, 0.5, 0.9) for repeat in range(3)]
        return pd.DataFrame(rows, columns=["panel", "method", "alpha", "nominal", "repeat", "coverage"])

    monkeypatch.setattr(figures, "panel_curves", curves)
    monkeypatch.setattr(figures, "coverage_values", coverage)
    monkeypatch.setattr(figures, "conformalized_curve", lambda root, dataset, target, scheme: np.linspace(0.0, 1.0, len(figures.LEVELS)) + 0.01 * np.arange(3)[:, None])
    monkeypatch.setattr(figures, "load_analysis", lambda root: {"sigma_alpha": 0.3173})
    monkeypatch.setattr(figures, "save", lambda fig, root, name, numbers, scheme: saved.append((fig, numbers)) or [])
    figures.draw_figure(Path("."), name, "cluster")
    return saved[0]


@pytest.mark.parametrize("name", ["rmse_qm9_co_training", "cal_qm9_co_training"])
def test_the_curves_of_the_12_qm9_targets_are_four_rows_of_three_panels(monkeypatch, name):
    fig, _ = drawn_curves(monkeypatch, name)
    assert fig.axes[0].get_subplotspec().get_gridspec().get_geometry() == (4, 3)
    assert len([ax for ax in fig.axes if ax.get_title()]) == len(figures.QM9_TARGETS) == 12


def diagonals(ax):
    return [line for line in ax.lines if list(line.get_xdata()) == [0, 1] and list(line.get_ydata()) == [0, 1]]


@pytest.mark.parametrize("name", ["cal_higher-N", "cal_tdc"])
def test_the_calibration_curves_of_the_original_style_draw_qr_and_cqr_as_markers_with_error_bars_and_cmve_as_a_curve(monkeypatch, name):
    from matplotlib.colors import to_hex

    fig, numbers = drawn_curves(monkeypatch, name)
    for ax in fig.axes:
        lines = {line.get_label(): line for line in ax.lines}
        assert all(lines[label].get_linestyle() == "--" for label in ("Ensemble", "Dropout", "Evidential", "MVE"))
        assert lines["CMVE"].get_linestyle() == "-" and lines["CMVE"].get_marker() in ("None", "", None)  # a curve at every level
        by_label = {container.get_label(): container for container in ax.containers}
        assert set(by_label) == {"QR", "CQR"} and all(container.has_yerr for container in by_label.values())
        assert by_label["QR"].lines[0].get_xdata().tolist() == pytest.approx([0.2, 0.5, 0.9])  # the levels of the models: no corners
        assert by_label["QR"].lines[0].get_linestyle() == "--" and to_hex(by_label["QR"].lines[0].get_markerfacecolor()) == "#ffffff"
        assert by_label["CQR"].lines[0].get_linestyle() == "-" and by_label["CQR"].lines[0].get_markerfacecolor() == by_label["CQR"].lines[0].get_markeredgecolor()
        (diagonal,) = diagonals(ax)
        assert diagonal.get_color() == "black" and diagonal.get_linestyle() == ":"
    assert len(numbers[(numbers["method"] == "CMVE") & (numbers["panel"] == numbers["panel"].iloc[0])]) == len(figures.LEVELS)
    legend = fig.legends[0] if fig.legends else fig.axes[0].get_legend()
    assert [text.get_text() for text in legend.get_texts()] == ["Ensemble", "Dropout", "Evidential", "MVE", "QR", "CMVE", "CQR"]


def test_in_the_other_figures_of_curves_the_calibrated_method_is_solid_and_the_uncalibrated_ones_dashed(monkeypatch):
    fig, _ = drawn_curves(monkeypatch, "cal_lower-N")
    for ax in fig.axes:
        styles = {line.get_label(): line.get_linestyle() for line in ax.lines if line.get_label() in BENCHMARK}
        assert styles == {label: ("-" if label == "CQR" else "--") for label in BENCHMARK}
        (diagonal,) = diagonals(ax)
        assert diagonal.get_color() == "black" and diagonal.get_linestyle() == ":"
    fig, _ = drawn_curves(monkeypatch, "rmse_lower-N")
    for ax in fig.axes:
        assert {line.get_label(): line.get_linestyle() for line in ax.lines} == {"Ensemble": "--", "Dropout": "--", "Evidential": "--", "MVE": "--", "CQR": "-"}


def test_the_coverage_curves_are_dashed_with_qr_as_open_markers_with_error_bars_and_no_corners(monkeypatch):
    from matplotlib.colors import to_hex

    fig, _ = drawn_curves(monkeypatch, "coverage_higher-N")
    for ax in fig.axes:
        lines = {line.get_label(): line for line in ax.lines}
        assert all(lines[label].get_linestyle() == "--" for label in ("Ensemble", "Dropout", "Evidential", "MVE"))
        (qr,) = ax.containers
        assert qr.get_label() == "QR" and qr.has_yerr and qr.lines[0].get_xdata().tolist() == pytest.approx([0.2, 0.5, 0.9])
        assert to_hex(qr.lines[0].get_markerfacecolor()) == "#ffffff"
        (diagonal,) = diagonals(ax)
        assert diagonal.get_color() == "black" and diagonal.get_linestyle() == ":"


# --- the selection of the miscoverage rate is not drawn any more ----------------------------------------


def test_there_is_no_figure_of_cqr_at_every_level_and_no_setting_for_one():
    from uqbench.metrics import load_analysis

    assert not [name for name in FIGURES if name.endswith("_conformal")]
    assert not hasattr(figures.Curves("rmse", "lower-N"), "levels") and not hasattr(figures, "level_label")
    assert "figure_alphas" not in load_analysis(Path(__file__).resolve().parent.parent)


# --- the other nine datasets, for the Supporting Information -------------------------------------------


def test_the_other_datasets_are_the_nine_that_the_selected_ones_leave_of_the_fifteen_from_the_largest_to_the_smallest():
    other = [dataset for _, dataset, _ in figures.GROUPS["other"]]
    selected = [dataset for _, dataset, _ in figures.GROUPS["selected"]]
    assert len(other) == 9 and not set(other) & set(selected)
    assert set(other) | set(selected) == set(figures.SIZE_ORDER)  # the 15 of the benchmark
    assert other == sorted(other, key=figures.SIZE_ORDER.index)
    assert [title for title, _, _ in figures.GROUPS["other"]][:2] == ["QM9", "QM7"]


@pytest.mark.parametrize("name", ["rmse_other", "cal_other"])
def test_the_curves_of_the_other_datasets_are_a_grid_of_three_by_three_in_the_style_of_the_selected_ones(monkeypatch, name):
    fig, numbers, requests = drawn_selected(monkeypatch, name)
    assert fig.axes[0].get_subplotspec().get_gridspec().get_geometry() == (3, 3) and len(fig.axes) == 9
    assert [ax.get_title(loc="left")[:3] for ax in fig.axes] == [f"({letter})" for letter in "abcdefghi"]
    assert [request[1] for request in requests if request[0] in ("rmse", "cal")] == [dataset for _, dataset, _ in figures.GROUPS["other"]]
    assert set(numbers["panel"]) == {title for title, _, _ in figures.GROUPS["other"]}
    assert figures.figure_datasets(name) == [dataset for _, dataset, _ in figures.GROUPS["other"]] and figures.reads_predictions(name)
    assert fig.get_size_inches()[0] == 7.0


# --- the midpoint of the quantile models, for the Supporting Information ----------------------------------------


MIDPOINT_FIGURES = {
    "midpoint_quantiles": "quantile",
    "midpoint_distribution": "distribution",
}


def test_the_empirical_quantile_levels_are_the_shares_of_the_test_targets_below_the_bounds_of_qr_and_cqr():
    y = np.arange(10.0)
    lower, upper = np.full(10, 3.5), np.full(10, 6.5)
    calibration = np.arange(10) < 5
    # QR: no test target (5..9) is below 3.5 and two (5, 6) are below 6.5. The conformal scores of the calibration
    # targets are 3.5, 2.5, 1.5, 0.5, -0.5; at alpha 0.4 the shift is the 4th smallest, 2.5, so the bounds are 1 and 9.
    levels = figures.empirical_quantile_levels(y, lower, upper, calibration, ~calibration, 0.4)
    assert levels == {"QR": (0.0, 0.4), "CQR": (0.0, 1.0)}
    # a pair that is not in order is put in order first, as everywhere else
    assert figures.empirical_quantile_levels(y, upper, lower, calibration, ~calibration, 0.4) == levels


def test_a_density_integrates_to_one_and_peaks_where_the_values_are():
    values = np.random.default_rng(0).normal(3.0, 0.5, 2000)
    grid = np.linspace(-2, 8, 1001)
    density = figures.density(values, grid)
    assert np.trapezoid(density, grid) == pytest.approx(1.0, abs=0.01)
    assert grid[np.argmax(density)] == pytest.approx(3.0, abs=0.2)


@pytest.mark.parametrize("name", MIDPOINT_FIGURES)
def test_the_midpoint_figures_are_registered_for_the_15_datasets_and_read_the_predictions(name):
    assert figures.FIGURES[name].kind == MIDPOINT_FIGURES[name]
    assert figures.figure_datasets(name) == list(dict.fromkeys(dataset for _, dataset, _ in figures.forest_panels()))
    assert len(figures.figure_datasets(name)) == 15
    assert figures.reads_predictions(name) and figures.metric_table(name) is None


def drawn_midpoint(monkeypatch, name):
    """Draw a figure of the midpoints from made-up values. Return the figure and its numbers."""
    saved = []

    def levels(root, dataset, target, scheme):
        rows = [
            (method, alpha, side, repeat, expected, expected + (0.03 if method == "QR" else 0.0) + 0.01 * repeat)
            for method in ("QR", "CQR")
            for alpha in (0.8, 0.3173, 0.1)
            for side, expected in (("lower", alpha / 2), ("upper", 1 - alpha / 2))
            for repeat in range(3)
        ]
        return pd.DataFrame(rows, columns=["method", "alpha", "side", "repeat", "expected", "observed"])

    def samples(root, dataset, target, scheme):
        generator = np.random.default_rng(len(dataset))
        y = generator.normal(5.0, 2.0, 400)
        return y, y + generator.normal(0.0, 0.5, 400)

    monkeypatch.setattr(figures, "quantile_level_values", levels)
    monkeypatch.setattr(figures, "midpoint_samples", samples)
    monkeypatch.setattr(figures, "dataset_sizes", lambda root: {dataset: 1000 + position for position, dataset in enumerate(figures.SIZE_ORDER)})
    monkeypatch.setattr(figures, "load_analysis", lambda root: {"sigma_alpha": 0.3173})
    monkeypatch.setattr(figures, "save", lambda fig, root, name, numbers, scheme: saved.append((fig, numbers)) or [])
    figures.draw_figure(Path("."), name, "cluster")
    return saved[0]


def panel_label(ax):
    """The lettered title of a panel: the one above it, or the text inside it."""
    return ax.get_title(loc="left") or "".join(text.get_text() for text in ax.texts)


@pytest.mark.parametrize("name", MIDPOINT_FIGURES)
def test_the_midpoint_figures_are_five_rows_of_three_lettered_panels_from_the_largest_to_the_smallest_dataset(monkeypatch, name):
    fig, numbers = drawn_midpoint(monkeypatch, name)
    panels = figures.forest_panels()
    assert fig.axes[0].get_subplotspec().get_gridspec().get_geometry() == (5, 3)
    axes = [ax for ax in fig.axes if panel_label(ax)]
    assert [panel_label(ax)[:4] for ax in axes] == [f"({'abcdefghijklmno'[i]}) " for i in range(15)]
    assert [title for title, _, _ in panels] == [panel_label(ax)[4:].rsplit(" (", 1)[0] for ax in axes]
    assert set(numbers["panel"]) == {title for title, _, _ in panels}
    assert fig.get_size_inches()[0] == 7.0
    assert "Median" not in set(numbers.get("method", [])) | set(numbers.get("series", []))  # nothing of the model with three heads


def test_the_quantile_levels_of_qr_are_open_and_those_of_cqr_filled_in_the_color_of_qr_and_joined_by_a_line(monkeypatch):
    fig, numbers = drawn_midpoint(monkeypatch, "midpoint_quantiles")
    ax = fig.axes[0]
    lines = {container.get_label(): container.lines[0] for container in ax.containers}  # the data line of each error-bar container
    assert set(lines) == {"QR", "CQR"}
    assert lines["QR"].get_color() == lines["CQR"].get_color() == figures.FOREST_COLORS["QR"]
    assert (lines["QR"].get_linestyle(), lines["CQR"].get_linestyle()) == ("--", "-")
    assert lines["QR"].get_markerfacecolor() == "white" and lines["CQR"].get_markerfacecolor() == figures.FOREST_COLORS["QR"]
    assert list(lines["QR"].get_xdata()) == sorted(lines["QR"].get_xdata()) and len(lines["QR"].get_xdata()) == 6  # both sides of 3 levels
    diagonal = [line for line in ax.lines if line.get_color() == "black" and line.get_linestyle() == ":"]
    assert len(diagonal) == 1 and list(diagonal[0].get_xdata()) == [0, 1]


def test_the_distributions_draw_the_midpoint_in_the_color_of_qr_against_the_target_in_black(monkeypatch):
    fig, numbers = drawn_midpoint(monkeypatch, "midpoint_distribution")
    assert set(numbers["series"]) == {"Midpoint", "Target"}
    lines = {line.get_label(): line for line in fig.axes[0].lines}
    assert lines["Midpoint"].get_color() == figures.FOREST_COLORS["QR"] and lines["Target"].get_color() == "black"


def test_the_titles_of_the_quantile_levels_are_inside_the_boxes_in_the_upper_left_corner_and_those_of_the_distributions_above_them(monkeypatch):
    fig, _ = drawn_midpoint(monkeypatch, "midpoint_quantiles")
    axes = [ax for ax in fig.axes if panel_label(ax)]
    assert len(axes) == 15 and all(not ax.get_title(loc="left") and len(ax.texts) == 1 for ax in axes)
    for ax in axes:
        (text,) = ax.texts
        assert text.get_transform() == ax.transAxes and text.get_position()[0] < 0.1 and text.get_position()[1] > 0.9
        assert text.get_ha() == "left" and text.get_va() == "top" and text.get_fontweight() == "bold"
    fig, _ = drawn_midpoint(monkeypatch, "midpoint_distribution")
    assert all(ax.get_title(loc="left") and not ax.texts for ax in fig.axes if panel_label(ax))
