"""Figures of the manuscript and its Supporting Information, drawn from this benchmark.

Each figure is drawn for one split scheme and written to ``figures/<scheme>/``
under the file name the manuscript uses, as PDF, PNG and SVG, next to a CSV file with the numbers that are drawn. The
drawing code follows the notebook of the original study ("3.1 Uncertainty
Benchmarking"): same style, sizes, labels, order of the methods and colors
(the color cycle in the order Dropout, Ensemble, MVE, Evidential, CQR, QR).

What is drawn
    The held-back molecules of a repeat are divided at random into calibration
    and test halves, as in the ``exchangeable`` protocol of
    :mod:`uqbench.metrics` and with the same draws. Everything is measured on
    the test half. A quantity is averaged over the draws of a repeat; curves
    and bars show the mean over the repeats and the 95% confidence interval of
    that mean (Student's t).

Methods
    ``Dropout``, ``Ensemble``, ``MVE`` and ``Evidential`` are drawn as given by
    the model, without calibration, as in the original study. ``QR`` is the
    quantile model trained at ``sigma_alpha`` (``config/analysis.yaml``) and
    ``CQR`` is the same model after conformal quantile regression on the
    calibration half. For both, the prediction is the midpoint of the interval
    and the variance is the square of the half-width divided by the normal
    quantile of the level, as in the original study.

Kinds of figure
    ``rmse_<group>``
        Confidence curves: the fraction c (0, 0.02, ..., 0.98) of test
        molecules with the largest uncertainty is removed and the RMSE of the
        rest is taken. The threshold is the quantile 1 - c of the uncertainties
        (the nearest observed value) and molecules at or below it are kept. QR
        is not drawn (it ranks the molecules as CQR does), except in the
        groups ``higher-N`` and ``tdc``, whose confidence curves show only
        methods without calibration and so have QR and not CQR.
    ``cal_<group>``
        Calibration curves: for p = 0.01, ..., 0.99, the fraction of test
        values within the central normal interval of probability p. For QR and
        CQR that interval comes from the one model trained at ``sigma_alpha``
        and a normal law. In the groups ``higher-N`` and ``tdc``, QR is drawn
        instead as in the coverage curves below: a point at each level a
        quantile model was trained at, with the coverage of the interval of
        that model. Those figures compare the methods before and after
        calibration, and have no curve of CQR from one model: the
        uncalibrated methods are dashed, and the conformally calibrated MVE
        (``CMVE``) and ``CQR`` are solid lines in the colors of MVE and QR,
        with the coverage of their intervals at the same levels (from the
        interval table).
    ``..._conformal``
        The same two kinds for CQR at the levels of ``figure_alphas``
        (``config/analysis.yaml``); a level that a dataset has no quantile
        model for is left out of its panel.
    ``coverage_<group>``
        Coverage curves of the uncalibrated methods: the fraction of test
        values inside the interval against its nominal coverage, from (0, 0)
        to (1, 1). The variance methods use the central normal interval of
        every coverage of ``LEVELS`` (continuous curves, from the prediction
        files); QR uses the intervals of its own models, without a normal
        approximation, at the levels it was trained at (markers, from
        ``results/<scheme>/metrics_interval.csv``); each dataset shows the
        levels it has.
    ``<measure>_1``, ``<measure>_2``
        Bars per dataset and method, from ``results/<scheme>/metrics_sigma.csv``. RMSE
        is divided by its mean over the methods and repeats of the dataset.
        ``rmse_1`` shows only methods without calibration: QR and not CQR (the
        two have the same RMSE, since calibration keeps the middle of the interval).
        ``rmse-15-datasets`` is the same for every dataset of the two groups, in
        two panels and in the order of the dataset table of the manuscript.
        The other charts of the group ``1`` compare the methods before and
        after calibration: the uncalibrated methods are hatched bars, and the
        conformally calibrated MVE (``CMVE``) and ``CQR`` are plain bars in the
        colors of MVE and QR.
    ``fig_s1_cqr_uncertainty_distribution_alpha_0.3``
        Distribution of the CQR standard deviation of the test molecules (first
        draw of each repeat), divided by its median in that repeat and pooled.
        The file keeps the manuscript's name; the level is ``sigma_alpha``.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import (
    conformal_quantile,
    draws,
    load_analysis,
    mean_and_variance,
    normal_quantile,
    quantile_levels,
    repeat_predictions,
    results_dir,
)
from .split import DEFAULT_SCHEME
from .train import load_training

FIGURES_DIR = Path("figures")
# Raise this number when the figures change, so that the workflow (Snakefile)
# draws them again.
FORMAT = 2
CUTOFFS = np.arange(0, 1, 0.02)
LEVELS = np.arange(101) / 100
CONFIDENCE = 0.95

VARIANCE_METHODS = {"Dropout": "dropout", "Ensemble": "ensemble", "MVE": "mve", "Evidential": "evidential"}
# The order sets the colors: the n-th method takes the n-th color of the cycle.
BENCHMARK = (*VARIANCE_METHODS, "CQR", "QR")
COLORS = {label: f"C{position}" for position, label in enumerate(BENCHMARK)}
# The methods as the models give them, without calibration on the calibration half.
UNCALIBRATED = (*VARIANCE_METHODS, "QR")
# Conformally calibrated method -> (method in the interval table, its uncalibrated counterpart).
CONFORMAL = {"CMVE": ("mve", "MVE"), "CQR": ("quantile", "QR")}

QM9_TARGETS = ("mu", "alpha", "homo", "lumo", "gap", "r2", "zpve", "cv", "u0", "u298", "h298", "g298")
# group -> panels: (title, dataset, target). No target: the only one of the dataset.
GROUPS = {
    "lower-N": [("Delaney", "delaney", None), ("FreeSolv", "freesolv", None), ("QM7", "qm7", None), ("Lipo", "lipo", None)],
    "higher-N": [("QM9 Dipole", "qm9_dipole", None), ("Enamine", "enamine", None)],
    "tdc": [("Clearance", "clearance", None), ("LD50", "ld50", None), ("PPBR", "ppbr", None)],
    "adme": [
        ("HLM", "hlm", None),
        ("ER", "mdr1_mdck_er", None),  # MDR1-MDCK efflux ratio
        ("Solubility", "solubility", None),
        ("RLM", "rlm", None),
        ("hPPB", "hppb", None),
        ("rPPB", "rppb", None),
    ],
    "qm9_co_training": [(target, "qm9", target) for target in QM9_TARGETS],
}
BAR_GROUPS = {
    "1": [*GROUPS["lower-N"], ("QM9", "qm9_dipole", None), GROUPS["higher-N"][1], *GROUPS["tdc"]],
    "2": GROUPS["adme"],
}
# Every dataset of the two groups, for one chart of them all, in the order of the dataset table of the
# manuscript (config/table.yaml; a test compares the order with that file).
TABLE_ORDER = ("qm7", "qm9_dipole", "enamine", "delaney", "freesolv", "lipo", "clearance", "ppbr", "ld50", "hlm", "mdr1_mdck_er", "solubility", "rlm", "hppb", "rppb")  # fmt: skip
BAR_GROUPS["all"] = sorted((*BAR_GROUPS["1"], *BAR_GROUPS["2"]), key=lambda panel: TABLE_ORDER.index(panel[1]))
# name in the file -> (column of the metric table, axis label, QR drawn)
BAR_MEASURES = {
    "rmse": ("rmse", "Normalized RMSE", False),
    "spmn": ("spearman", "Spearman correlation", False),
    "auce": ("miscalibration_area", "Miscalibration area", True),
    "ence": ("ence", "Expected normalized calibration error", True),
    "nll": ("nll", "Negative log likelihood", True),
}
DISTRIBUTION = "fig_s1_cqr_uncertainty_distribution_alpha_0.3"
DISTRIBUTION_COLORS = ("#4f78a1", "#d8a158", "#60997a", "#b07187")


@dataclass(frozen=True)
class Curves:
    """A figure of confidence curves (``rmse``) or calibration curves (``cal``), one panel per task."""

    kind: str
    group: str
    levels: bool = False  # CQR at every level, in place of the methods
    methods: tuple[str, ...] | None = None  # the methods drawn, if not the usual ones (see curve_labels)
    qr_levels: bool = False  # QR from its models, at the levels they were trained at (calibration curves only)
    conformal: tuple[str, ...] = ()  # calibrated methods added as solid lines; the others are then dashed (see CONFORMAL)
    legend_row: bool = False  # the legend in one row under the panels, where it does not fit in the first panel
    loc: str = "best"
    anchor: tuple[float, float] | None = None
    columns: int = 4


@dataclass(frozen=True)
class Coverage:
    """A figure of coverage curves from the trained quantile levels, one panel per task."""

    group: str
    columns: int = 4


@dataclass(frozen=True)
class Bars:
    """A bar chart of one measure, per dataset and method."""

    measure: str
    group: str
    headroom: float  # fraction of the axis range added above the bars, for the legend
    methods: tuple[str, ...] | None = None  # the methods drawn, if not the usual ones of the measure
    legend_row: bool = False  # the legend in one row above the bars (then ``headroom`` can be small)
    conformal: tuple[str, ...] = ()  # calibrated methods added in plain bars; the others are then hatched (see CONFORMAL)
    rows: int = 1  # panels, one above the other, that the datasets are divided among; with several, one legend above them


FIGURES: dict[str, Curves | Coverage | Bars | str] = {
    "rmse_lower-N": Curves("rmse", "lower-N", columns=2),
    "cal_lower-N": Curves("cal", "lower-N", columns=2),
    "rmse_lower-N_conformal": Curves("rmse", "lower-N", levels=True, columns=2),
    "cal_lower-N_conformal": Curves("cal", "lower-N", levels=True, columns=2),
    "rmse_higher-N": Curves("rmse", "higher-N", methods=UNCALIBRATED, anchor=(0.35, 0.4)),
    "cal_higher-N": Curves("cal", "higher-N", methods=UNCALIBRATED, qr_levels=True, conformal=("CMVE", "CQR")),
    "rmse_higher-N_conformal": Curves("rmse", "higher-N", levels=True, loc="upper right"),
    "cal_higher-N_conformal": Curves("cal", "higher-N", levels=True, loc="upper left"),
    "rmse_tdc": Curves("rmse", "tdc", methods=UNCALIBRATED, loc="lower left"),
    "cal_tdc": Curves("cal", "tdc", methods=UNCALIBRATED, qr_levels=True, conformal=("CMVE", "CQR"), legend_row=True),
    "rmse_tdc_conformal": Curves("rmse", "tdc", levels=True, loc="lower left"),
    "cal_tdc_conformal": Curves("cal", "tdc", levels=True),
    "rmse_adme": Curves("rmse", "adme", loc="lower left", columns=3),
    "cal_adme": Curves("cal", "adme", anchor=(0.5, 0.45), columns=3),
    "rmse_adme_conformal": Curves("rmse", "adme", levels=True, loc="lower left", columns=3),
    "cal_adme_conformal": Curves("cal", "adme", levels=True, columns=3),
    "rmse_qm9_co_training": Curves("rmse", "qm9_co_training"),
    "cal_qm9_co_training": Curves("cal", "qm9_co_training", loc="upper left"),
    **{f"{measure}_1": Bars(measure, "1", 0.35) for measure in BAR_MEASURES},
    "rmse_1": Bars("rmse", "1", 0.12, methods=UNCALIBRATED, legend_row=True),
    "rmse-15-datasets": Bars("rmse", "all", 0.0, methods=UNCALIBRATED, legend_row=True, rows=2),
    **{
        f"{measure}_1": Bars(measure, "1", 0.12, methods=UNCALIBRATED, legend_row=True, conformal=tuple(CONFORMAL))
        for measure in ("spmn", "auce", "ence", "nll")
    },
    **{f"{measure}_2": Bars(measure, "2", 0.4) for measure in BAR_MEASURES},
    DISTRIBUTION: "distribution",
    "coverage_lower-N": Coverage("lower-N", columns=2),
    "coverage_higher-N": Coverage("higher-N"),
    "coverage_tdc": Coverage("tdc"),
    "coverage_adme": Coverage("adme", columns=3),
    "coverage_qm9_co_training": Coverage("qm9_co_training"),
}


def figure_datasets(name: str) -> list[str]:
    """The datasets a figure is drawn from."""
    figure = FIGURES[name]
    if isinstance(figure, (Curves, Coverage)):
        panels = GROUPS[figure.group]
    elif isinstance(figure, Bars):
        panels = BAR_GROUPS[figure.group]
    else:
        panels = GROUPS["lower-N"]
    return list(dict.fromkeys(dataset for _, dataset, _ in panels))


def reads_predictions(name: str) -> bool:
    """Whether a figure is drawn (also) from the prediction files of its datasets."""
    return not isinstance(FIGURES[name], Bars)


def metric_table(name: str) -> str | None:
    """The metric table a figure is drawn from (``sigma`` or ``interval``), or None for the prediction files."""
    figure = FIGURES[name]
    if isinstance(figure, Bars):
        return "sigma"
    return "interval" if isinstance(figure, Coverage) or (isinstance(figure, Curves) and figure.qr_levels) else None


def level_label(alpha: float) -> str:
    return f"CQR ($\\alpha$ = {alpha:g})"


# --- what the methods give on the test molecules ---------------------------------------------


@lru_cache(maxsize=8)
def load_predictions(root: Path, dataset: str, repeat: int, scheme: str) -> pd.DataFrame:
    return repeat_predictions(root, scheme, dataset, repeat)


def target_table(root: Path, dataset: str, target: str | None, repeat: int, scheme: str) -> pd.DataFrame:
    """The predictions for one target of a dataset in one repeat."""
    predictions = load_predictions(root, dataset, repeat, scheme)
    targets = predictions["target"].unique()
    if target is None and len(targets) != 1:
        raise ValueError(f"{dataset} has several targets; name one")
    table = predictions if target is None else predictions[predictions["target"] == target]
    if table.empty:
        raise ValueError(f"{dataset}: no predictions for target {target}")
    return table.reset_index(drop=True)


def quantile_outputs(table: pd.DataFrame, calibration: np.ndarray, alpha: float) -> dict[str, tuple]:
    """Return the prediction and variance of QR and CQR at one level, for every row."""
    y = table["y"].to_numpy()
    lower, upper = table[f"quantile_{alpha}_lower"].to_numpy(), table[f"quantile_{alpha}_upper"].to_numpy()
    shift = conformal_quantile(np.maximum(lower - y, y - upper)[calibration], alpha)
    z = normal_quantile(1 - alpha)
    half = (upper - lower) / 2
    midpoint = (lower + upper) / 2
    return {"QR": (midpoint, (half / z) ** 2), "CQR": (midpoint, ((half + shift) / z) ** 2)}


def method_outputs(table: pd.DataFrame, calibration: np.ndarray, labels: tuple[str, ...], levels: dict[str, float]) -> dict:
    """Return label -> (prediction, variance) for every row. ``levels`` gives the level of each quantile label."""
    outputs = {}
    for label in labels:
        if label in VARIANCE_METHODS:
            with np.errstate(divide="ignore", invalid="ignore"):
                outputs[label] = mean_and_variance(table, VARIANCE_METHODS[label])
        else:
            kind = "QR" if label == "QR" else "CQR"
            outputs[label] = quantile_outputs(table, calibration, levels[label])[kind]
    return outputs


def confidence_curve(y: np.ndarray, prediction: np.ndarray, uncertainty: np.ndarray) -> np.ndarray:
    """Return the RMSE of the molecules kept at each cutoff of ``CUTOFFS``."""
    if np.isnan(uncertainty).any():
        raise ValueError("an uncertainty is not a number")
    order = np.argsort(uncertainty, kind="stable")
    ranked = uncertainty[order]
    total = np.cumsum((prediction - y)[order] ** 2)
    thresholds = np.quantile(uncertainty, 1 - CUTOFFS, method="nearest")
    kept = np.searchsorted(ranked, thresholds, side="right")
    return np.sqrt(total[kept - 1] / kept)


def calibration_curve(y: np.ndarray, prediction: np.ndarray, variance: np.ndarray) -> np.ndarray:
    """Return, for each probability of ``LEVELS``, the fraction of values within that central normal interval."""
    error = np.abs(prediction - y)
    with np.errstate(invalid="ignore"):
        sigma = np.sqrt(variance)
        inside = [np.mean(sigma * normal_quantile(level) >= error) for level in LEVELS[1:-1]]
    return np.array([0.0, *inside, 1.0])


def panel_curves(
    root: Path, kind: str, dataset: str, target: str | None, labels: tuple[str, ...], levels: dict, scheme: str
) -> dict:
    """Return label -> array (repeats x points): the curve of each repeat, averaged over its draws."""
    redraws = load_analysis(root)["redraws"]
    curves = {label: [] for label in labels}
    for repeat in range(load_training(root)["repeats"]):
        table = target_table(root, dataset, target, repeat, scheme)
        y = table["y"].to_numpy()
        per_draw = {label: [] for label in labels}
        for _, calibration, test in draws(table, "exchangeable", redraws, f"{dataset}/repeat_{repeat}"):
            for label, (prediction, variance) in method_outputs(table, calibration, labels, levels).items():
                if kind == "rmse":
                    uncertainty = np.where(np.isnan(variance), np.inf, variance)[test]
                    per_draw[label].append(confidence_curve(y[test], prediction[test], uncertainty))
                else:
                    per_draw[label].append(calibration_curve(y[test], prediction[test], variance[test]))
        for label in labels:
            curves[label].append(np.mean(per_draw[label], axis=0))
    return {label: np.array(values) for label, values in curves.items()}


def mean_and_interval(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the mean over the first axis and the half-width of its confidence interval (Student's t)."""
    from scipy import stats

    count = len(values)
    spread = np.std(values, axis=0, ddof=1)
    return np.mean(values, axis=0), stats.t.ppf((1 + CONFIDENCE) / 2, count - 1) * spread / np.sqrt(count)


def interval_ends(values) -> tuple[float, float]:
    """The two ends of the confidence interval of the mean, for the error bars."""
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return float(values.mean()), float(values.mean())
    mean, half_width = mean_and_interval(values)
    return mean - half_width, mean + half_width


# --- drawing -----------------------------------------------------------------------------------


def use_original_style():
    """Set the style of the original notebooks. Return the pyplot module."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    sns.set(font_scale=1.3, style="ticks")
    # The original figures use Arial; Liberation Sans has the same letter widths.
    fonts = ["Arial", "Liberation Sans", "DejaVu Sans"]
    plt.rcParams.update({"text.usetex": False, "svg.fonttype": "none", "font.sans-serif": fonts})
    return plt


def save(fig, root: Path, name: str, numbers: pd.DataFrame, scheme: str) -> list[Path]:
    """Write a figure as PDF, PNG and SVG and its numbers as CSV. Return the files."""
    import matplotlib.pyplot as plt

    stem = root / FIGURES_DIR / scheme / name
    stem.parent.mkdir(parents=True, exist_ok=True)
    files = [stem.with_name(f"{name}.{suffix}") for suffix in ("pdf", "png", "svg", "csv")]
    fig.savefig(files[0], dpi=500)
    fig.savefig(files[1], dpi=100)
    # The SVG keeps its text as text. It has no date, and its identifiers come from the name of
    # the figure, so that drawing the same figure again gives the same file.
    with plt.rc_context({"svg.hashsalt": name}):
        fig.savefig(files[2], metadata={"Date": None})
    plt.close(fig)
    numbers.to_csv(files[3], index=False, float_format="%.6g", lineterminator="\n")
    return files


def thicken(legend) -> None:
    for line in legend.get_lines():
        line.set_linewidth(3.0)


def legend_under(fig, ax) -> None:
    """Put the legend of the curves of ``ax`` in one row under the panels of the figure."""
    handles, labels = ax.get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    thicken(fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False, fontsize=18))


def curve_labels(figure: Curves) -> tuple[str, ...]:
    """Return the methods a figure of curves shows (not for the figures of CQR at every level)."""
    if figure.methods is not None:
        return figure.methods
    return tuple(label for label in BENCHMARK if not (figure.kind == "rmse" and label == "QR"))


def level_methods(figure: Curves) -> dict[str, tuple[str, str]]:
    """Return the methods a figure draws at the trained levels: name -> (method, calibration) in the interval table."""
    methods = dict(COVERAGE_METHODS) if figure.qr_levels and "QR" in curve_labels(figure) else {}
    return methods | {label: (CONFORMAL[label][0], "conformal") for label in figure.conformal}


def curve_styles(figure: Curves) -> dict[str, dict]:
    """Return the color and the line style of every method of a figure of curves, in the order of the legend.

    Where calibrated methods are added (``conformal``), they are solid lines in
    the color of their uncalibrated counterparts, and the uncalibrated methods
    are dashed.
    """
    dashed = "--" if figure.conformal else "-"
    styles = {label: {"color": COLORS[label], "linestyle": dashed} for label in curve_labels(figure)}
    return styles | {label: {"color": COLORS[CONFORMAL[label][1]], "linestyle": "-"} for label in figure.conformal}


def curves_figure(root: Path, name: str, scheme: str) -> list[Path]:
    """Draw a figure of confidence or calibration curves."""
    figure = FIGURES[name]
    plt = use_original_style()
    if figure.levels:
        alphas = sorted(float(alpha) for alpha in load_analysis(root)["figure_alphas"])
        levels = {level_label(alpha): alpha for alpha in alphas}
        labels = tuple(levels)
        colors = {label: f"C{position}" for position, label in enumerate(labels)}
    else:
        sigma_alpha = load_analysis(root)["sigma_alpha"]
        levels = {"CQR": sigma_alpha, "QR": sigma_alpha}
        styles = curve_styles(figure)
        labels = tuple(styles)
        colors = {label: style["color"] for label, style in styles.items()}
    x = CUTOFFS if figure.kind == "rmse" else LEVELS
    at_levels = {} if figure.levels else level_methods(figure)
    coverage = coverage_values(root, figure.group, scheme, at_levels) if at_levels else None
    panels = GROUPS[figure.group]
    columns = min(len(panels), figure.columns)
    rows = int(np.ceil(len(panels) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(6 * columns, 6 * rows), squeeze=False)
    numbers = []
    for position, (title, dataset, target) in enumerate(panels):
        row, column = divmod(position, columns)
        ax = axes[row][column]
        shown = labels
        if figure.levels:  # only the levels this dataset has quantile models for
            available = quantile_levels(load_predictions(root, dataset, 0, scheme))
            shown = tuple(label for label in labels if levels[label] in available)
        continuous = tuple(label for label in shown if label not in at_levels)
        curves = panel_curves(root, figure.kind, dataset, target, continuous, levels, scheme)
        for label in shown:  # in the order of the legend
            style = {} if figure.levels else {"linestyle": styles[label]["linestyle"]}
            if label in at_levels:
                points, values = trained_level_curve(coverage, title, label)
                style = (style if figure.conformal else {"linestyle": "--"}) | MARKERS
            else:
                points, values = x, curves[label]
            mean, half_width = mean_and_interval(values)
            ax.plot(points, mean, label=label, linewidth=2, color=colors[label], **style)
            ax.fill_between(points, mean - half_width, mean + half_width, alpha=0.3, edgecolor=None, color=colors[label])
            numbers.append(pd.DataFrame({"panel": title, "method": label, "x": points, "mean": mean, "half_width": half_width}))
        if row == rows - 1:
            ax.set_xlabel("Confidence percentile" if figure.kind == "rmse" else "Expected CDF", labelpad=10, fontsize=22)
        if column == 0:
            ax.set_ylabel("RMSE" if figure.kind == "rmse" else "Observed CDF", labelpad=10, fontsize=22)
            if not figure.legend_row:
                thicken(ax.legend(loc=figure.loc, bbox_to_anchor=figure.anchor, frameon=False))
        if figure.kind == "cal":
            ax.plot([0, 1], [0, 1], "k--")
        ax.set_title(title, pad=20, fontsize=26)
    fig.tight_layout()
    if figure.legend_row:
        legend_under(fig, axes[0][0])
    return save(fig, root, name, pd.concat(numbers, ignore_index=True), scheme)


HATCH = "///"  # of the bars of the uncalibrated methods, where the calibrated ones are beside them


def bar_methods(figure: Bars) -> tuple[str, ...]:
    """Return the methods of a bar chart, in the order of the bars.

    The usual ones are the variance methods and CQR, with QR where the measure tells the two apart.
    """
    methods = figure.methods
    if methods is None:
        methods = tuple(label for label in BENCHMARK if BAR_MEASURES[figure.measure][2] or label != "QR")
    return (*methods, *figure.conformal)


def bar_styles(figure: Bars) -> dict[str, dict]:
    """Return the color and the hatching of the bars of every method of a chart.

    Where calibrated methods are added (``conformal``), they are plain bars in
    the color of their uncalibrated counterparts, and the uncalibrated methods
    are hatched (as the dashed lines of the figures of curves).
    """
    hatch = HATCH if figure.conformal else None
    styles = {label: {"color": COLORS[label], "hatch": hatch} for label in bar_methods(figure) if label not in figure.conformal}
    return styles | {label: {"color": COLORS[CONFORMAL[label][1]], "hatch": None} for label in figure.conformal}


def bar_values(root: Path, measure: str, group: str, scheme: str, methods: tuple[str, ...] | None = None) -> pd.DataFrame:
    """Return one value per dataset, method and repeat: the measure averaged over the draws of the repeat.

    ``methods``: the methods of the chart (default: the usual ones, see :func:`bar_methods`).
    """
    column, _, with_qr = BAR_MEASURES[measure]
    if methods is None:
        methods = tuple(label for label in BENCHMARK if with_qr or label != "QR")
    table = pd.read_csv(root / results_dir(scheme) / "metrics_sigma.csv")
    table = table[table["protocol"] == "exchangeable"]
    kinds = {(method, "raw"): label for label, method in VARIANCE_METHODS.items()}
    kinds |= {("quantile", "raw"): "QR"} | {(method, "conformal"): label for label, (method, _) in CONFORMAL.items()}
    kinds = {kind: label for label in methods for kind, name in kinds.items() if name == label}  # in the order of the chart
    parts = []
    for title, dataset, target in BAR_GROUPS[group]:
        rows = table[(table["dataset"] == dataset) & ((table["target"] == target) if target else True)]
        if rows["target"].nunique() != 1:
            raise ValueError(f"{dataset}: expected the rows of one target in the metric table")
        for (method, kind), label in kinds.items():
            chosen = rows[(rows["method"] == method) & (rows["calibration"] == kind)]
            values = chosen.groupby("repeat")[column].mean().reset_index(name="values")
            parts.append(values.assign(label=title, method=label))
    values = pd.concat(parts, ignore_index=True)[["label", "method", "repeat", "values"]]
    # As in the original study: where the evidential model gives a value that
    # is not a finite number, its bar for that dataset is set to zero.
    broken = values[~np.isfinite(values["values"])]
    if not set(broken["method"]) <= {"Evidential"}:
        raise ValueError(f"{measure}: values that are not finite numbers for {sorted(set(broken['method']))}")
    values.loc[values["label"].isin(broken["label"]) & (values["method"] == "Evidential"), "values"] = 0
    if measure == "rmse":
        values["values"] = values.groupby("label")["values"].transform(lambda group: group / group.mean())
    return values


def bars_figure(root: Path, name: str, scheme: str) -> list[Path]:
    """Draw a bar chart of one measure."""
    figure = FIGURES[name]
    plt = use_original_style()
    import seaborn as sns

    from matplotlib.patches import Patch

    styles = bar_styles(figure)
    methods = list(styles)
    values = bar_values(root, figure.measure, figure.group, scheme, tuple(methods))
    titles = list(dict.fromkeys(values["label"]))
    # Several panels make a narrower figure, whose text is larger when it takes the width of a page.
    size = (14, 6) if figure.rows == 1 else (10, 0.7 + 3.3 * figure.rows)
    fig, axes = plt.subplots(figure.rows, 1, figsize=size, sharey=True, squeeze=False)
    for panel, part in zip(axes[:, 0], np.array_split(titles, figure.rows), strict=True):
        sns.barplot(
            data=values[values["label"].isin(part)],
            x="label",
            y="values",
            hue="method",
            hue_order=methods,
            palette=[styles[label]["color"] for label in methods],
            estimator=np.mean,
            errorbar=interval_ends,
            ax=panel,
        )
        panel.set_ylabel(BAR_MEASURES[figure.measure][1], labelpad=10, fontsize=18)
        panel.set_xlabel("")
        if figure.conformal:  # hatch the uncalibrated methods
            for label, container in zip(methods, panel.containers, strict=True):
                for bar in container:
                    bar.set_hatch(styles[label]["hatch"])
    ax = axes[0][0]
    handles = {}
    if figure.conformal:  # the legend shows the hatching
        for label, container in zip(methods, ax.containers, strict=True):
            first = container[0]
            patch = Patch(facecolor=first.get_facecolor(), edgecolor=first.get_edgecolor(), hatch=styles[label]["hatch"], label=label)
            handles.setdefault("handles", []).append(patch)
    spacing = 2.5 if len(methods) <= 5 else 1.5
    if figure.rows > 1:  # one legend for all panels, in a row above them
        if not handles:
            handles["handles"] = ax.get_legend_handles_labels()[0]
        for panel in axes[:, 0]:
            panel.get_legend().remove()
        fig.legend(**handles, labels=methods, frameon=False, loc="upper center", ncol=len(methods), columnspacing=spacing)
    elif figure.legend_row:
        thicken(ax.legend(**handles, title=None, frameon=False, loc="upper center", ncol=len(methods), columnspacing=spacing))
    else:
        thicken(ax.legend(**handles, title=None, frameon=False, loc="upper left"))
    if figure.measure == "nll":
        ax.set_yscale("log")
        low, high = ax.get_ylim()
        # room for the legend: a fixed factor, or the same fraction of the (logarithmic) axis as in the other charts
        ax.set_ylim(low, high * (high / low) ** figure.headroom if figure.legend_row else high * 100)
    else:
        low, high = ax.get_ylim()
        ax.set_ylim(low, high + figure.headroom * (high - low))
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.45 / size[1]) if figure.rows > 1 else None)
    return save(fig, root, name, values, scheme)


def distribution_values(root: Path, scheme: str) -> pd.DataFrame:
    """Return the CQR standard deviation of the test molecules over its median in the repeat, pooled per dataset."""
    alpha = load_analysis(root)["sigma_alpha"]
    parts = []
    for title, dataset, target in GROUPS["lower-N"]:
        for repeat in range(load_training(root)["repeats"]):
            table = target_table(root, dataset, target, repeat, scheme)
            _, calibration, test = next(draws(table, "exchangeable", 1, f"{dataset}/repeat_{repeat}"))
            sigma = np.sqrt(quantile_outputs(table, calibration, alpha)["CQR"][1][test])
            parts.append(pd.DataFrame({"dataset": title, "repeat": repeat, "value": sigma / np.median(sigma)}))
    return pd.concat(parts, ignore_index=True)


def distribution_figure(root: Path, name: str, scheme: str) -> list[Path]:
    """Draw the distributions of the median-normalized CQR uncertainty (violins on a logarithmic axis)."""
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    from scipy.stats import gaussian_kde

    plt = use_original_style()
    plt.rcParams.update({"font.size": 12, "axes.labelsize": 13, "xtick.labelsize": 12, "ytick.labelsize": 12})
    values = distribution_values(root, scheme)
    if (values["value"] <= 0).any():
        raise ValueError("a CQR interval has no width; the logarithmic axis cannot show it")
    fig, ax = plt.subplots(figsize=(6.99, 5.31))
    ticks = [0.1, 0.25, 0.5, 1, 2, 4, 8, 16, 32]
    low = min(values["value"].min(), 0.1) / 1.15
    high = max(values["value"].max(), 16)
    titles = [title for title, _, _ in GROUPS["lower-N"]]
    summary = []
    for position, ((title, _, _), color) in enumerate(zip(GROUPS["lower-N"], DISTRIBUTION_COLORS)):
        sample = values.loc[values["dataset"] == title, "value"].to_numpy()
        logs = np.log10(sample)
        grid = np.linspace(logs.min(), logs.max(), 300)
        density = gaussian_kde(logs)(grid)
        width = 0.4 * density / density.max()
        ax.fill_betweenx(10**grid, position - width, position + width, facecolor=color, edgecolor="#333333", linewidth=0.8)
        q1, median, q3 = np.percentile(sample, [25, 50, 75])
        dark = "#262626"
        ax.boxplot(
            sample,
            positions=[position],
            widths=0.09,
            patch_artist=True,
            boxprops={"facecolor": "white", "edgecolor": dark, "linewidth": 0.8},
            medianprops={"color": dark, "linewidth": 1.2},
            whiskerprops={"color": dark, "linewidth": 0.8},
            capprops={"color": dark, "linewidth": 0.8},
            flierprops={"marker": "o", "markersize": 1.5, "markerfacecolor": dark, "markeredgecolor": "none"},
            manage_ticks=False,
        )
        relative = (q3 - q1) / median
        summary.append({"dataset": titles[position], "molecules": len(sample), "p25": q1, "p50": median, "p75": q3, "relative_iqr": relative})
        note = f"Pooled relative IQR\n{relative:.3f}"
        ax.text(position, 0.985, note, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=10)
    ax.axhline(1, color="#484848", linestyle="--", linewidth=0.8)
    ax.set_yscale("log")
    ax.set_ylim(low, high * 2.4)
    ax.yaxis.set_major_locator(FixedLocator([tick for tick in ticks if low <= tick]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    ax.grid(axis="y", color="#cccccc", linewidth=0.3, alpha=0.5)
    ax.set_axisbelow(True)
    ax.set_xticks(range(len(titles)), titles)
    ax.set_xlim(-0.6, len(titles) - 0.4)
    ax.set_xlabel("Dataset")
    ax.set_ylabel(r"Median-normalized CQR uncertainty, $\tilde{\sigma}_{\mathrm{CQR}}$")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    return save(fig, root, name, pd.DataFrame(summary), scheme)


# name in the figures -> (method, calibration) in the interval table
COVERAGE_METHODS = {"QR": ("quantile", "raw")}


def coverage_values(root: Path, group: str, scheme: str, methods: dict | None = None) -> pd.DataFrame:
    """Return the coverage per panel, method, level and repeat, averaged over the draws of the repeat.

    ``methods``: name in the figure -> (method, calibration) in the interval table (default: QR).
    """
    methods = COVERAGE_METHODS if methods is None else methods
    table = pd.read_csv(root / results_dir(scheme) / "metrics_interval.csv")
    table = table[table["protocol"] == "exchangeable"]
    parts = []
    for title, dataset, target in GROUPS[group]:
        rows = table[(table["dataset"] == dataset) & ((table["target"] == target) if target else True)]
        if rows["target"].nunique() != 1:
            raise ValueError(f"{dataset}: expected the rows of one target in the interval table")
        for label, (method, kind) in methods.items():
            chosen = rows[(rows["method"] == method) & (rows["calibration"] == kind)]
            values = chosen.groupby(["alpha", "repeat"])["coverage"].mean().reset_index()
            parts.append(values.assign(panel=title, method=label, nominal=1 - values["alpha"]))
    return pd.concat(parts, ignore_index=True)[["panel", "method", "alpha", "nominal", "repeat", "coverage"]]


def trained_level_curve(values: pd.DataFrame, title: str, label: str) -> tuple[np.ndarray, np.ndarray]:
    """Return the nominal coverages a method has models for in a panel, and its coverage there (repeats x levels).

    ``values`` are those of :func:`coverage_values`. The extremes (0, 0) and (1, 1) are added.
    """
    part = values[(values["panel"] == title) & (values["method"] == label)]
    trained = np.sort(part["nominal"].unique())
    per_repeat = part.pivot(index="repeat", columns="nominal", values="coverage")[trained].to_numpy()
    ends = np.ones((len(per_repeat), 1))
    return np.array([0.0, *trained, 1.0]), np.hstack([0 * ends, per_repeat, ends])


TRAINED_LEVEL_STYLE = {"linestyle": "--", "marker": "o", "markersize": 6}
MARKERS = {"marker": "o", "markersize": 6}  # of a curve made of the trained levels


def coverage_figure(root: Path, name: str, scheme: str) -> list[Path]:
    """Draw coverage curves: observed against nominal coverage, continuous for the variance methods
    and at the trained levels for QR."""
    figure = FIGURES[name]
    plt = use_original_style()
    values = coverage_values(root, figure.group, scheme)
    panels = GROUPS[figure.group]
    columns = min(len(panels), figure.columns)
    rows = int(np.ceil(len(panels) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(6 * columns, 6 * rows), squeeze=False)
    numbers = []
    for position, (title, dataset, target) in enumerate(panels):
        row, column = divmod(position, columns)
        ax = axes[row][column]
        curves = panel_curves(root, "cal", dataset, target, tuple(VARIANCE_METHODS), {}, scheme)
        for label in (*VARIANCE_METHODS, "QR"):
            if label == "QR":
                nominal, per_repeat = trained_level_curve(values, title, label)
                style = TRAINED_LEVEL_STYLE
            else:
                per_repeat, nominal, style = curves[label], LEVELS, {}
            mean, half_width = mean_and_interval(per_repeat)
            ax.plot(nominal, mean, label=label, linewidth=2, color=COLORS[label], **style)
            ax.fill_between(nominal, mean - half_width, mean + half_width, alpha=0.2, edgecolor=None, color=COLORS[label])
            numbers.append(pd.DataFrame({"panel": title, "method": label, "nominal": nominal, "mean": mean, "half_width": half_width}))
        ax.plot([0, 1], [0, 1], "k--", linewidth=1)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        if row == rows - 1:
            ax.set_xlabel("Nominal coverage", labelpad=10, fontsize=22)
        if column == 0:
            ax.set_ylabel("Observed coverage", labelpad=10, fontsize=22)
            thicken(ax.legend(loc="upper left", frameon=False))
        ax.set_title(title, pad=20, fontsize=26)
    fig.tight_layout()
    return save(fig, root, name, pd.concat(numbers, ignore_index=True), scheme)


def draw_figure(root: Path, name: str, scheme: str = DEFAULT_SCHEME) -> list[Path]:
    """Draw one figure of a scheme. Return the files written."""
    figure = FIGURES[name]
    if isinstance(figure, Curves):
        return curves_figure(root, name, scheme)
    if isinstance(figure, Coverage):
        return coverage_figure(root, name, scheme)
    if isinstance(figure, Bars):
        return bars_figure(root, name, scheme)
    return distribution_figure(root, name, scheme)


def figures_all(root: Path, names: list[str] | None = None, scheme: str = DEFAULT_SCHEME) -> bool:
    """Draw the named figures (default: all) of a scheme. Return whether every name was known."""
    unknown = [name for name in names or [] if name not in FIGURES]
    if unknown:
        print(f"unknown figures: {', '.join(unknown)}; known: {', '.join(FIGURES)}")
        return False
    for name in names or list(FIGURES):
        for path in draw_figure(root, name, scheme):
            print(path.relative_to(root))
    return True
