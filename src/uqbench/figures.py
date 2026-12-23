"""Figures of the manuscript and its Supporting Information, drawn from this benchmark.

Each figure is drawn for one split scheme and written to ``figures/<scheme>/``
under the file name the manuscript uses, as PDF, PNG and SVG, next to a CSV file with the numbers that are drawn. The
drawing code follows the notebook of the original study ("3.1 Uncertainty
Benchmarking"): same style, sizes, labels and colors of the methods (the color
cycle for Dropout, Ensemble, MVE, Evidential, CQR, QR). The methods are in the
sequence of the manuscript: Ensemble, Dropout, Evidential, MVE, QR, CMVE, CQR.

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
        (``CMVE``) and ``CQR`` are solid lines in the colors of MVE and QR.
        ``CMVE`` is a curve at every level (the coverage of the conformalized
        normal interval of MVE), and QR and CQR are markers with error bars
        at the levels of their models (from the interval table), open for QR
        and filled for CQR, with no band and not joined to the corners. In
        the other figures CQR is the only calibrated method, and solid. The
        diagonal of perfect calibration is black and dotted.
    ``coverage_<group>``
        Coverage curves of the uncalibrated methods: the fraction of test
        values inside the interval against its nominal coverage. The variance
        methods use the central normal interval of every coverage of ``LEVELS``
        (continuous dashed curves from (0, 0) to (1, 1), from the prediction
        files); QR uses the intervals of its own models, without a normal
        approximation, at the levels it was trained at (open markers with
        error bars, not joined to the corners, from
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
    ``rmse-spmn``, ``calibration``
        Forest plots, from ``results/<scheme>/metrics_sigma.csv``: a row per
        dataset, from the largest to the smallest, with the mean of each
        method over the repeats as a marker and its 95% confidence interval
        as a line, and a last row ``Mean``. That row is drawn as the others,
        from one number per repeat: the mean of the measure over the datasets
        (each dataset counts the same, whatever its size), so its interval
        shows the variation between repeats and not between datasets.
        ``rmse-spmn`` shows the uncalibrated methods: the normalized RMSE
        (divided by its mean over these methods and the repeats of the
        dataset; a column gives that mean, which the value 1.0 stands for,
        with its unit) and the rank correlation between uncertainty and
        absolute error. ``calibration`` shows the miscalibration area, the
        ENCE and the negative log likelihood, before and after calibration:
        open circles for the uncalibrated methods, filled circles in the
        colors of MVE and QR for ``CMVE`` and ``CQR``. Its last two axes are
        inverse hyperbolic sine axes (nearly linear near zero, logarithmic far
        from it), and the axis of the likelihood starts at -3, which cuts the
        intervals that reach below it. A value that is not a finite number
        stops the drawing. These figures have their own style (sized for a
        two-column page, colors that are told apart with any color vision),
        and not that of the original notebooks. In the manuscript, the files
        of the cluster scheme are ``rmse-spmn-cluster-split`` and
        ``calibration-cluster-split``.
    ``cqr_uncertainty_distribution``
        Distribution of the CQR standard deviation of the test molecules (first
        draw of each repeat), divided by its median in that repeat and pooled.
        The file keeps the manuscript's name; the level is ``sigma_alpha``.
    ``midpoint_quantiles``, ``midpoint_distribution``
        What the midpoint of the interval of the quantile models gives (the point prediction of the manuscript), for
        the 15 datasets of the forest plots (from the largest to the smallest) in five rows of three panels. The
        quantile levels: the share of the test targets below each bound of QR and of CQR, against the level the bound
        is meant to have, at the levels of the models. The distributions: of the midpoint and of the target, over the
        molecules held out in the repeats. The midpoint is that of the interval at ``sigma_alpha`` (the one of the
        standard deviation of CQR), the same for QR and CQR. There is no figure of a model with a third output head,
        which this benchmark does not train.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import (
    conformal_quantile,
    conformalize,
    draws,
    load_analysis,
    mean_and_variance,
    normal_quantile,
    quantile_bounds,
    quantile_levels,
    repeat_predictions,
    results_dir,
)
from .split import DEFAULT_SCHEME
from .train import dataset_sizes, load_training

FIGURES_DIR = Path("figures")
# Raise this number when the figures change, so that the workflow (Snakefile)
# draws them again.
FORMAT = 4
CUTOFFS = np.arange(0, 1, 0.02)
LEVELS = np.arange(101) / 100
CONFIDENCE = 0.95

# The methods are always in the sequence of the manuscript: Ensemble, Dropout, Evidential, MVE, QR, CMVE, CQR
# (a figure shows those of them it has, in this order).
VARIANCE_METHODS = {"Ensemble": "ensemble", "Dropout": "dropout", "Evidential": "evidential", "MVE": "mve"}
BENCHMARK = (*VARIANCE_METHODS, "QR", "CQR")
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
    # Six datasets that show the range of sizes and of behaviors, from the largest to the smallest. In the confidence curves:
    # Enamine (dropout and ensembles flat, the others falling), Solubility (all falling steeply), Lipo (MVE and QR rising),
    # Clearance (all flat). In the calibration curves: evidential models extremely underconfident (LD50, Clearance) or
    # close to the diagonal (FreeSolv, the smallest).
    "selected": [
        ("Enamine", "enamine", None),
        ("LD50", "ld50", None),
        ("Lipo", "lipo", None),
        ("Solubility", "solubility", None),
        ("Clearance", "clearance", None),
        ("FreeSolv", "freesolv", None),
    ],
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
# The datasets of the forest plots, from the largest to the smallest (a test compares the order with the
# numbers of data points in data/reports/cleanup_summary.csv).
SIZE_ORDER = ("qm9_dipole", "enamine", "ld50", "qm7", "lipo", "hlm", "rlm", "ppbr", "mdr1_mdck_er", "solubility", "clearance", "delaney", "freesolv", "hppb", "rppb")  # fmt: skip
# The nine datasets that the selected ones leave of the fifteen, for the Supporting Information, from the largest to the
# smallest.
GROUPS["other"] = sorted((panel for panel in BAR_GROUPS["all"] if panel not in GROUPS["selected"]), key=lambda panel: SIZE_ORDER.index(panel[1]))
# The unit of the RMSE of each dataset. The error of a target that is a base-10 logarithm is in log units,
# whatever the unit of the quantity inside the logarithm.
LOG_UNITS = "log units"
RMSE_UNITS = {"qm9_dipole": "D", "enamine": "kcal/mol", "freesolv": "kcal/mol", "qm7": "kcal/mol/atom", "ppbr": "% bound"}
RMSE_UNITS |= {dataset: LOG_UNITS for dataset in SIZE_ORDER if dataset not in RMSE_UNITS}
# The methods of the forest plot of the calibration measures: the uncalibrated ones, then the calibrated ones.
FOREST_LANES = (*UNCALIBRATED, *CONFORMAL)
# Colors of the forest plots (Okabe and Ito), told apart with any color vision. A calibrated method has the color of its counterpart.
FOREST_COLORS = {"Ensemble": "#D55E00", "Dropout": "#0072B2", "Evidential": "#56B4E9", "MVE": "#009E73", "QR": "#E69F00"}
# The color belongs to the method, whatever its place in the sequence, in every figure: that of the forest plots, with
# the color of QR for CQR (a calibrated method has the color of its uncalibrated counterpart).
COLORS = FOREST_COLORS | {"CQR": FOREST_COLORS["QR"]}
# measure -> (heading of its panel, value marked by a vertical line)
FOREST_PANELS = {
    "rmse": ("Normalized RMSE", 1.0),
    "spmn": ("Uncertainty\u2013error rank correlation", 0.0),
    "auce": ("Miscalibration area", 0.0),
    "ence": ("ENCE", 0.0),
    "nll": ("Negative log likelihood", 0.0),
}
# measure -> (width of the nearly linear part of an inverse hyperbolic sine axis, ends of the axis, ticks)
ASINH_AXES = {"ence": (0.5, (0.0, 70.0), (0, 0.5, 1, 2, 5, 10, 30)), "nll": (2.0, (-3.0, 3000.0), (0, 2, 5, 10, 30, 100, 1000))}
DISTRIBUTION = "cqr_uncertainty_distribution"
DISTRIBUTION_COLORS = ("#4f78a1", "#d8a158", "#60997a", "#b07187")


@dataclass(frozen=True)
class Curves:
    """A figure of confidence curves (``rmse``) or calibration curves (``cal``), one panel per task."""

    kind: str
    group: str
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


@dataclass(frozen=True)
class Forest:
    """A forest plot: a row per dataset and a panel per measure, with the mean and the interval of every method."""

    measures: tuple[str, ...]
    methods: tuple[str, ...]
    size: tuple[float, float]  # inches; 7.0 wide: a two-column page
    widths: tuple[float, ...]  # of the text column and of the panels, relative to each other
    rmse_scale: bool = False  # a column with the RMSE that 1.0 of the normalized RMSE stands for


# The methods of the figures of the selected datasets: those without calibration. CQR is analyzed apart, in the text.
SELECTED_METHODS = tuple(label for label in BENCHMARK if label != "CQR")


@dataclass(frozen=True)
class Selected:
    """Confidence curves (``rmse``), calibration curves (``cal``) or the calibration residuals of MVE, QR and their
    conformalized versions (``residual``) of the selected datasets, in a grid of three columns.

    Drawn in the style of the forest plots, for the main text.
    """

    kind: str
    size: tuple[float, float]  # inches; 7.0 wide: a two-column page
    group: str = "selected"
    columns: int = 3


@dataclass(frozen=True)
class Midpoint:
    """The quantile levels (``quantile``) or the distribution of the midpoint of the interval and of the target
    (``distribution``) of the 15 datasets of the forest plots, in a grid of three columns drawn in the style of the
    forest plots."""

    kind: str
    size: tuple[float, float]  # inches; 7.0 wide: a two-column page
    columns: int = 3


FIGURES: dict[str, Curves | Coverage | Bars | Forest | Selected | Midpoint | str] = {
    "rmse_lower-N": Curves("rmse", "lower-N", columns=2),
    "cal_lower-N": Curves("cal", "lower-N", columns=2),
    "rmse_higher-N": Curves("rmse", "higher-N", methods=UNCALIBRATED, anchor=(0.35, 0.4)),
    "cal_higher-N": Curves("cal", "higher-N", methods=UNCALIBRATED, qr_levels=True, conformal=("CMVE", "CQR")),
    "rmse_tdc": Curves("rmse", "tdc", methods=UNCALIBRATED, loc="lower left"),
    "cal_tdc": Curves("cal", "tdc", methods=UNCALIBRATED, qr_levels=True, conformal=("CMVE", "CQR"), legend_row=True),
    "rmse_adme": Curves("rmse", "adme", methods=UNCALIBRATED, legend_row=True, columns=3),
    "cal_adme": Curves("cal", "adme", methods=UNCALIBRATED, qr_levels=True, conformal=("CMVE", "CQR"), legend_row=True, columns=3),
    "rmse_qm9_co_training": Curves("rmse", "qm9_co_training", methods=UNCALIBRATED, legend_row=True, columns=3),
    "cal_qm9_co_training": Curves("cal", "qm9_co_training", methods=UNCALIBRATED, qr_levels=True, conformal=("CMVE", "CQR"), legend_row=True, columns=3),
    **{f"{measure}_1": Bars(measure, "1", 0.35) for measure in BAR_MEASURES},
    "rmse_1": Bars("rmse", "1", 0.12, methods=UNCALIBRATED, legend_row=True),
    "rmse-15-datasets": Bars("rmse", "all", 0.0, methods=UNCALIBRATED, legend_row=True, rows=2),
    **{
        f"{measure}_1": Bars(measure, "1", 0.12, methods=UNCALIBRATED, legend_row=True, conformal=tuple(CONFORMAL))
        for measure in ("spmn", "auce", "ence", "nll")
    },
    "rmse_2": Bars("rmse", "2", 0.12, methods=UNCALIBRATED, legend_row=True),
    **{
        f"{measure}_2": Bars(measure, "2", 0.12, methods=UNCALIBRATED, legend_row=True, conformal=tuple(CONFORMAL))
        for measure in ("spmn", "auce", "ence", "nll")
    },
    "rmse-spmn": Forest(("rmse", "spmn"), UNCALIBRATED, (7.0, 4.55), (1.85, 2.55, 2.55), rmse_scale=True),
    "calibration": Forest(("auce", "ence", "nll"), FOREST_LANES, (7.0, 6.9), (0.85, 2, 2, 2)),
    DISTRIBUTION: "distribution",
    "coverage_lower-N": Coverage("lower-N", columns=2),
    "coverage_higher-N": Coverage("higher-N"),
    "coverage_tdc": Coverage("tdc"),
    "coverage_adme": Coverage("adme", columns=3),
    "coverage_qm9_co_training": Coverage("qm9_co_training"),
    "rmse_selected": Selected("rmse", size=(7.0, 4.5)),
    "cal_selected": Selected("cal", size=(7.0, 5.1)),  # taller, for square panels
    "cal_residual_selected": Selected("residual", size=(7.0, 4.5)),
    "rmse_other": Selected("rmse", size=(7.0, 6.6), group="other"),  # the nine datasets of the Supporting Information
    "cal_other": Selected("cal", size=(7.0, 7.6), group="other"),
    "midpoint_quantiles": Midpoint("quantile", size=(7.0, 8.8)),
    "midpoint_distribution": Midpoint("distribution", size=(7.0, 8.4)),
}


def figure_datasets(name: str) -> list[str]:
    """The datasets a figure is drawn from."""
    figure = FIGURES[name]
    if isinstance(figure, (Curves, Coverage, Selected)):
        panels = GROUPS[figure.group]
    elif isinstance(figure, Midpoint):
        panels = forest_panels()
    elif isinstance(figure, Bars):
        panels = BAR_GROUPS[figure.group]
    elif isinstance(figure, Forest):
        panels = forest_panels()
    else:
        panels = GROUPS["lower-N"]
    return list(dict.fromkeys(dataset for _, dataset, _ in panels))


def reads_predictions(name: str) -> bool:
    """Whether a figure is drawn (also) from the prediction files of its datasets."""
    return not isinstance(FIGURES[name], (Bars, Forest))


def metric_table(name: str) -> str | None:
    """The metric table a figure is drawn from (``sigma`` or ``interval``), or None for the prediction files."""
    figure = FIGURES[name]
    if isinstance(figure, (Bars, Forest)):
        return "sigma"
    if isinstance(figure, Selected):
        return "interval" if figure.kind in ("cal", "residual") else None  # QR at its trained levels; else the predictions
    return "interval" if isinstance(figure, Coverage) or (isinstance(figure, Curves) and figure.qr_levels) else None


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
    """Return the prediction, variance and standard deviation of QR and CQR at one level, for every row.

    The two bounds are put in order first (see :func:`uqbench.metrics.quantile_bounds`). The standard deviation is
    the half-width over the normal quantile, and is what the molecules are ranked by: it is negative where the
    conformal shift narrows an interval past nothing, which is then the most confident one. The variance is that of
    a standard deviation that is not negative, so an empty interval has none.
    """
    y = table["y"].to_numpy()
    lower, upper = quantile_bounds(table[f"quantile_{alpha}_lower"].to_numpy(), table[f"quantile_{alpha}_upper"].to_numpy())
    shift = conformal_quantile(np.maximum(lower - y, y - upper)[calibration], alpha)
    z = normal_quantile(1 - alpha)
    half = (upper - lower) / 2
    midpoint = (lower + upper) / 2

    def output(width: np.ndarray) -> tuple:
        sigma = width / z
        return midpoint, np.maximum(sigma, 0) ** 2, sigma

    return {"QR": output(half), "CQR": output(half + shift)}


def method_outputs(table: pd.DataFrame, calibration: np.ndarray, labels: tuple[str, ...], levels: dict[str, float]) -> dict:
    """Return label -> (prediction, variance, standard deviation) for every row. ``levels`` gives the level of each quantile label."""
    outputs = {}
    for label in labels:
        if label in VARIANCE_METHODS:
            with np.errstate(divide="ignore", invalid="ignore"):
                mean, variance = mean_and_variance(table, VARIANCE_METHODS[label])
                outputs[label] = (mean, variance, np.sqrt(variance))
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
            for label, (prediction, variance, sigma) in method_outputs(table, calibration, labels, levels).items():
                if kind == "rmse":
                    uncertainty = np.where(np.isnan(sigma), np.inf, sigma)[test]
                    per_draw[label].append(confidence_curve(y[test], prediction[test], uncertainty))
                else:
                    per_draw[label].append(calibration_curve(y[test], prediction[test], variance[test]))
        for label in labels:
            curves[label].append(np.mean(per_draw[label], axis=0))
    return {label: np.array(values) for label, values in curves.items()}


def conformalized_curve(root: Path, dataset: str, target: str | None, scheme: str) -> np.ndarray:
    """Return repeats x ``LEVELS``: the share of the test molecules inside the conformalized normal interval of MVE
    (CMVE) at each nominal coverage, each draw calibrated on its own molecules and the draws averaged."""
    redraws = load_analysis(root)["redraws"]
    curves = []
    for repeat in range(load_training(root)["repeats"]):
        table = target_table(root, dataset, target, repeat, scheme)
        y = table["y"].to_numpy()
        mean, variance = mean_and_variance(table, "mve")
        with np.errstate(invalid="ignore"):
            sigma = np.sqrt(variance)
        per_draw = []
        for _, calibration, test in draws(table, "exchangeable", redraws, f"{dataset}/repeat_{repeat}"):
            inside = []
            for level in LEVELS[1:-1]:
                half = sigma * normal_quantile(level)
                lower, upper = conformalize(y, mean - half, mean + half, calibration, 1 - level)
                inside.append(np.mean((y[test] >= lower[test]) & (y[test] <= upper[test])))
            per_draw.append([0.0, *inside, 1.0])
        curves.append(np.mean(per_draw, axis=0))
    return np.array(curves)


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


# The panels of the figures of the selected datasets are boxed, as in the original figures (the forest plots are open).
BOXED = {"axes.spines.top": True, "axes.spines.right": True}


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


def legend_under(fig, ax, order: tuple[str, ...] | None = None) -> None:
    """Put the legend of the curves of ``ax`` in one row under the panels of the figure, in the sequence of ``order``
    (Matplotlib puts error bars after lines)."""
    handles, labels = ax.get_legend_handles_labels()
    if order is not None:
        ranks = sorted(range(len(labels)), key=lambda position: order.index(labels[position]))
        handles, labels = [handles[position] for position in ranks], [labels[position] for position in ranks]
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
    return methods | {label: (CONFORMAL[label][0], "conformal") for label in figure.conformal if label == "CQR"}  # CMVE is a curve at every level


def curve_styles(figure: Curves) -> dict[str, dict]:
    """Return the color and the line style of every method of a figure of curves, in the order of the legend.

    Calibrated methods are solid lines (CMVE and CQR, in the color of their
    uncalibrated counterparts) and uncalibrated methods are dashed.
    """
    styles = {label: {"color": COLORS[label], "linestyle": "-" if label in CONFORMAL else "--"} for label in curve_labels(figure)}
    return styles | {label: {"color": COLORS[CONFORMAL[label][1]], "linestyle": "-"} for label in figure.conformal}


def draw_at_levels(ax, x, values, label: str, color) -> None:
    """Draw a method that exists only at the levels of its models, in the original style: markers with error bars
    (no band) joined by a line, open if the method is uncalibrated and filled if it is calibrated."""
    mean, half_width = mean_and_interval(values)
    calibrated = label in CONFORMAL
    ax.errorbar(
        x, mean, yerr=half_width, color=color, linestyle="-" if calibrated else "--", linewidth=2, marker="o", markersize=6,
        markerfacecolor=color if calibrated else "white", markeredgewidth=1.5, capsize=3, elinewidth=1.5, label=label,
    )


def legend_in_order(ax, labels: tuple[str, ...], **options):
    """Draw the legend of ``ax`` with the methods in the order of ``labels`` (Matplotlib puts error bars last)."""
    handles, names = ax.get_legend_handles_labels()
    order = sorted(range(len(names)), key=lambda position: labels.index(names[position]))
    return ax.legend([handles[position] for position in order], [names[position] for position in order], **options)


def curves_figure(root: Path, name: str, scheme: str) -> list[Path]:
    """Draw a figure of confidence or calibration curves."""
    figure = FIGURES[name]
    plt = use_original_style()
    sigma_alpha = load_analysis(root)["sigma_alpha"]
    levels = {"CQR": sigma_alpha, "QR": sigma_alpha}
    styles = curve_styles(figure)
    labels = tuple(styles)
    colors = {label: style["color"] for label, style in styles.items()}
    x = CUTOFFS if figure.kind == "rmse" else LEVELS
    at_levels = level_methods(figure)
    coverage = coverage_values(root, figure.group, scheme, at_levels) if at_levels else None
    panels = GROUPS[figure.group]
    columns = min(len(panels), figure.columns)
    rows = int(np.ceil(len(panels) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(6 * columns, 6 * rows), squeeze=False)
    numbers = []
    for position, (title, dataset, target) in enumerate(panels):
        row, column = divmod(position, columns)
        ax = axes[row][column]
        continuous = tuple(label for label in labels if label not in at_levels and label != "CMVE")
        curves = panel_curves(root, figure.kind, dataset, target, continuous, levels, scheme)
        if "CMVE" in labels:
            curves["CMVE"] = conformalized_curve(root, dataset, target, scheme)
        for label in labels:  # in the order of the legend
            if label in at_levels:  # markers with error bars at the levels of the models
                points, values = trained_level_curve(coverage, title, label, ends=False)
                draw_at_levels(ax, points, values, label, colors[label])
                mean, half_width = mean_and_interval(values)
            else:
                points, values = x, curves[label]
                mean, half_width = mean_and_interval(values)
                ax.plot(points, mean, label=label, linewidth=2, color=colors[label], linestyle=styles[label]["linestyle"])
                ax.fill_between(points, mean - half_width, mean + half_width, alpha=0.3, edgecolor=None, color=colors[label])
            numbers.append(pd.DataFrame({"panel": title, "method": label, "x": points, "mean": mean, "half_width": half_width}))
        if row == rows - 1:
            ax.set_xlabel("Confidence percentile" if figure.kind == "rmse" else "Expected CDF", labelpad=10, fontsize=22)
        if column == 0:
            ax.set_ylabel("RMSE" if figure.kind == "rmse" else "Observed CDF", labelpad=10, fontsize=22)
            if not figure.legend_row:
                thicken(legend_in_order(ax, labels, loc=figure.loc, bbox_to_anchor=figure.anchor, frameon=False))
        if figure.kind == "cal":
            ax.plot([0, 1], [0, 1], color="black", linestyle=":", linewidth=1.5)
        ax.set_title(title, pad=20, fontsize=26)
    fig.tight_layout()
    if figure.legend_row:
        legend_under(fig, axes[0][0], labels)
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


def bar_values(
    root: Path,
    measure: str,
    group: str,
    scheme: str,
    methods: tuple[str, ...] | None = None,
    normalize: bool = True,
    strict: bool = False,
) -> pd.DataFrame:
    """Return one value per dataset, method and repeat: the measure averaged over the draws of the repeat.

    ``methods``: the methods of the chart (default: the usual ones, see :func:`bar_methods`).
    ``normalize``: divide the RMSE by its mean over the methods and repeats of the dataset.
    ``strict``: stop at a value that is not a finite number (default: as below).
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
    if not set(broken["method"]) <= (set() if strict else {"Evidential"}):
        raise ValueError(f"{measure}: values that are not finite numbers for {sorted(set(broken['method']))}")
    values.loc[values["label"].isin(broken["label"]) & (values["method"] == "Evidential"), "values"] = 0
    if measure == "rmse" and normalize:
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


# --- forest plots ------------------------------------------------------------------------------

# The style of the forest plots: type and strokes at their printed size, open axes, the layout solved by Matplotlib.
FOREST_STYLE = {
    "figure.dpi": 150,
    "figure.constrained_layout.use": True,
    "figure.constrained_layout.h_pad": 0.04,
    "figure.constrained_layout.w_pad": 0.04,
    "figure.constrained_layout.hspace": 0.02,
    "figure.constrained_layout.wspace": 0.02,
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 8,
    "mathtext.fontset": "dejavusans",
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "axes.formatter.use_mathtext": True,
    "axes.formatter.limits": (-3, 4),
    "lines.linewidth": 1.2,
    "lines.markersize": 4,
    "lines.markeredgewidth": 0.6,
    "patch.linewidth": 0.8,
    "xtick.major.size": 3,
    "xtick.major.width": 0.8,
    "ytick.major.size": 3,
    "ytick.major.width": 0.8,
    "legend.frameon": False,
    "legend.fancybox": False,
    "legend.borderaxespad": 0.5,
    "legend.handlelength": 1.6,
    "legend.handletextpad": 0.5,
    "legend.columnspacing": 1.0,
    "legend.labelspacing": 0.35,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
}


def forest_panels() -> list[tuple]:
    """The datasets of the forest plots (those of the bar charts), from the largest to the smallest."""
    return sorted(BAR_GROUPS["all"], key=lambda panel: SIZE_ORDER.index(panel[1]))


def forest_values(root: Path, measure: str, scheme: str, methods: tuple[str, ...], normalize: bool = True) -> tuple[list[str], np.ndarray]:
    """Return the names of the datasets, in the order of the rows, and an array of the measure: dataset x repeat x method."""
    values = bar_values(root, measure, "all", scheme, methods, normalize=normalize, strict=True)
    cube = values.pivot(index=["label", "repeat"], columns="method", values="values")
    names = [title for title, _, _ in forest_panels()]
    return names, np.stack([cube.loc[name][list(methods)].to_numpy() for name in names])


def forest_rows(names: list[str], cube: np.ndarray, methods: tuple[str, ...]) -> pd.DataFrame:
    """Return the mean over the repeats and the half-width of its interval, per dataset and method.

    ``cube``: dataset x repeat x method. The last row, ``Mean``, is obtained as
    the others, from the mean over the datasets in each repeat.
    """
    rows = np.concatenate([cube, cube.mean(axis=0, keepdims=True)])
    parts = []
    for index, method in enumerate(methods):
        mean, half_width = mean_and_interval(rows[:, :, index].T)
        parts.append(pd.DataFrame({"dataset": [*names, "Mean"], "method": method, "mean": mean, "half_width": half_width}))
    return pd.concat(parts, ignore_index=True)


def three_figures(value: float) -> str:
    return f"{value:.2f}" if value < 10 else f"{value:.1f}" if value < 100 else f"{value:.0f}"


def forest_figure(root: Path, name: str, scheme: str) -> list[Path]:
    """Draw a forest plot."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure = FIGURES[name]
    panels = forest_panels()
    names = [title for title, _, _ in panels]
    level = 100 * (1 - load_analysis(root)["sigma_alpha"])  # of the quantile model the measures use
    labels = {method: f"{method} ({level:.4g}%)" if method in ("QR", "CQR") else method for method in figure.methods}
    summary = len(names) + 0.7  # the row of the mean, set apart from the others
    heights = np.append(np.arange(len(names), dtype=float), summary)
    spread = 0.32 if len(figure.methods) <= 5 else 0.37
    offsets = dict(zip(figure.methods, np.linspace(-spread, spread, len(figure.methods))))
    left, top = (0.02, 1.008) if figure.rmse_scale else (0.03, 1.006)
    numbers = []
    with plt.rc_context():  # the style ends with the figure
        matplotlib.rcdefaults()
        plt.rcParams.update(FOREST_STYLE)
        fig = plt.figure(figsize=figure.size)
        grid = fig.add_gridspec(1, 1 + len(figure.measures), width_ratios=figure.widths)
        text = fig.add_subplot(grid[0])
        axes = [fig.add_subplot(grid[1 + position], sharey=text) for position in range(len(figure.measures))]
        text.set_axis_off()
        text.set_xlim(0, 1)
        for position, title in enumerate(names):
            text.text(left, position, title, va="center", ha="left")
        text.text(left, top, "Dataset", transform=text.transAxes, va="bottom", ha="left", fontweight="bold")
        text.text(left, summary, "Mean", va="center", ha="left", fontstyle="italic")
        if figure.rmse_scale:  # what 1.0 of the normalized RMSE is in each dataset, with its unit
            _, plain = forest_values(root, "rmse", scheme, figure.methods, normalize=False)
            scale = plain.mean(axis=(1, 2))
            units = [RMSE_UNITS[dataset] for _, dataset, _ in panels]
            for position, (value, unit) in enumerate(zip(scale, units)):
                text.text(0.565, position, three_figures(value), va="center", ha="right")  # the numbers end at one place
                text.text(0.585, position, unit, va="center", ha="left")
            text.text(0.44, top, "RMSE at 1.0", transform=text.transAxes, va="bottom", ha="left", fontweight="bold")
            numbers.append(pd.DataFrame({"measure": "rmse_at_1.0", "dataset": names, "method": "all", "mean": scale, "unit": units}))
        for letter, ax, measure in zip("abcdef", axes, figure.measures):
            heading, reference = FOREST_PANELS[measure]
            cube = forest_values(root, measure, scheme, figure.methods)[1]
            rows = forest_rows(names, cube, figure.methods)
            numbers.append(rows.assign(measure=measure))
            if measure in ASINH_AXES:  # nearly linear up to the width, logarithmic far beyond it, with no kink between
                width, ends, ticks = ASINH_AXES[measure]
                ax.set_xscale("asinh", linear_width=width)
                ax.set_xlim(*ends)
                ax.set_xticks(ticks, [f"{tick:g}" for tick in ticks])
                ax.minorticks_off()
            ax.axvline(reference, color="0.45", linewidth=0.8, zorder=1)
            for method in figure.methods:
                part = rows[rows["method"] == method]
                color = FOREST_COLORS[CONFORMAL[method][1] if method in CONFORMAL else method]
                face = color if method in CONFORMAL else "white"  # filled: calibrated; open: not calibrated
                ax.errorbar(
                    part["mean"],
                    heights + offsets[method],
                    xerr=part["half_width"],
                    fmt="o",
                    color=color,
                    markerfacecolor=face,
                    capsize=0,
                    markersize=3,
                    linewidth=1.0,
                    label=labels[method],
                    zorder=3,
                )
            ax.text(0.0, top, f"({letter}) {heading}", transform=ax.transAxes, va="bottom", ha="left", fontweight="bold")
            ax.tick_params(axis="y", left=False, labelleft=False)
            ax.spines["left"].set_visible(False)
        for ax in (text, *axes):
            for position in heights[:-1:2]:
                ax.axhspan(position - 0.5, position + 0.5, color="0.95", linewidth=0, zorder=0)
            ax.axhline(len(names) - 0.4, color="0.45", linewidth=0.8)
        text.set_ylim(summary + 0.6, -0.6)
        spacing = {} if figure.rmse_scale else {"columnspacing": 1.0, "handletextpad": 0.3}
        fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=len(figure.methods), **spacing)
        table = pd.concat(numbers, ignore_index=True)
        columns = ["measure", "dataset", "method", "mean", "half_width", *(["unit"] if figure.rmse_scale else [])]
        return save(fig, root, name, table[columns], scheme)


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


def trained_level_curve(values: pd.DataFrame, title: str, label: str, ends: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Return the nominal coverages a method has models for in a panel, and its coverage there (repeats x levels).

    ``values`` are those of :func:`coverage_values`. The extremes (0, 0) and (1, 1) are added unless ``ends`` is false.
    """
    part = values[(values["panel"] == title) & (values["method"] == label)]
    trained = np.sort(part["nominal"].unique())
    per_repeat = part.pivot(index="repeat", columns="nominal", values="coverage")[trained].to_numpy()
    if not ends:
        return trained, per_repeat
    ends = np.ones((len(per_repeat), 1))
    return np.array([0.0, *trained, 1.0]), np.hstack([0 * ends, per_repeat, ends])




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
            if label == "QR":  # at the levels of its models, with error bars and no band
                nominal, per_repeat = trained_level_curve(values, title, label, ends=False)
                draw_at_levels(ax, nominal, per_repeat, label, COLORS[label])
                mean, half_width = mean_and_interval(per_repeat)
            else:  # none of these methods is calibrated: dashed
                per_repeat, nominal = curves[label], LEVELS
                mean, half_width = mean_and_interval(per_repeat)
                ax.plot(nominal, mean, label=label, linewidth=2, color=COLORS[label], linestyle="--")
                ax.fill_between(nominal, mean - half_width, mean + half_width, alpha=0.2, edgecolor=None, color=COLORS[label])
            numbers.append(pd.DataFrame({"panel": title, "method": label, "nominal": nominal, "mean": mean, "half_width": half_width}))
        ax.plot([0, 1], [0, 1], color="black", linestyle=":", linewidth=1.5)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        if row == rows - 1:
            ax.set_xlabel("Nominal coverage", labelpad=10, fontsize=22)
        if column == 0:
            ax.set_ylabel("Observed coverage", labelpad=10, fontsize=22)
            thicken(legend_in_order(ax, (*VARIANCE_METHODS, "QR"), loc="upper left", frameon=False))
        ax.set_title(title, pad=20, fontsize=26)
    fig.tight_layout()
    return save(fig, root, name, pd.concat(numbers, ignore_index=True), scheme)


def selected_figure(root: Path, name: str, scheme: str) -> list[Path]:
    """Draw the confidence curves or the calibration curves of the selected datasets.

    The confidence curves are those of the methods without calibration, all dashed, with QR ranked by the width of
    its interval (the same ranking as CQR). The calibration curves add the calibrated methods, as solid lines.
    A curve that exists at every level is a line with a band, as for the variance methods and CMVE. QR and CQR
    exist only at the levels their models were trained at, and are markers with error bars joined by a line (no
    band, and not joined to the corners). The markers of an uncalibrated method are open and those of a calibrated
    one filled. The perfect calibration is the black dotted diagonal.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure = FIGURES[name]
    panels = GROUPS[figure.group]
    sizes = dataset_sizes(root)
    calibration_curves = figure.kind == "cal"
    labels = (*SELECTED_METHODS, *CONFORMAL) if calibration_curves else SELECTED_METHODS
    at_levels = ("QR", "CQR")  # the methods that exist at the levels of their models only
    sigma_alpha = load_analysis(root)["sigma_alpha"]
    coverage = coverage_values(root, figure.group, scheme, {label: RESIDUAL_SOURCES[label] for label in at_levels}) if calibration_curves else None
    numbers = []
    with plt.rc_context():  # the style ends with the figure
        matplotlib.rcdefaults()
        plt.rcParams.update(FOREST_STYLE | BOXED)
        rows = int(np.ceil(len(panels) / figure.columns))
        fig, axes = plt.subplots(rows, figure.columns, figsize=figure.size, sharex=True, sharey=calibration_curves, squeeze=False)
        for position, (ax, (title, dataset, target)) in enumerate(zip(axes.ravel(), panels)):
            if calibration_curves:
                curves = panel_curves(root, "cal", dataset, target, tuple(label for label in SELECTED_METHODS if label != "QR"), {}, scheme)
                curves["CMVE"] = conformalized_curve(root, dataset, target, scheme)
                trained = {label: trained_level_curve(coverage, title, label, ends=False) for label in at_levels}
                ax.plot([0, 1], [0, 1], color="black", linestyle=":", linewidth=1.0, zorder=1)
            else:
                curves = panel_curves(root, "rmse", dataset, target, labels, {"QR": sigma_alpha}, scheme)
            for label in labels:
                color = FOREST_COLORS[CONFORMAL[label][1] if label in CONFORMAL else label]  # a calibrated method has the color of its counterpart
                style = "-" if label in CONFORMAL else "--"  # calibrated: solid; uncalibrated: dashed
                if calibration_curves and label in at_levels:  # at the levels of its models: markers and error bars, open if uncalibrated
                    x, values = trained[label]
                    mean, half_width = mean_and_interval(values)
                    ax.errorbar(
                        x, mean, yerr=half_width, color=color, linestyle=style, linewidth=1.2, marker="o", markersize=3.6,
                        markerfacecolor=color if label in CONFORMAL else "white", markeredgewidth=1.0, capsize=1.5, elinewidth=0.8, label=label,
                    )
                else:
                    x = LEVELS if calibration_curves else CUTOFFS
                    mean, half_width = mean_and_interval(curves[label])
                    ax.plot(x, mean, color=color, linestyle=style, linewidth=1.3, label=label)
                    ax.fill_between(x, np.clip(mean - half_width, 0, None), mean + half_width, color=color, alpha=0.18, linewidth=0)
                numbers.append(pd.DataFrame({"panel": title, "method": label, "x": x, "mean": mean, "half_width": half_width}))
            ax.set_title(f"({'abcdefghi'[position]}) {title} ({sizes[dataset]:,})", loc="left", fontweight="bold")
            if calibration_curves:
                ax.set_xlim(0, 1)
                ax.set_ylim(0, 1)
                ax.set_aspect("equal")
            else:
                ax.set_xlim(0, 1)  # the curves stop at 0.98, the last cutoff
                ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        for ax in axes[-1]:
            ax.set_xlabel("Nominal coverage" if calibration_curves else "Confidence percentile")
        for ax in axes[:, 0]:
            ax.set_ylabel("Observed coverage" if calibration_curves else "RMSE")
        handles, names = axes[0][0].get_legend_handles_labels()
        if not calibration_curves:  # the coverage of the interval that ranks the molecules, as in the forest plots
            names = [f"{label} ({100 * (1 - sigma_alpha):.4g}%)" if label == "QR" else label for label in names]
        order = [labels.index(label.split(" (")[0]) for label in names]
        fig.legend([handles[i] for i in np.argsort(order)], [names[i] for i in np.argsort(order)], loc="outside lower center", ncol=len(labels), handlelength=1.8, markerscale=1.5)
        return save(fig, root, name, pd.concat(numbers, ignore_index=True), scheme)


# the methods of the residual figure: name -> (method, calibration) in the interval table, in the sequence of the manuscript
RESIDUAL_SOURCES = {"MVE": ("mve", "raw"), "QR": ("quantile", "raw"), "CMVE": ("mve", "conformal"), "CQR": ("quantile", "conformal")}


def residual_curve(values: pd.DataFrame, title: str, label: str) -> tuple[np.ndarray, np.ndarray]:
    """Return the nominal coverages a method was evaluated at in a panel, and observed minus nominal coverage there
    (repeats x levels). ``values`` are those of :func:`coverage_values`."""
    part = values[(values["panel"] == title) & (values["method"] == label)]
    per_repeat = part.pivot(index="repeat", columns="nominal", values="coverage")
    nominal = per_repeat.columns.to_numpy(dtype=float)
    return nominal, per_repeat.to_numpy() - nominal


def residual_figure(root: Path, name: str, scheme: str) -> list[Path]:
    """Draw observed minus nominal coverage against nominal coverage for MVE, QR and their conformalized versions.

    The methods are evaluated at the levels they have in the interval table: those of the models trained for QR, and
    the same for the others. Raw methods are drawn with open markers on dashed lines, conformalized ones with filled
    markers on solid lines, in the color of their raw method.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure = FIGURES[name]
    panels = GROUPS[figure.group]
    sizes = dataset_sizes(root)
    values = coverage_values(root, figure.group, scheme, RESIDUAL_SOURCES)
    curves = {}
    for title, _, _ in panels:
        for label in RESIDUAL_SOURCES:
            nominal, residual = residual_curve(values, title, label)
            curves[title, label] = (nominal, *mean_and_interval(residual))
    low = min(np.nanmin(mean - half) for _, mean, half in curves.values())
    high = max(np.nanmax(mean + half) for _, mean, half in curves.values())
    limits = (np.floor((low - 0.01) / 0.05) * 0.05, np.ceil((high + 0.01) / 0.05) * 0.05)  # every bar is inside
    numbers = []
    with plt.rc_context():  # the style ends with the figure
        matplotlib.rcdefaults()
        plt.rcParams.update(FOREST_STYLE | BOXED)
        rows = int(np.ceil(len(panels) / figure.columns))
        fig, axes = plt.subplots(rows, figure.columns, figsize=figure.size, sharex=True, sharey=True, squeeze=False)
        for position, (ax, (title, dataset, _)) in enumerate(zip(axes.ravel(), panels)):
            ax.axhline(0, color="black", linestyle=":", linewidth=1.0, zorder=1)
            for label in RESIDUAL_SOURCES:
                nominal, mean, half_width = curves[title, label]
                raw = RESIDUAL_SOURCES[label][1] == "raw"
                color = FOREST_COLORS[CONFORMAL[label][1] if label in CONFORMAL else label]  # that of the raw method
                ax.errorbar(
                    nominal, mean, yerr=half_width, color=color, linestyle="--" if raw else "-", linewidth=1.2, marker="o", markersize=3.6,
                    markerfacecolor="white" if raw else color, markeredgewidth=1.0, capsize=1.5, elinewidth=0.8, label=label,
                )  # fmt: skip
                numbers.append(pd.DataFrame({"panel": title, "method": label, "x": nominal, "mean": mean, "half_width": half_width}))
            ax.set_title(f"({'abcdefghi'[position]}) {title} ({sizes[dataset]:,})", loc="left", fontweight="bold")
            ax.set_xlim(0.1, 1.0)
            ax.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0])
            ax.set_ylim(*limits)
        for ax in axes[-1]:
            ax.set_xlabel("Nominal coverage")
        for ax in axes[:, 0]:
            ax.set_ylabel("Observed \u2212 nominal coverage")
        handles, names = axes[0][0].get_legend_handles_labels()
        fig.legend([h[0] for h in handles], names, loc="outside lower center", ncol=len(names), handlelength=2.4, markerscale=1.2)
        return save(fig, root, name, pd.concat(numbers, ignore_index=True), scheme)


# --- the midpoint of the quantile models ------------------------------------------------------


def empirical_quantile_levels(y, lower, upper, calibration, test, alpha) -> dict[str, tuple[float, float]]:
    """Return method -> (the share of the test targets at or below the lower bound, and below the upper one) for QR and CQR.

    The bounds are those of the models of the level ``alpha``, put in order first; those of CQR are moved by the
    conformal quantile of the calibration rows. A bound of a perfectly calibrated method has the level it was trained
    at: ``alpha / 2`` for the lower one and ``1 - alpha / 2`` for the upper one.
    """
    lower, upper = quantile_bounds(lower, upper)
    ends = {"QR": (lower, upper), "CQR": conformalize(y, lower, upper, calibration, alpha)}
    return {label: (float(np.mean(y[test] <= low[test])), float(np.mean(y[test] <= high[test]))) for label, (low, high) in ends.items()}


def quantile_level_values(root: Path, dataset: str, target: str | None, scheme: str) -> pd.DataFrame:
    """Return the observed quantile level of QR and CQR for every level of their models, side and repeat (draws averaged)."""
    redraws = load_analysis(root)["redraws"]
    rows = []
    for repeat in range(load_training(root)["repeats"]):
        table = target_table(root, dataset, target, repeat, scheme)
        y = table["y"].to_numpy()
        alphas = quantile_levels(table)
        observed = {(method, alpha, side): [] for method in ("QR", "CQR") for alpha in alphas for side in (0, 1)}
        for _, calibration, test in draws(table, "exchangeable", redraws, f"{dataset}/repeat_{repeat}"):
            for alpha in alphas:
                lower, upper = table[f"quantile_{alpha}_lower"].to_numpy(), table[f"quantile_{alpha}_upper"].to_numpy()
                for method, ends in empirical_quantile_levels(y, lower, upper, calibration, test, alpha).items():
                    for side in (0, 1):
                        observed[method, alpha, side].append(ends[side])
        for (method, alpha, side), found in observed.items():
            expected = alpha / 2 if side == 0 else 1 - alpha / 2
            rows.append((method, alpha, ("lower", "upper")[side], repeat, expected, float(np.mean(found))))
    return pd.DataFrame(rows, columns=["method", "alpha", "side", "repeat", "expected", "observed"])


def midpoint_samples(root: Path, dataset: str, target: str | None, scheme: str) -> tuple[np.ndarray, np.ndarray]:
    """Return the targets and the midpoints of the interval at ``sigma_alpha`` of the molecules held out in every repeat."""
    alpha = load_analysis(root)["sigma_alpha"]
    targets, midpoints = [], []
    for repeat in range(load_training(root)["repeats"]):
        table = target_table(root, dataset, target, repeat, scheme)
        lower, upper = quantile_bounds(table[f"quantile_{alpha}_lower"].to_numpy(), table[f"quantile_{alpha}_upper"].to_numpy())
        targets.append(table["y"].to_numpy())
        midpoints.append((lower + upper) / 2)
    return np.concatenate(targets), np.concatenate(midpoints)


def density(values: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Return the Gaussian kernel density estimate of ``values`` on ``grid``."""
    from scipy import stats

    return stats.gaussian_kde(values)(grid)


def midpoint_figure(root: Path, name: str, scheme: str) -> list[Path]:
    """Draw the quantile levels, or the distributions of the midpoint and of the target, of the 15 datasets.

    The quantile levels have QR and CQR at the levels of their models, as in the calibration curves: markers with
    error bars joined by a line, open and dashed for QR, filled and solid for CQR, in the color of QR; the black
    dotted diagonal is the perfect calibration; the title of each panel is inside it, in the upper left corner. The distributions are kernel density estimates, with the midpoint in
    the color of QR (it is the same for QR and CQR) and the target in black.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure = FIGURES[name]
    panels = forest_panels()
    sizes = dataset_sizes(root)
    quantile = figure.kind == "quantile"
    color = FOREST_COLORS["QR"]
    numbers = []
    with plt.rc_context():  # the style ends with the figure
        matplotlib.rcdefaults()
        plt.rcParams.update(FOREST_STYLE | BOXED)
        rows = int(np.ceil(len(panels) / figure.columns))
        fig, axes = plt.subplots(rows, figure.columns, figsize=figure.size, sharex=quantile, sharey=quantile, squeeze=False)
        for position, (ax, (title, dataset, target)) in enumerate(zip(axes.ravel(), panels)):
            if quantile:
                values = quantile_level_values(root, dataset, target, scheme)
                ax.plot([0, 1], [0, 1], color="black", linestyle=":", linewidth=1.0, zorder=1)
                for method in ("QR", "CQR"):
                    part = values[values["method"] == method]
                    expected = np.sort(part["expected"].unique())
                    per_repeat = part.pivot_table(index="repeat", columns="expected", values="observed")[expected].to_numpy()
                    mean, half_width = mean_and_interval(per_repeat)
                    ax.errorbar(
                        expected, mean, yerr=half_width, color=color, linestyle="--" if method == "QR" else "-", linewidth=1.2, marker="o", markersize=3.6,
                        markerfacecolor="white" if method == "QR" else color, markeredgewidth=1.0, capsize=1.5, elinewidth=0.8, label=method,
                    )  # fmt: skip
                    numbers.append(pd.DataFrame({"panel": title, "method": method, "x": expected, "mean": mean, "half_width": half_width}))
                ax.set_xlim(0, 1)
                ax.set_ylim(0, 1)
                ax.set_aspect("equal")
            else:
                y, midpoint = midpoint_samples(root, dataset, target, scheme)
                low, high = np.percentile(y, [0.5, 99.5])
                grid = np.linspace(low - 0.05 * (high - low), high + 0.05 * (high - low), 400)
                series = {"Target": (y, "black"), "Midpoint": (midpoint, color)}
                for label, (sample, line) in series.items():
                    heights = density(sample, grid)
                    ax.plot(grid, heights, color=line, linewidth=1.3, label=label)
                    numbers.append(pd.DataFrame({"panel": title, "series": label, "x": grid, "y": heights}))
                ax.set_ylim(bottom=0)
            label = f"({'abcdefghijklmno'[position]}) {title} ({sizes[dataset]:,})"
            if quantile:  # inside the box, in the upper left corner where the curves are not
                ax.text(0.04, 0.96, label, transform=ax.transAxes, ha="left", va="top", fontsize=plt.rcParams["axes.titlesize"], fontweight="bold")
            else:
                ax.set_title(label, loc="left", fontweight="bold")
        xlabel = {"quantile": "Nominal quantile level", "distribution": "Prediction or target value"}[figure.kind]
        for ax in axes[-1]:
            ax.set_xlabel(xlabel)
        for ax in axes[:, 0]:
            ax.set_ylabel("Observed quantile level" if quantile else "Density")
        handles, names = axes[0][0].get_legend_handles_labels()
        fig.legend([h[0] if isinstance(h, tuple) else h for h in handles], names, loc="outside lower center", ncol=len(names), handlelength=2.4, markerscale=1.2)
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
    if isinstance(figure, Forest):
        return forest_figure(root, name, scheme)
    if isinstance(figure, Selected):
        return residual_figure(root, name, scheme) if figure.kind == "residual" else selected_figure(root, name, scheme)
    if isinstance(figure, Midpoint):
        return midpoint_figure(root, name, scheme)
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
