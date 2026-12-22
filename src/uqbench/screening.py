"""The uncertainty-guided virtual screening of the antibiotic section (Figure 9 of the manuscript).

The models of a dataset that has a ``discovery`` set (``stokes``: the molecules
of the Broad Drug Repurposing Hub) predict those molecules in every repeat. The
figure follows the notebook of the original study ("3.3 Uncertainty-Informed
Virtual Screening for Antibiotic Discovery"):

A. the RMSE of the discovery molecules that remain when the least confident
   ones are left out, as a function of the fraction left out (the "confidence
   percentile");
B. the observed against the expected cumulative distribution of the absolute
   errors, with the normal interval that each method's standard deviation
   gives;
C. the experimental hit rate (an OD600 below 0.2) of the 50 molecules with the
   lowest predicted OD600, again as the least confident ones are left out. The
   dash-dotted line is the hit rate of the 50 without any filtering (the mean of
   the methods, which differ little).

Everything is the mean over the repeats and its 95% confidence interval
(Student's t). The calibrated methods, CMVE and CQR, are calibrated in each
repeat on one of two sets, which gives two versions of the figure: the first of
the two held-back subsets of the repeat (``heldout``, the figure ``stokes``) or
the validation molecules of the repeat (``validation``, ``stokes-validation``).
Conformalizing adds the same amount to the half-width of every interval, so it
does not change the ranking of the molecules by uncertainty: QR and CQR (and
MVE and CMVE) give the same curves in A and C, where they overlap.

Departures from the notebook. (1) The standard deviation of QR and CQR is the
half-width of the interval of the quantile models at the level ``sigma_alpha`` of
``config/analysis.yaml`` (0.3173, one standard deviation on each side), divided by
the standard deviations of its probability; the notebook used the models at 0.3,
which the Stokes models do not include. (2) The quantile models of Chemprop can
give a pair of bounds in the wrong order (the lower above the upper). The notebook
squares the signed half-width, which orders QR and CQR differently; here the two
bounds are sorted first (:func:`uqbench.metrics.quantile_bounds`), and molecules are
ranked by the width itself, which stays in order when the conformal shift is
negative. A conformal interval that is empty (a negative width) is the most
confident one and covers nothing. The number of inverted pairs is reported with
the figure. (3) A molecule without an uncertainty is the least confident one and is
never within an interval; one with an infinite uncertainty is within every interval.

The figure is drawn in the style of the other figures of the main text
(:data:`uqbench.figures.FOREST_STYLE`): three square panels in a row, the colors of
the forest plots, a calibrated method solid and its uncalibrated counterpart dashed,
and one legend under the panels.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import store
from .figures import BOXED, CUTOFFS, FOREST_COLORS, FOREST_STYLE, LEVELS, calibration_curve, confidence_curve, mean_and_interval, save
from .metrics import load_analysis, normal_quantile, quantile_bounds
from .scenario_metrics import estimates

LABELS = ("Ensemble", "Dropout", "Evidential", "MVE", "QR", "CMVE", "CQR")  # the sequence of the manuscript
BY_MODEL = {
    ("ensemble", "raw"): "Ensemble",
    ("dropout", "raw"): "Dropout",
    ("evidential", "raw"): "Evidential",
    ("mve", "raw"): "MVE",
    ("quantile", "raw"): "QR",
    ("mve", "conformal"): "CMVE",
    ("quantile", "conformal"): "CQR",
}
CALIBRATIONS = ("heldout", "validation")
FIGURES = {"stokes": "heldout", "stokes-validation": "validation"}  # figure name -> the calibration set
DATASET = "stokes"
TOP = 50  # the shortlist: the molecules with the lowest predicted OD600
LIMIT = 0.2  # a hit has an OD600 below this
COLORS = FOREST_COLORS | {"CMVE": FOREST_COLORS["MVE"], "CQR": FOREST_COLORS["QR"]}  # a calibrated method has the color of its counterpart
DASHED = ("MVE", "QR")  # uncalibrated, beside the calibrated methods that have their color
TITLES = ("Confidence curves", "Calibration curves", f"Hit rate of the top {TOP}")


def hit_rate_curve(y: np.ndarray, prediction: np.ndarray, uncertainty: np.ndarray, k: int = TOP, limit: float = LIMIT) -> tuple[np.ndarray, float]:
    """Return the hit rate of the ``k`` lowest predictions at each cutoff of ``CUTOFFS``, and the rate without filtering.

    At a cutoff, the molecules of the shortlist whose uncertainty is above the
    ``1 - cutoff`` quantile of the shortlist's uncertainties (nearest value) are
    left out. A molecule without an uncertainty is the least confident one, and a negative uncertainty (an empty
    interval) the most confident one.
    """
    chosen = np.argsort(prediction, kind="stable")[:k]
    uncertainty = np.where(np.isnan(uncertainty[chosen]), np.inf, uncertainty[chosen])
    hits = y[chosen] < limit
    thresholds = np.quantile(uncertainty, 1 - CUTOFFS, method="nearest")
    return np.array([hits[uncertainty <= threshold].mean() for threshold in thresholds]), float(hits.mean())


def calibration_rows(held: pd.DataFrame, validation: pd.DataFrame, calibration: str) -> np.ndarray:
    """Return which of the held-back then validation molecules calibrate: the first held-back subset, or the validation set."""
    if calibration == "heldout":
        return np.r_[(held["subset"] == held["subset"].min()).to_numpy(), np.zeros(len(validation), bool)]
    if calibration == "validation":
        return np.r_[np.zeros(len(held), bool), np.ones(len(validation), bool)]
    raise ValueError(f"unknown calibration set '{calibration}'; the calibration sets are: {', '.join(CALIBRATIONS)}")


def sorted_quantile_pair(table: pd.DataFrame, alpha: float) -> pd.DataFrame:
    """Return the table with the two quantile bounds of level ``alpha`` in order (the other columns as they are)."""
    lower, upper = f"quantile_{alpha}_lower", f"quantile_{alpha}_upper"
    if lower not in table:
        return table
    table = table.copy()
    table[lower], table[upper] = quantile_bounds(table[lower].to_numpy(float), table[upper].to_numpy(float))
    return table


def replicate_outputs(
    held: pd.DataFrame, validation: pd.DataFrame, discovery: pd.DataFrame, calibration: str, alpha: float
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Return label -> (prediction, uncertainty, variance, measured value) of the discovery molecules of one repeat.

    The calibrated methods are calibrated on the molecules ``calibration`` names. The uncertainty ranks the molecules
    (a standard deviation, negative for an empty conformal interval; infinite if the method has none for the molecule),
    and the variance is what the calibration curve takes (zero for an empty interval, not a number if there is none).
    """
    columns = [name for name in discovery if name in held and name in validation]
    table = sorted_quantile_pair(pd.concat([held[columns], validation[columns], discovery[columns]], ignore_index=True), alpha)
    rows = np.r_[calibration_rows(held, validation, calibration), np.zeros(len(discovery), bool)]
    test = np.r_[np.zeros(len(held) + len(validation), bool), np.ones(len(discovery), bool)]
    y = table["y"].to_numpy()[test]
    z = normal_quantile(1 - alpha)
    outputs = {}
    for method, kind, mean, sigma, *_ in estimates(table, rows, alpha):
        if (method, kind) not in BY_MODEL:  # the figure calibrates MVE and QR only
            continue
        if method == "quantile":
            sigma = sigma / z  # a half-width: in standard deviations
        with np.errstate(invalid="ignore"):
            uncertainty = np.where(np.isnan(sigma), np.inf, sigma)
            variance = np.where(np.isnan(sigma), np.nan, np.maximum(sigma, 0.0) ** 2)
        outputs[BY_MODEL[method, kind]] = (mean[test], uncertainty[test], variance[test], y)
    return {label: outputs[label] for label in LABELS if label in outputs}


def repeats_of(root: Path, dataset: str, scheme: str) -> list[int]:
    """Return the repeats that have predictions of the dataset in the scheme."""
    repeats = [repeat for _, repeat in store.manifest_folds(root, scheme, [dataset])]
    if not repeats:
        raise ValueError(f"no predictions of '{dataset}' in the scheme '{scheme}'; the antibiotic data are in the random scheme: use --scheme random")
    return repeats


def inverted_bounds(root: Path, dataset: str, scheme: str, alpha: float) -> tuple[int, int]:
    """Return how many of the quantile pairs of the discovery molecules (all repeats) have the lower bound above the upper
    one, and how many pairs there are."""
    inverted = total = 0
    for repeat in repeats_of(root, dataset, scheme):
        discovery = store.load_predictions(root, scheme, dataset, repeat, part="discovery")
        lower, upper = discovery[f"quantile_{alpha}_lower"].to_numpy(float), discovery[f"quantile_{alpha}_upper"].to_numpy(float)
        inverted += int((lower > upper).sum())
        total += len(discovery)
    return inverted, total


def screening_curves(root: Path, dataset: str, scheme: str, calibration: str, alpha: float) -> dict[str, dict[str, np.ndarray]]:
    """Return panel -> label -> array (repeats x points) of the curves; ``baseline`` is the hit rate without filtering."""
    repeats = repeats_of(root, dataset, scheme)
    if len(repeats) < 2:
        raise ValueError(f"'{dataset}' has {len(repeats)} repeat of predictions in the scheme '{scheme}'; a figure needs at least 2 repeats to have confidence intervals")
    curves: dict[str, dict[str, list]] = {panel: {label: [] for label in LABELS} for panel in ("rmse", "calibration", "hit_rate", "baseline")}
    for repeat in repeats:
        held = store.load_predictions(root, scheme, dataset, repeat)
        validation = store.load_predictions(root, scheme, dataset, repeat, part="validation")
        discovery = store.load_predictions(root, scheme, dataset, repeat, part="discovery")
        for label, (prediction, uncertainty, variance, y) in replicate_outputs(held, validation, discovery, calibration, alpha).items():
            hit_rate, baseline = hit_rate_curve(y, prediction, uncertainty)
            curves["rmse"][label].append(confidence_curve(y, prediction, uncertainty))
            curves["calibration"][label].append(calibration_curve(y, prediction, variance))
            curves["hit_rate"][label].append(hit_rate)
            curves["baseline"][label].append(baseline)
    missing = [label for label in LABELS if len(curves["rmse"][label]) != len(repeats)]
    if missing:
        raise ValueError(f"no {', '.join(missing)} predictions of '{dataset}' at the level {alpha} in every repeat: the models of that level are missing")
    return {panel: {label: np.array(values) for label, values in labelled.items()} for panel, labelled in curves.items()}


def numbers_of(curves: dict[str, dict[str, np.ndarray]]) -> pd.DataFrame:
    """Return the numbers of the three panels: panel, label, x, mean and half-width of the 95% interval."""
    rows = []
    for panel, kind, x, labels in (("A", "rmse", CUTOFFS, LABELS), ("B", "calibration", LEVELS, LABELS), ("C", "hit_rate", CUTOFFS, LABELS)):
        for label in labels:
            mean, half = mean_and_interval(curves[kind][label])
            rows += [{"panel": panel, "label": label, "x": position, "mean": m, "ci": h} for position, m, h in zip(x, mean, half)]
        if panel == "C":
            for label in labels:
                mean, half = mean_and_interval(curves["baseline"][label])
                rows.append({"panel": panel, "label": f"{label} (no confidence)", "x": np.nan, "mean": float(mean), "ci": float(half)})
    return pd.DataFrame(rows)


def screening_figure(root: Path, name: str, scheme: str = "random", alpha: float | None = None) -> list[Path]:
    """Draw the figure of the screening calibrated on one of the two sets, and write its numbers. Return the files.

    ``alpha`` is the level of the standard deviation of the quantile models: that of ``config/analysis.yaml`` if not given.
    """
    if name not in FIGURES:
        raise ValueError(f"no screening figure '{name}'; the figures are: {', '.join(FIGURES)}")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    alpha = load_analysis(root)["sigma_alpha"] if alpha is None else alpha
    curves = screening_curves(root, DATASET, scheme, FIGURES[name], alpha)
    # the hit rate of the shortlist without filtering is nearly the same for all the methods: one line, their mean
    unfiltered = float(np.mean([curves["baseline"][label].mean() for label in LABELS]))
    with plt.rc_context():  # the style ends with the figure
        matplotlib.rcdefaults()
        plt.rcParams.update(FOREST_STYLE | BOXED)
        fig, axes = plt.subplots(1, 3, figsize=(7.0, 3.0))
        for ax, title, letter in zip(axes, TITLES, "abc"):
            ax.set_title(f"({letter}) {title}", loc="left", fontweight="bold")
            ax.set_box_aspect(1)
        for ax, kind, x in zip(axes, ("rmse", "calibration", "hit_rate"), (CUTOFFS, LEVELS, CUTOFFS)):
            for label in LABELS:
                mean, half = mean_and_interval(curves[kind][label])
                ax.plot(x, mean, color=COLORS[label], linewidth=1.3, linestyle="--" if label in DASHED else "-", label=label)
                top = None if kind == "rmse" else 1.0  # a coverage and a hit rate are at most 1
                ax.fill_between(x, np.clip(mean - half, 0, top), np.clip(mean + half, None, top), color=COLORS[label], alpha=0.18, linewidth=0)
            ax.set_xlim(0, 1)
        axes[0].set(xlabel="Confidence percentile", ylabel="RMSE", xticks=[0, 0.2, 0.4, 0.6, 0.8, 1.0])
        axes[1].plot([0, 1], [0, 1], color="0.45", linestyle=":", linewidth=1.0, zorder=1)
        axes[1].set(xlabel="Nominal coverage", ylabel="Observed coverage", ylim=(0, 1), xticks=[0, 0.2, 0.4, 0.6, 0.8, 1.0])
        axes[2].axhline(unfiltered, color="0.45", linestyle="-.", linewidth=1.0, zorder=1)
        axes[2].set(xlabel="Confidence percentile", ylabel="Experimental hit rate", ylim=(0.25, 1.05), xticks=[0, 0.2, 0.4, 0.6, 0.8, 1.0])
        handles, names = axes[1].get_legend_handles_labels()
        handles.append(Line2D([0], [0], color="0.45", linestyle="-.", linewidth=1.0))
        fig.legend(handles, [*names, "No filtering"], loc="outside lower center", ncol=len(handles), handlelength=1.8)
        return save(fig, root, name, numbers_of(curves), scheme)


def screening_figures_all(root: Path, names: list[str] | None = None, scheme: str = "random") -> bool:
    """Draw the screening figures (all by default). Return whether every one was drawn."""
    alpha = load_analysis(root)["sigma_alpha"]
    ok = True
    for name in names or list(FIGURES):
        try:
            files = screening_figure(root, name, scheme, alpha)
            inverted, total = inverted_bounds(root, DATASET, scheme, alpha)
        except (store.PredictionError, ValueError) as error:
            print(f"  {name}: {error}")
            ok = False
            continue
        print(f"{name}: {', '.join(str(path.relative_to(root)) for path in files)}")
        print(f"  {inverted} of {total} quantile intervals of the discovery molecules (level {alpha}) have the lower bound above the upper one; they are sorted")
    return ok
