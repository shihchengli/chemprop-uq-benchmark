"""Figures of the manuscript, drawn from the prediction files.

Each figure is written to ``figures/`` under the file name the manuscript
uses, as PDF and PNG, next to a CSV file with the numbers that are drawn.

Confidence curves
    For one dataset and target, the held-back molecules of a repeat are ranked
    by the uncertainty a method gives them. For each cutoff c (0, 0.02, ...,
    0.98) the fraction c of molecules with the largest uncertainty is removed
    and the root mean squared error of the rest is computed. As in the original
    study, the threshold is the quantile 1 - c of the uncertainties (the nearest
    observed value), and molecules at or below it are kept. The curve drawn is
    the mean over the repeats, with the 95% confidence interval of that mean
    (Student's t).

    Only the order of the uncertainties matters here, so nothing is calibrated
    and all held-back molecules of a repeat are used. For the same reason the
    quantile model stands for conformal quantile regression too: calibration
    moves both ends of every interval by the same amount, which does not change
    the order of the widths. The quantile model is the one trained at
    ``sigma_alpha`` (``config/analysis.yaml``); its prediction is the midpoint
    of the interval and its uncertainty is the width. An evidential variance
    that is infinite counts as the largest uncertainty.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import load_analysis, mean_and_variance
from .predict import PREDICTIONS_DIR
from .train import load_training

FIGURES_DIR = Path("figures")
CUTOFFS = np.arange(0, 1, 0.02)

# One color and one line style per method, the same in every figure. Colors are
# positions in the color cycle of the style sheet.
METHODS = {
    "Dropout": ("dropout", "C0", (0, (4, 1.5))),
    "Ensemble": ("ensemble", "C1", (0, (1, 1))),
    "MVE": ("mve", "C2", (0, (4, 1.5, 1, 1.5))),
    "Evidential": ("evidential", "C3", (0, (6, 1.5, 1, 1.5, 1, 1.5))),
    "QR": ("quantile", "C6", "solid"),
}

# file name -> list of panels: (title, dataset, target, unit of the target)
CONFIDENCE_FIGURES = {
    "rmse_higher-N": [
        ("QM9 Dipole", "qm9_dipole", "mu", "D"),
        ("Enamine", "enamine", "score", "kcal/mol"),
    ],
}


def method_outputs(table: pd.DataFrame, method: str, sigma_alpha: float) -> tuple[np.ndarray, np.ndarray]:
    """Return the prediction and the uncertainty a method gives every row (any monotonic scale)."""
    if method == "quantile":
        lower = table[f"quantile_{sigma_alpha}_lower"].to_numpy()
        upper = table[f"quantile_{sigma_alpha}_upper"].to_numpy()
        return (lower + upper) / 2, upper - lower
    with np.errstate(divide="ignore"):
        return mean_and_variance(table, method)


def confidence_curve(y: np.ndarray, prediction: np.ndarray, uncertainty: np.ndarray) -> np.ndarray:
    """Return the RMSE of the molecules kept at each cutoff of ``CUTOFFS``."""
    if np.isnan(uncertainty).any():
        raise ValueError("an uncertainty is not a number")
    squared = (prediction - y) ** 2
    curve = []
    for cutoff in CUTOFFS:
        threshold = np.quantile(uncertainty, 1 - cutoff, method="nearest")
        curve.append(np.sqrt(squared[uncertainty <= threshold].mean()))
    return np.array(curve)


def confidence_curves(root: Path, dataset: str, target: str) -> pd.DataFrame:
    """Return the confidence curve of every method in every repeat: one row per method, repeat and cutoff."""
    sigma_alpha = load_analysis(root)["sigma_alpha"]
    rows = []
    for repeat in range(load_training(root)["repeats"]):
        predictions = pd.read_csv(root / PREDICTIONS_DIR / dataset / f"repeat_{repeat}.csv")
        table = predictions[predictions["target"] == target].reset_index(drop=True)
        if table.empty:
            raise ValueError(f"{dataset}: no predictions for target {target}")
        y = table["y"].to_numpy()
        for label, (method, _, _) in METHODS.items():
            prediction, uncertainty = method_outputs(table, method, sigma_alpha)
            part = pd.DataFrame({"cutoff": CUTOFFS, "rmse": confidence_curve(y, prediction, uncertainty)})
            part.insert(0, "repeat", repeat)
            part.insert(0, "method", label)
            part["molecules"] = len(y)
            part["infinite_uncertainties"] = int(np.isinf(uncertainty).sum())
            rows.append(part)
    return pd.concat(rows, ignore_index=True)


def mean_and_interval(curves: pd.DataFrame, level: float = 0.95) -> pd.DataFrame:
    """Average the curves over the repeats: mean and half-width of its confidence interval (Student's t)."""
    from scipy import stats

    groups = curves.groupby(["method", "cutoff"], sort=False)["rmse"]
    summary = groups.agg(mean="mean", std=lambda values: values.std(ddof=1), repeats="count").reset_index()
    summary["half_width"] = stats.t.ppf((1 + level) / 2, summary["repeats"] - 1) * summary["std"] / np.sqrt(summary["repeats"])
    return summary


def confidence_figure(root: Path, name: str) -> list[Path]:
    """Draw one confidence-curve figure and write it with its numbers. Return the files written."""
    import matplotlib.pyplot as plt

    from .plotting.publication_plotting import save_publication_figure, use_publication_style

    panels = CONFIDENCE_FIGURES[name]
    use_publication_style(preset="double", figsize=(7.0, 3.2))
    fig, axes = plt.subplots(1, len(panels), squeeze=False)
    numbers = []
    for ax, (title, dataset, target, unit) in zip(axes[0], panels):
        summary = mean_and_interval(confidence_curves(root, dataset, target))
        summary.insert(0, "panel", title)
        numbers.append(summary)
        for label, (_, color, linestyle) in METHODS.items():
            curve = summary[summary["method"] == label]
            ax.plot(curve["cutoff"], curve["mean"], color=color, linestyle=linestyle, label=label)
            ax.fill_between(
                curve["cutoff"],
                curve["mean"] - curve["half_width"],
                curve["mean"] + curve["half_width"],
                color=color,
                alpha=0.2,
                linewidth=0,
            )
        ax.set(title=title, xlabel="Confidence percentile cutoff", ylabel=f"RMSE ({unit})", xlim=(0, 1))
    axes[0][0].legend(handlelength=3.5)
    stem = root / FIGURES_DIR / name
    files = save_publication_figure(fig, stem, close=True)
    table = stem.with_suffix(".csv")
    pd.concat(numbers, ignore_index=True).to_csv(table, index=False, float_format="%.6g", lineterminator="\n")
    return [*files, table]


def figures_all(root: Path, names: list[str] | None = None) -> bool:
    """Draw the named figures (default: all). Return whether every name was known."""
    unknown = [name for name in names or [] if name not in CONFIDENCE_FIGURES]
    if unknown:
        print(f"unknown figures: {', '.join(unknown)}; known: {', '.join(CONFIDENCE_FIGURES)}")
        return False
    for name in names or list(CONFIDENCE_FIGURES):
        for path in confidence_figure(root, name):
            print(path.relative_to(root))
    return True
