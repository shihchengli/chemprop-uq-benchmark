"""Figures of the controlled experiments, drawn from ``results/controlled/metrics_groups.csv``.

``noise-ga``
    The mean standard deviation that each method predicts for the molecules
    with the larger and with the smaller noise (systematic noise on the
    group-additivity pool), against the noise that was added.
``noise-qm9``
    The mean absolute error and the mean standard deviation of the conformalized
    methods (CMVE, CQR) by bin of the QM9 enthalpy, for molecules inside and
    outside the domain of the models (domain shift).
``error-curve``
    The same by bin for noise on all molecules, noise on the molecules with a
    nitrogen atom, and training on molecules without nitrogen.

Bins with fewer than ``MIN_BIN`` molecules are left out of the curves. The
enthalpy is in Hartree, as in the models. Figures are written to
``figures/controlled/`` as PDF, PNG and SVG, with their numbers as CSV.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .figures import FOREST_COLORS, FOREST_STYLE, save
from .scenarios import SCHEME

MIN_BIN = 30
LABELS = {
    ("ensemble", "raw"): "Ensemble",
    ("dropout", "raw"): "Dropout",
    ("mve", "raw"): "MVE",
    ("mve", "conformal"): "CMVE",
    ("evidential", "raw"): "Evidential",
    ("quantile", "raw"): "QR",
    ("quantile", "conformal"): "CQR",
}
COLORS = FOREST_COLORS | {"CMVE": FOREST_COLORS["MVE"], "CQR": FOREST_COLORS["QR"]}
NOISE_GROUPS = {"True": "high", "False": "low"}


@dataclass(frozen=True)
class ControlledFigure:
    kind: str  # "noise" or "bins"
    scenarios: tuple[str, ...]
    titles: tuple[str, ...]
    size: tuple[float, float]
    unit: str


CONTROLLED_FIGURES = {
    "noise-ga": ControlledFigure(
        "noise", ("noise20_nitrogen", "noise20_half"),
        ("Noise on molecules with nitrogen", "Noise on molecules with positive enthalpy"), (7.0, 3.0), "kcal/mol",
    ),  # fmt: skip
    "noise-qm9": ControlledFigure(
        "bins", ("heavy_atoms_h298", "values_split_h298"),
        ("Trained on 7 to 9 heavy atoms", "Trained on H298 below -350 Ha"), (7.0, 3.0), "Ha",
    ),  # fmt: skip
    "error-curve": ControlledFigure(
        "bins", ("qm9_noise5", "qm9_noise5_nitrogen", "nitrogen_free_h298"),
        ("Noise on all molecules", "Noise on molecules with nitrogen", "Trained without nitrogen"), (7.0, 3.0), "Ha",
    ),  # fmt: skip
}


def label_of(method: str, calibration: str) -> str:
    """The name of a method in the figures: CMVE and CQR are the conformalized MVE and quantile models."""
    return LABELS[method, calibration]


def noise_values(table: pd.DataFrame, scenario: str) -> pd.DataFrame:
    """The mean standard deviation of each method for the molecules with larger (``high``) and smaller noise."""
    rows = table[(table["scenario"] == scenario) & (table["grouping"] == "noise")].copy()
    rows["method"] = [label_of(method, calibration) for method, calibration in zip(rows["method"], rows["calibration"])]
    rows["group"] = rows["group"].map(NOISE_GROUPS)
    return rows[["scenario", "method", "group", "n", "mae", "mean_sigma", "coverage"]].reset_index(drop=True)


def bin_series(table: pd.DataFrame, scenario: str) -> pd.DataFrame:
    """The error and standard deviation of the conformalized methods by bin and domain, for bins with enough molecules."""
    rows = table[(table["scenario"] == scenario) & (table["grouping"] == "domain_bin") & (table["calibration"] == "conformal")].copy()
    rows["method"] = [label_of(method, calibration) for method, calibration in zip(rows["method"], rows["calibration"])]
    parts = rows["group"].str.split("|", expand=True)
    rows["domain"] = parts[0] == "True"
    rows["centre"] = parts[1].astype(int)
    rows = rows[rows["n"] >= MIN_BIN]
    return rows[["scenario", "method", "domain", "centre", "n", "mae", "mean_sigma", "coverage"]].sort_values(["method", "domain", "centre"]).reset_index(drop=True)


def read_groups(root: Path) -> pd.DataFrame:
    return pd.read_csv(root / "results" / SCHEME / "metrics_groups.csv")


def noise_figure(root: Path, name: str) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure = CONTROLLED_FIGURES[name]
    table = read_groups(root)
    methods = list(LABELS.values())
    numbers = pd.concat([noise_values(table, scenario) for scenario in figure.scenarios], ignore_index=True)
    with plt.rc_context():
        matplotlib.rcdefaults()
        plt.rcParams.update(FOREST_STYLE)
        fig, axes = plt.subplots(1, len(figure.scenarios), figsize=figure.size, sharey=True)
        for ax, scenario, title in zip(axes, figure.scenarios, figure.titles):
            values = numbers[numbers["scenario"] == scenario]
            x = np.arange(len(methods))
            for offset, group, alpha in ((-0.2, "low", 0.45), (0.2, "high", 1.0)):
                heights = [values[(values["method"] == m) & (values["group"] == group)]["mean_sigma"].iloc[0] for m in methods]
                ax.bar(x + offset, heights, 0.38, color=[COLORS[m] for m in methods], alpha=alpha, label=f"{group} noise")
            ax.set_xticks(x, methods, rotation=45, ha="right")
            ax.set_title(title, loc="left")
        axes[0].set_ylabel(f"Mean predicted standard deviation ({figure.unit})")
        axes[0].legend(handles=[plt.Rectangle((0, 0), 1, 1, color="0.4", alpha=a) for a in (0.45, 1.0)], labels=["smaller noise", "larger noise"])
        return save(fig, root, name, numbers, SCHEME)


def bins_figure(root: Path, name: str) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure = CONTROLLED_FIGURES[name]
    table = read_groups(root)
    numbers = pd.concat([bin_series(table, scenario) for scenario in figure.scenarios], ignore_index=True)
    with plt.rc_context():
        matplotlib.rcdefaults()
        plt.rcParams.update(FOREST_STYLE)
        fig, axes = plt.subplots(1, len(figure.scenarios), figsize=figure.size, sharey=True)
        for ax, scenario, title in zip(np.atleast_1d(axes), figure.scenarios, figure.titles):
            values = numbers[numbers["scenario"] == scenario]
            for domain, style in ((True, {"linestyle": "-", "marker": "o"}), (False, {"linestyle": "--", "marker": "o", "markerfacecolor": "white"})):
                part = values[values["domain"] == domain]
                if part.empty:
                    continue
                first = part[part["method"] == "CQR"]
                ax.plot(first["centre"], first["mae"], color="black", label="Mean absolute error" if domain else None, **style)
                for method in ("CMVE", "CQR"):
                    one = part[part["method"] == method]
                    ax.plot(one["centre"], one["mean_sigma"], color=COLORS[method], label=f"{method} standard deviation" if domain else None, **style)
            ax.set_xlabel(f"H298, centre of the bin ({figure.unit})")
            ax.set_yscale("log")
            ax.set_title(title, loc="left")
        np.atleast_1d(axes)[0].set_ylabel(f"({figure.unit})")
        np.atleast_1d(axes)[0].legend(loc="upper right")
        return save(fig, root, name, numbers, SCHEME)


def draw_controlled(root: Path, name: str) -> list[Path]:
    """Draw one figure of the controlled experiments. Return the files written."""
    return (noise_figure if CONTROLLED_FIGURES[name].kind == "noise" else bins_figure)(root, name)


def controlled_figures_all(root: Path, names: list[str] | None = None) -> bool:
    """Draw the named figures (default: all). Return whether every name was known."""
    unknown = [name for name in names or [] if name not in CONTROLLED_FIGURES]
    if unknown:
        print(f"unknown figures: {', '.join(unknown)}; known: {', '.join(CONTROLLED_FIGURES)}")
        return False
    for name in names or list(CONTROLLED_FIGURES):
        for path in draw_controlled(root, name):
            print(path.relative_to(root))
    return True
