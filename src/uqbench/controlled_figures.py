"""Figures of the controlled experiments, drawn from ``results/controlled/metrics_groups.csv``.

``noise-ga``
    The mean standard deviation that each method predicts for the molecules
    with the larger and with the smaller noise (systematic noise on the
    group-additivity pool), against the noise that was added.
``parity-ga``
    Figure 1 of the manuscript: the CQR prediction, with its standard deviation as the error bar, against the
    clean target, for one random test molecule from each 4 kcal/mol bin of the target enthalpy between -100 and
    100 kcal/mol that has any, in each of three groups (no nitrogen and low noise, nitrogen and high noise; and all
    molecules, for noise by the sign of the enthalpy).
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

from .figures import FOREST_COLORS, FOREST_STYLE, load_predictions, quantile_outputs, save
from .metrics import quantile_levels
from .scenarios import SCHEME
from .store import PredictionError

MIN_BIN = 30
LABELS = {  # in the sequence of the manuscript, which is that of the figures
    ("ensemble", "raw"): "Ensemble",
    ("dropout", "raw"): "Dropout",
    ("evidential", "raw"): "Evidential",
    ("mve", "raw"): "MVE",
    ("quantile", "raw"): "QR",
    ("mve", "conformal"): "CMVE",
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
    "parity-ga": ControlledFigure(
        "parity", ("noise20_nitrogen", "noise20_half"),
        ("Nitrogen: Absent\nNoise: Low", "Nitrogen: Present\nNoise: High", "Enthalpy: Negative → Positive\nNoise: Low → High"), (9.0, 3.0), "kcal/mol",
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
    rows = rows[[pair in LABELS for pair in zip(rows["method"], rows["calibration"])]]  # the measures also hold CEnsemble, ...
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
    missing = [scenario for scenario in figure.scenarios if scenario not in set(table["scenario"])]
    if missing:
        raise ValueError(f"{name} needs the scenarios {', '.join(figure.scenarios)} in metrics_groups.csv; missing: {', '.join(missing)}")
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
        np.atleast_1d(axes)[0].set_ylabel(f"Error or standard deviation ({figure.unit})")
        np.atleast_1d(axes)[0].legend(loc="upper right")
        return save(fig, root, name, numbers, SCHEME)


PARITY_EDGES = np.linspace(-100, 100, 51)  # 50 bins of 4 kcal/mol of the target enthalpy: the axis of Figure 1


def parity_points(table: pd.DataFrame, has_nitrogen: bool | None, edges: np.ndarray = PARITY_EDGES, seed: int = 42) -> pd.DataFrame:
    """Return one random test molecule from every bin of the target enthalpy that has any, for a parity plot (Figure 1).

    The molecules are those with or without nitrogen, or any. A bin is ``[edges[i], edges[i+1])`` and molecules outside
    ``edges`` are not drawn. ``target`` is the clean label, ``prediction`` the midpoint of the conformalized
    quantile interval (CQR) and ``sigma`` its half width divided by the normal quantile of
    its coverage, so that it is one standard deviation. The rows keep their index in ``table`` and are in the order of the bins.
    """
    alpha = quantile_levels(table)[0]
    midpoint, variance = quantile_outputs(table, (table["subset"] == 0).to_numpy(), alpha)["CQR"]
    test = table[table["subset"] == 1]
    group = test if has_nitrogen is None else test[test["has_nitrogen"] == has_nitrogen]
    bins = pd.cut(group["y_clean"], edges, right=False)
    chosen = group.groupby(bins, observed=True).sample(n=1, random_state=seed).index
    return pd.DataFrame({"target": table.loc[chosen, "y_clean"], "prediction": midpoint[chosen], "sigma": np.sqrt(variance[chosen])})


def parity_figure(root: Path, name: str) -> list[Path]:
    """Draw Figure 1 of the manuscript from the predictions of the two scenarios of noise on the group-additivity pool."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure = CONTROLLED_FIGURES[name]
    nitrogen, half = (load_predictions(root, scenario, 0, SCHEME) for scenario in figure.scenarios)
    panels = {"a": parity_points(nitrogen, False), "b": parity_points(nitrogen, True), "c": parity_points(half, None)}
    colors = matplotlib.colormaps["inferno"]([1 / 3, 1 / 3, 2 / 3])  # violet for the nitrogen scenario, orange for the other
    numbers = pd.concat([points.assign(panel=panel) for panel, points in panels.items()], ignore_index=True)[["panel", "target", "prediction", "sigma"]]
    with plt.rc_context():
        matplotlib.rcdefaults()
        plt.rcParams.update({"svg.fonttype": "none"})
        fig, axes = plt.subplots(1, 3, tight_layout=True, sharey=True, sharex=True, figsize=figure.size)
        for ax, (panel, points), color, title in zip(axes, panels.items(), colors, figure.titles):
            ax.errorbar(points["target"], points["prediction"], yerr=points["sigma"], fmt="o", ms=2.5, color=color, capsize=2)
            ax.set_title(title)
            ax.set_xlabel(f"Target Enthalpy ({figure.unit})")
        axes[0].set_xlim(-100, 100)
        axes[0].set_ylim(-100, 100)
        axes[0].set_yticks([-100, -50, 0, 50, 100])
        axes[0].set_ylabel(f"Predicted Enthalpy ({figure.unit})")
        return save(fig, root, name, numbers, SCHEME)


def draw_controlled(root: Path, name: str) -> list[Path]:
    """Draw one figure of the controlled experiments. Return the files written."""
    kinds = {"noise": noise_figure, "parity": parity_figure, "bins": bins_figure}
    return kinds[CONTROLLED_FIGURES[name].kind](root, name)


def controlled_figures_all(root: Path, names: list[str] | None = None) -> bool:
    """Draw the named figures (default: all). Return whether every name was known."""
    unknown = [name for name in names or [] if name not in CONTROLLED_FIGURES]
    if unknown:
        print(f"unknown figures: {', '.join(unknown)}; known: {', '.join(CONTROLLED_FIGURES)}")
        return False
    complete = True
    for name in names or list(CONTROLLED_FIGURES):
        try:
            files = draw_controlled(root, name)
        except (ValueError, PredictionError) as error:  # what the figure needs is not there yet
            print(f"{name}: {error}")
            complete = False
            continue
        for path in files:
            print(path.relative_to(root))
    return complete
