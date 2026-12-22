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

``error-curve-qm9``, ``noise-qm9-avg``, ``noise-qm9-scatter``
    The figures of the notebooks of the manuscript for the QM9 scenarios, drawn from the CQR prediction and its standard
    deviation (the notebooks plotted the variance): the confidence curves of three scenarios of noise and domain
    shift (Figure 3), the mean absolute error and the mean standard deviation by number of heavy atoms and by bin of the
    enthalpy (Figure 2), and the absolute error of every test molecule against its size or enthalpy and against its
    standard deviation.

Bins with fewer than ``MIN_BIN`` molecules are left out of the curves. The
enthalpy is in Hartree, as in the models. Figures are written to
``figures/controlled/`` as PDF, PNG and SVG, with their numbers as CSV.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .figures import BOXED, CUTOFFS, FOREST_COLORS, FOREST_STYLE, confidence_curve, load_predictions, quantile_outputs, save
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
    "error-curve-qm9": ControlledFigure(
        "confidence", ("qm9_noise5", "qm9_noise5_nitrogen", "nitrogen_free_h298"),
        ("Noise added to all molecules", "Noise added to N-containing only", "No added noise, trained on N-free only"), (3.0, 2.6), "Ha",
    ),  # fmt: skip
    "noise-qm9-avg": ControlledFigure(
        "averages", ("heavy_atoms_h298", "values_split_h298"), ("", ""), (5.0, 2.4), "Ha",
    ),  # fmt: skip
    "noise-qm9-scatter": ControlledFigure(
        "scatter", ("heavy_atoms_h298", "values_split_h298"), ("", ""), (7.0, 7.0), "Ha",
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
    midpoint, variance, _ = quantile_outputs(table, (table["subset"] == 0).to_numpy(), alpha)["CQR"]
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


# --- the figures of the notebooks of the manuscript, for the QM9 scenarios ---------------------------------
# They are the confidence curves of the three scenarios of Section "Interplay between Aleatoric and Epistemic
# Uncertainty" and the figures of the domain shift. The ranking and the uncertainty are those of CQR at the level of one
# standard deviation. The notebooks plotted the variance as "uncertainty"; these figures plot the standard deviation.

THRESHOLD = -350.0  # the enthalpy that separates the training and the test domain of the values split
HEAVY_LIMIT = 6  # molecules with up to 6 heavy atoms are outside the training domain of the heavy-atoms split
BIN_WIDTH = 30.0  # the width of the bins of the enthalpy in the averages figure


def cqr_points(table: pd.DataFrame) -> pd.DataFrame:
    """Return the test molecules with ``prediction`` and ``sigma`` (the standard deviation) of CQR at the widest level.

    ``y`` is the label the models were evaluated with, ``error`` the absolute error of the prediction and ``heavy_atoms``
    the number of heavy atoms. ``uncertainty`` is the signed standard deviation that ranks the molecules (negative for an
    interval that the conformal shift emptied) and ``sigma`` the one that is averaged (zero for such an interval). The
    rows keep their index in ``table``.
    """
    alpha = quantile_levels(table)[0]
    midpoint, variance, uncertainty = quantile_outputs(table, (table["subset"] == 0).to_numpy(), alpha)["CQR"]
    points = pd.DataFrame({"y": table["y"], "prediction": midpoint, "sigma": np.sqrt(variance), "uncertainty": uncertainty, "heavy_atoms": table["heavy_atoms"].astype(float)})
    points["error"] = (points["prediction"] - points["y"]).abs()
    return points[(table["subset"] == 1).to_numpy()]


def confidence_values(root: Path, figure: ControlledFigure) -> pd.DataFrame:
    """Return the RMSE of the molecules kept at each confidence percentile for every scenario of ``figure``."""
    rows = []
    for scenario, title in zip(figure.scenarios, figure.titles):
        points = cqr_points(load_predictions(root, scenario, 0, SCHEME))
        rmse = confidence_curve(points["y"].to_numpy(), points["prediction"].to_numpy(), points["uncertainty"].to_numpy())
        rows.append(pd.DataFrame({"curve": title, "x": CUTOFFS, "rmse": rmse}))
    return pd.concat(rows, ignore_index=True)


def confidence_figure(root: Path, name: str) -> list[Path]:
    """Draw the confidence curves of the three scenarios of noise and domain shift in one panel."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure = CONTROLLED_FIGURES[name]
    numbers = confidence_values(root, figure)
    with plt.rc_context():
        matplotlib.rcdefaults()
        plt.rcParams.update(FOREST_STYLE | BOXED)
        fig, ax = plt.subplots(figsize=figure.size)
        for i, title in enumerate(figure.titles):
            part = numbers[numbers["curve"] == title]
            ax.plot(part["x"], part["rmse"], color=f"C{i}", label=title)
        ax.set_xlabel("Confidence percentile")
        ax.set_ylabel(f"RMSE ({figure.unit})")
        ax.set_title("QM9 Enthalpy", fontweight="bold")
        ax.set_xlim(0, 1)  # the curves stop at 0.98, the last cutoff
        ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.legend(loc="center left")
        return save(fig, root, name, numbers, SCHEME)


def average_series(points: pd.DataFrame, x: pd.Series, inside: pd.Series, labels: tuple[str, str], keep: int) -> pd.DataFrame:
    """Return the mean and standard deviation of the error and of sigma by value of ``x``, for ``inside`` and outside the domain.

    A value of ``x`` with fewer than ``keep`` molecules is left out, since it has no standard deviation.
    """
    rows = []
    for part, label in ((inside, labels[0]), (~inside, labels[1])):
        group = points[part.to_numpy()].groupby(x[part])
        count = group.size()
        for column, kind in (("error", "MAE"), ("sigma", "mean σ")):
            summary = group[column].agg(["mean", "std"]).assign(n=count)
            summary = summary[summary["n"] >= keep]
            rows.append(summary.rename_axis("x").reset_index().assign(series=f"{label}: {kind}"))
    return pd.concat(rows, ignore_index=True)[["series", "x", "mean", "std", "n"]]


def average_values(root: Path, figure: ControlledFigure) -> pd.DataFrame:
    """Return the averages by number of heavy atoms and by bin of the enthalpy."""
    heavy_scenario, values_scenario = figure.scenarios
    heavy = cqr_points(load_predictions(root, heavy_scenario, 0, SCHEME))
    low = heavy["heavy_atoms"] <= HEAVY_LIMIT
    left = average_series(heavy, heavy["heavy_atoms"], low, ("1-6 heavy atoms", "7-9 heavy atoms"), keep=1).assign(panel="heavy atoms")
    values = cqr_points(load_predictions(root, values_scenario, 0, SCHEME))
    centre = np.round(values["y"] / BIN_WIDTH) * BIN_WIDTH
    above = centre >= THRESHOLD
    right = average_series(values, centre, above, ("H298 > -350 Ha", "H298 < -350 Ha"), keep=2).assign(panel="enthalpy")
    return pd.concat([left, right], ignore_index=True)[["panel", "series", "x", "mean", "std", "n"]]


def averages_figure(root: Path, name: str) -> list[Path]:
    """Draw the mean absolute error and the mean standard deviation by number of heavy atoms and by bin of the enthalpy."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure = CONTROLLED_FIGURES[name]
    numbers = average_values(root, figure)
    colors = {kind: matplotlib.colormaps["tab10"](i) for kind, i in (("0", 0), ("1", 1), ("2", 2), ("3", 3))}
    order = {  # the colors of the notebooks: blue and orange for the error, green and red for the uncertainty
        "1-6 heavy atoms: MAE": 0, "1-6 heavy atoms: mean σ": 2, "7-9 heavy atoms: MAE": 1, "7-9 heavy atoms: mean σ": 3,
        "H298 > -350 Ha: MAE": 0, "H298 > -350 Ha: mean σ": 2, "H298 < -350 Ha: MAE": 1, "H298 < -350 Ha: mean σ": 3,
    }  # fmt: skip
    with plt.rc_context():
        matplotlib.rcdefaults()
        plt.rcParams.update(FOREST_STYLE | BOXED)
        fig, axes = plt.subplots(1, 2, figsize=figure.size)
        for ax, panel, xlabel in zip(axes, ("heavy atoms", "enthalpy"), ("Number of heavy atoms", f"True H298 ({figure.unit})")):
            for series, color in order.items():
                part = numbers[(numbers["panel"] == panel) & (numbers["series"] == series)]
                if part.empty:
                    continue
                label = series if panel == "heavy atoms" else series.replace("H298", "$\\mathrm{H}_{298}$").replace("-", "\N{MINUS SIGN}")
                ax.errorbar(part["x"], part["mean"], yerr=part["std"], ls="", marker="o", capsize=2, markerfacecolor="none", color=colors[str(color)], label=label)
            ax.set_xlabel(xlabel)
            ax.set_ylabel(f"MAE or mean standard deviation ({figure.unit})")
            ax.legend(loc="upper right" if panel == "heavy atoms" else "upper left")
        return save(fig, root, name, numbers, SCHEME)


def scatter_figure(root: Path, name: str) -> list[Path]:
    """Draw the absolute error of every test molecule against its size or enthalpy and against its standard deviation."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure = CONTROLLED_FIGURES[name]
    heavy_scenario, values_scenario = figure.scenarios
    heavy = cqr_points(load_predictions(root, heavy_scenario, 0, SCHEME))
    values = cqr_points(load_predictions(root, values_scenario, 0, SCHEME))
    numbers = pd.concat([heavy.assign(scenario=heavy_scenario), values.assign(scenario=values_scenario)])[["scenario", "y", "heavy_atoms", "sigma", "error"]]
    colors = matplotlib.colormaps["inferno"]([1 / 3, 2 / 3])
    unit = figure.unit
    with plt.rc_context():
        matplotlib.rcdefaults()
        plt.rcParams.update(FOREST_STYLE | BOXED)
        fig, axes = plt.subplots(2, 2, figsize=figure.size)
        panels = (
            (axes[0, 0], heavy, "heavy_atoms", heavy["heavy_atoms"] <= HEAVY_LIMIT, ("test #1-6", "test #7-9"), "Number of heavy atoms"),
            (axes[0, 1], values, "y", values["y"] >= THRESHOLD, (f"test H298 > -350 {unit}", f"test H298 < -350 {unit}"), f"True H298 ({unit})"),
            (axes[1, 0], heavy, "sigma", heavy["heavy_atoms"] <= HEAVY_LIMIT, ("test #1-6", "test #7-9"), f"Predicted standard deviation ({unit})"),
            (axes[1, 1], values, "sigma", values["y"] >= THRESHOLD, (f"test H298 > -350 {unit}", f"test H298 < -350 {unit}"), f"Predicted standard deviation ({unit})"),
        )  # fmt: skip
        for ax, points, column, first, labels, xlabel in panels:
            for part, color, label in ((first, colors[0], labels[0]), (~first, colors[1], labels[1])):
                ax.scatter(points[column][part], points["error"][part], label=label, color=color, alpha=0.5, rasterized=True)
            ax.set_xlabel(xlabel)
            ax.legend()
        for ax in axes[:, 0]:
            ax.set_ylabel(f"Absolute error ({unit})")
        return save(fig, root, name, numbers, SCHEME)


def draw_controlled(root: Path, name: str) -> list[Path]:
    """Draw one figure of the controlled experiments. Return the files written."""
    kinds = {
        "noise": noise_figure, "parity": parity_figure, "bins": bins_figure,
        "confidence": confidence_figure, "averages": averages_figure, "scatter": scatter_figure,
    }  # fmt: skip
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
