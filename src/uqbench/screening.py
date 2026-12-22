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
   gives; QR and CQR are drawn instead as markers at the levels of their
   models, from the coverage of their own intervals, as in the figures of the
   main text;
C. the experimental hit rate (an OD600 below 0.2) of the 50 molecules with the
   lowest predicted OD600, again as the least confident ones are left out. The
   dash-dotted line is the hit rate of the 50 without any filtering (the mean of
   the methods, which differ little).

Everything is the mean over the repeats and its 95% confidence interval
(Student's t). The calibrated methods, CMVE and CQR, are calibrated in each
repeat on one of two sets, which gives two versions of the figure: the first of
the two held-back subsets of the repeat (``heldout``, the figure ``stokes``) or
the validation molecules of the repeat (``validation``, ``stokes-validation``). A third
figure, ``stokes-unrelated``, is the first one for the discovery molecules that have no
relative among the molecules of the dataset (the same parent compound, :func:`parent_key`).
Conformalizing adds the same amount to the half-width of every interval, so it
does not change the ranking of the molecules by uncertainty: QR and CQR (and
MVE and CMVE) give the same curves in A and C, where they overlap.

Departures from the notebook. (1) The standard deviation of QR and CQR is the
half-width of the interval of the quantile models at the level ``sigma_alpha`` of
``config/analysis.yaml`` (0.3173, one standard deviation on each side), divided by
the standard deviations of its probability; the notebook used the models at 0.3,
which the Stokes models do not include. (2) The quantile models of Chemprop can
give a pair of bounds in the wrong order (the lower above the upper). The notebook
squares the signed half-width, which orders QR and CQR differently; here the bounds
are read as in the rest of the benchmark (:func:`uqbench.metrics.quantile_bounds`,
:func:`uqbench.metrics.interval_sigma`): sorted first, and molecules ranked by the
signed width itself, which stays in order when the conformal shift is negative. A
conformal interval that is empty (a negative width) is the most confident one and
covers nothing. The number of inverted pairs is reported with the figure. (3) A molecule without an uncertainty is the least confident one and is
never within an interval; one with an infinite uncertainty is within every interval.

The figure is drawn in the style of the other figures of the main text
(:data:`uqbench.figures.FOREST_STYLE`): three square panels in a row, the colors of
the forest plots, a calibrated method solid with filled markers and an uncalibrated method dashed with open markers,
and one legend under the panels.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from rdkit import Chem
from rdkit.Chem import inchi

from . import store
from .clean import canonical_smiles, molecule_id
from .config import load_config, source_path
from .figures import BOXED, CUTOFFS, FOREST_COLORS, FOREST_STYLE, LEVELS, calibration_curve, confidence_curve, mean_and_interval, save
from .metrics import conformalize, load_analysis, quantile_bounds, quantile_levels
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
# figure name -> (the calibration set, whether only the discovery molecules without a relative among the training molecules are used)
FIGURES = {"stokes": ("heldout", False), "stokes-validation": ("validation", False), "stokes-unrelated": ("heldout", True)}
DATASET = "stokes"
TOP = 50  # the shortlist: the molecules with the lowest predicted OD600
LIMIT = 0.2  # a hit has an OD600 below this
COLORS = FOREST_COLORS | {"CMVE": FOREST_COLORS["MVE"], "CQR": FOREST_COLORS["QR"]}  # a calibrated method has the color of its counterpart
CALIBRATED = ("CMVE", "CQR")  # solid lines and filled markers; the others are dashed and open
AT_TRAINED_LEVELS = ("QR", "CQR")  # drawn in (b) at the levels of their models, from their own intervals, not as normal intervals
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


def replicate_outputs(
    held: pd.DataFrame, validation: pd.DataFrame, discovery: pd.DataFrame, calibration: str, alpha: float
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Return label -> (prediction, uncertainty, variance, measured value) of the discovery molecules of one repeat.

    The calibrated methods are calibrated on the molecules ``calibration`` names. The uncertainty ranks the molecules
    (a standard deviation, negative for an empty conformal interval; infinite if the method has none for the molecule),
    and the variance is what the calibration curve takes (zero for an empty interval, not a number if there is none).
    """
    columns = [name for name in discovery if name in held and name in validation]
    table = pd.concat([held[columns], validation[columns], discovery[columns]], ignore_index=True)
    rows = np.r_[calibration_rows(held, validation, calibration), np.zeros(len(discovery), bool)]
    test = np.r_[np.zeros(len(held) + len(validation), bool), np.ones(len(discovery), bool)]
    y = table["y"].to_numpy()[test]
    outputs = {}
    for method, kind, mean, sigma, *_ in estimates(table, rows, alpha):
        if (method, kind) not in BY_MODEL:  # the figure calibrates MVE and QR only
            continue
        with np.errstate(invalid="ignore"):
            uncertainty = np.where(np.isnan(sigma), np.inf, sigma)
            variance = np.where(np.isnan(sigma), np.nan, np.maximum(sigma, 0.0) ** 2)
        outputs[BY_MODEL[method, kind]] = (mean[test], uncertainty[test], variance[test], y)
    return {label: outputs[label] for label in LABELS if label in outputs}


def trained_level_coverage(
    held: pd.DataFrame, validation: pd.DataFrame, discovery: pd.DataFrame, calibration: str, used: np.ndarray
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Return the nominal coverages of the quantile models of a repeat, rising, and for QR and CQR the fraction of the
    ``used`` discovery molecules inside their interval at each.

    The interval of a level is the pair of bounds of its model, sorted; for CQR it is moved by the conformal quantile of the
    ``calibration`` molecules (infinite, so the coverage is 1, if there are too few of them for the level).
    """
    columns = [name for name in discovery if name in held and name in validation]
    table = pd.concat([held[columns], validation[columns], discovery[columns]], ignore_index=True)
    rows = np.r_[calibration_rows(held, validation, calibration), np.zeros(len(discovery), bool)]
    test = np.r_[np.zeros(len(held) + len(validation), bool), used]
    y = table["y"].to_numpy()
    alphas = sorted(quantile_levels(discovery), reverse=True)
    coverage = {"QR": [], "CQR": []}
    for alpha in alphas:
        lower, upper = quantile_bounds(table[f"quantile_{alpha}_lower"].to_numpy(float), table[f"quantile_{alpha}_upper"].to_numpy(float))
        for label, (low, up) in (("QR", (lower, upper)), ("CQR", conformalize(y, lower, upper, rows, alpha))):
            coverage[label].append(float(np.mean((y[test] >= low[test]) & (y[test] <= up[test]))))
    return np.array([1 - alpha for alpha in alphas]), {label: np.array(values) for label, values in coverage.items()}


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


def parent_key(smiles: str) -> str:
    """Return the connectivity of the largest fragment of a molecule: the first block of its InChIKey.

    A salt, a hydrate and another stereoisomer of a compound have the same key, and two molecules that only share a
    counterion do not.
    """
    largest = max(Chem.GetMolFrags(Chem.MolFromSmiles(smiles), asMols=True), key=lambda part: part.GetNumHeavyAtoms())
    return inchi.MolToInchiKey(largest).split("-")[0]


def shares_parent(training: list[str], smiles: list[str]) -> np.ndarray:
    """Return, for each of the ``smiles``, whether a training molecule has the same parent compound (:func:`parent_key`)."""
    parents = {parent_key(molecule) for molecule in training}
    return np.array([parent_key(molecule) in parents for molecule in smiles], dtype=bool)


def smiles_by_id(root: Path, dataset: str) -> dict[str, str]:
    """Return id -> canonical SMILES of the molecules of the source file of a dataset (a molecule RDKit cannot read is left out)."""
    config = load_config(root)
    spec = config["datasets"][dataset]
    frame = pd.read_csv(source_path(root, config["sources"][spec["source"]]), encoding="utf-8-sig", dtype=str, keep_default_na=False)
    canonical = [canonical_smiles(smiles) for smiles in frame[spec["smiles"]]]
    return {molecule_id(smiles): smiles for smiles in canonical if smiles is not None}


def unrelated_discovery(root: Path, dataset: str, scheme: str) -> np.ndarray:
    """Return which discovery molecules (in the order of the predictions) have no relative among the molecules of the dataset.

    A relative is a molecule with the same parent compound (:func:`parent_key`). The molecules of the dataset are all
    those the repeats predict (held back or validation), not only the ones a repeat trains on, so a molecule that a
    repeat held back still counts: the exclusion is the same in every repeat.
    """
    repeats = repeats_of(root, dataset, scheme)
    discovery = store.load_predictions(root, scheme, dataset, repeats[0], part="discovery")["id"].tolist()
    training = {identifier for repeat in repeats for part in ({}, {"part": "validation"}) for identifier in store.load_predictions(root, scheme, dataset, repeat, **part)["id"]}
    molecules, found = smiles_by_id(root, dataset), smiles_by_id(root, load_config(root)["datasets"][dataset]["discovery"])
    unknown = sorted((training - set(molecules)) | (set(discovery) - set(found)))
    if unknown:
        raise ValueError(f"{len(unknown)} molecules of '{dataset}' are not in its source file, such as {unknown[0]}")
    return ~shares_parent([molecules[identifier] for identifier in sorted(training)], [found[identifier] for identifier in discovery])


def screening_curves(
    root: Path, dataset: str, scheme: str, calibration: str, alpha: float, keep: np.ndarray | None = None
) -> dict[str, dict[str, np.ndarray]]:
    """Return panel -> label -> array (repeats x points) of the curves; ``baseline`` is the hit rate without filtering.

    ``keep`` says which of the discovery molecules are used (all by default). The calibration sets do not change.
    ``levels`` is the nominal coverages of the quantile models, and in ``calibration`` QR and CQR have the coverage of their
    own intervals at them (one value each), where the other methods have the normal interval at every level of ``LEVELS``.
    """
    repeats = repeats_of(root, dataset, scheme)
    if len(repeats) < 2:
        raise ValueError(f"'{dataset}' has {len(repeats)} repeat of predictions in the scheme '{scheme}'; a figure needs at least 2 repeats to have confidence intervals")
    curves: dict[str, dict[str, list]] = {panel: {label: [] for label in LABELS} for panel in ("rmse", "calibration", "hit_rate", "baseline")}
    levels = None
    for repeat in repeats:
        held = store.load_predictions(root, scheme, dataset, repeat)
        validation = store.load_predictions(root, scheme, dataset, repeat, part="validation")
        discovery = store.load_predictions(root, scheme, dataset, repeat, part="discovery")
        used = np.ones(len(discovery), bool) if keep is None else np.asarray(keep, bool)
        if len(used) != len(discovery):
            raise ValueError(f"the mask has {len(used)} entries, but there are {len(discovery)} discovery molecules")
        for label, (prediction, uncertainty, variance, y) in replicate_outputs(held, validation, discovery, calibration, alpha).items():
            prediction, uncertainty, variance, y = prediction[used], uncertainty[used], variance[used], y[used]
            hit_rate, baseline = hit_rate_curve(y, prediction, uncertainty)
            curves["rmse"][label].append(confidence_curve(y, prediction, uncertainty))
            if label not in AT_TRAINED_LEVELS:
                curves["calibration"][label].append(calibration_curve(y, prediction, variance))
            curves["hit_rate"][label].append(hit_rate)
            curves["baseline"][label].append(baseline)
        repeat_levels, coverage = trained_level_coverage(held, validation, discovery, calibration, used)
        if levels is not None and not np.allclose(levels, repeat_levels):
            raise ValueError(f"the quantile models of '{dataset}' have different levels in the repeats: {levels} and {repeat_levels}")
        levels = repeat_levels
        for label in AT_TRAINED_LEVELS:
            curves["calibration"][label].append(coverage[label])
    missing = [label for label in LABELS if len(curves["rmse"][label]) != len(repeats)]
    if missing:
        raise ValueError(f"no {', '.join(missing)} predictions of '{dataset}' at the level {alpha} in every repeat: the models of that level are missing")
    return {panel: {label: np.array(values) for label, values in labelled.items()} for panel, labelled in curves.items()} | {"levels": levels}


def numbers_of(curves: dict[str, dict[str, np.ndarray]]) -> pd.DataFrame:
    """Return the numbers of the three panels: panel, label, x, mean and half-width of the 95% interval."""
    rows = []
    for panel, kind, x, labels in (("A", "rmse", CUTOFFS, LABELS), ("B", "calibration", LEVELS, LABELS), ("C", "hit_rate", CUTOFFS, LABELS)):
        for label in labels:
            mean, half = mean_and_interval(curves[kind][label])
            where = curves["levels"] if kind == "calibration" and label in AT_TRAINED_LEVELS else x
            rows += [{"panel": panel, "label": label, "x": position, "mean": m, "ci": h} for position, m, h in zip(where, mean, half)]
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
    calibration, unrelated = FIGURES[name]
    curves = screening_curves(root, DATASET, scheme, calibration, alpha, unrelated_discovery(root, DATASET, scheme) if unrelated else None)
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
                top = None if kind == "rmse" else 1.0  # a coverage and a hit rate are at most 1
                if kind == "calibration" and label in AT_TRAINED_LEVELS:  # markers at the levels of the models: open for QR, filled for CQR
                    ax.errorbar(
                        curves["levels"], mean, yerr=np.where(mean + half > 1.0, np.minimum(half, 1.0 - mean), half), color=COLORS[label],
                        linestyle="-" if label in CALIBRATED else "--", linewidth=1.2, marker="o", markersize=3.6,
                        markerfacecolor=COLORS[label] if label in CALIBRATED else "white", markeredgewidth=1.0, capsize=1.5, elinewidth=0.8, label=label,
                    )
                    continue
                ax.plot(x, mean, color=COLORS[label], linewidth=1.3, linestyle="-" if label in CALIBRATED else "--", label=label)
                ax.fill_between(x, np.clip(mean - half, 0, top), np.clip(mean + half, None, top), color=COLORS[label], alpha=0.18, linewidth=0)
            ax.set_xlim(0, 1)
        axes[0].set(xlabel="Confidence percentile", ylabel="RMSE", xticks=[0, 0.2, 0.4, 0.6, 0.8, 1.0])
        axes[1].plot([0, 1], [0, 1], color="black", linestyle=":", linewidth=1.0, zorder=1)
        axes[1].set(xlabel="Nominal coverage", ylabel="Observed coverage", ylim=(0, 1), xticks=[0, 0.2, 0.4, 0.6, 0.8, 1.0])
        axes[2].axhline(unfiltered, color="0.45", linestyle="-.", linewidth=1.0, zorder=1)
        axes[2].set(xlabel="Confidence percentile", ylabel="Experimental hit rate", ylim=(0.25, 1.05), xticks=[0, 0.2, 0.4, 0.6, 0.8, 1.0])
        handles, names = axes[1].get_legend_handles_labels()
        handles = [handles[names.index(label)] for label in LABELS]  # the sequence of the manuscript: the markers come after the lines in Matplotlib
        names = list(LABELS)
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
