"""Compare three ways of choosing the calibration molecules (``uqbench calibration-procedures``).

``exchangeable``
    The two held-back subsets are pooled and divided at random into halves, ``redraws`` times
    (``config/procedures.yaml``). Draw 0 is the draw of the benchmark (:func:`uqbench.metrics.draws`).
``shift``
    One held-back subset calibrates and the other tests, and then the reverse.
``validation``
    The molecules that selected the epoch of the models calibrate, and each held-back subset tests in turn (two draws,
    as many as ``shift`` has).
    The models have been selected on the calibration molecules, which no guarantee of conformal prediction allows for.

Everything is evaluated with the functions of :mod:`uqbench.metrics`, so the first two procedures give the same
numbers as the benchmark.
"""

from __future__ import annotations

import io
import math
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .metrics import (
    VARIANCE_METHODS,
    conformal_quantile,
    draws,
    evaluate_draw,
    mean_and_variance,
    normal_quantile,
    quantile_bounds,
    load_analysis,
    quantile_levels,
    repeat_predictions,
    results_dir,
    summarize,
)
from .reports import write_if_changed
from .split import DEFAULT_SCHEME, scheme_reports_dir
from .store import HOW_TO_GET, KEYS, PredictionError, listed, load_predictions, manifest_folds, part_name
from .train import list_jobs

PROCEDURES = ("exchangeable", "shift", "validation")
PROCEDURES_CONFIG = Path("config/procedures.yaml")


def load_procedures(root: Path) -> dict:
    """Read ``config/procedures.yaml`` under the repository root."""
    with open(root / PROCEDURES_CONFIG) as file:
        return yaml.safe_load(file)


def procedure_draws(
    held_back: pd.DataFrame, validation: pd.DataFrame | None, procedure: str, redraws: int, name: str
) -> Iterator[tuple[int, pd.DataFrame, np.ndarray, np.ndarray]]:
    """Yield (draw, table, calibration rows, test rows) of a procedure, the rows being boolean arrays over ``table``.

    The table is that of the held-back molecules, or for ``validation`` the validation molecules followed by them.
    """
    if procedure in ("exchangeable", "shift"):
        for draw, calibration, test in draws(held_back, procedure, redraws, name):
            yield draw, held_back, calibration, test
        return
    if procedure != "validation":
        raise ValueError(f"{name}: unknown procedure {procedure!r}")
    if validation is None or validation.empty:
        raise ValueError(f"{name}: the validation procedure needs the predictions of the validation molecules")
    subsets = sorted(held_back["subset"].unique())
    if len(subsets) != 2:
        raise ValueError(f"{name}: expected two held-back subsets, found {subsets}")
    table = pd.concat([held_back, validation], ignore_index=True)
    calibration = np.arange(len(table)) >= len(held_back)
    for draw, subset in enumerate(subsets):
        test = np.zeros(len(table), dtype=bool)
        test[: len(held_back)] = (held_back["subset"] == subset).to_numpy()
        yield draw, table, calibration, test


def conformal_shifts(
    table: pd.DataFrame, calibration: np.ndarray, alphas: list[float], sigma_alpha: float
) -> dict[tuple[str, float], float]:
    """Return the conformal shift Delta of the raw intervals of every method, by (method, alpha).

    Delta is the conformal quantile of ``max(lower - y, y - upper)`` on the calibration rows, which
    :func:`uqbench.metrics.conformalize` adds to both ends of the interval. It is infinite when the calibration set is
    too small for the level. The raw intervals of the variance methods are the mean plus or minus the normal quantile
    times the standard deviation (at ``sigma_alpha`` too); those of quantile regression are the sorted bounds of the
    models, at the levels ``alphas``.
    """
    y = table["y"].to_numpy()

    def shift(lower: np.ndarray, upper: np.ndarray, alpha: float) -> float:
        return conformal_quantile(np.maximum(lower - y, y - upper)[calibration], alpha)

    shifts = {}
    for method in VARIANCE_METHODS:
        mean, variance = mean_and_variance(table, method)
        with np.errstate(invalid="ignore"):
            sigma = np.sqrt(variance)
            for alpha in {*alphas, sigma_alpha}:
                z = normal_quantile(1 - alpha)
                shifts[(method, alpha)] = shift(mean - z * sigma, mean + z * sigma, alpha)
    for alpha in alphas:
        lower, upper = quantile_bounds(table[f"quantile_{alpha}_lower"].to_numpy(), table[f"quantile_{alpha}_upper"].to_numpy())
        shifts[("quantile", alpha)] = shift(lower, upper, alpha)
    return shifts


def evaluate_repeat(
    predictions: pd.DataFrame, validation: pd.DataFrame, dataset: str, repeat: int, analysis: dict, redraws: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate every target, procedure and draw of one repeat. Return the sigma and the interval rows.

    The columns are those of ``metrics_sigma.csv`` and ``metrics_interval.csv`` with ``procedure`` instead of
    ``protocol``; the interval rows of calibrated (``conformal``) methods also have ``delta``, the conformal shift in
    the units of the target, and ``relative_delta``, the shift over the median width of the raw intervals at the same
    level, on the test molecules of the draw.
    """
    alphas = quantile_levels(predictions)
    sigma_rows, interval_rows = [], []
    for target, held_back in predictions.groupby("target", sort=False):
        held_back = held_back.reset_index(drop=True)
        calibrating = validation[validation["target"] == target].reset_index(drop=True) if validation is not None else None
        for procedure in PROCEDURES:
            for draw, table, calibration, test in procedure_draws(held_back, calibrating, procedure, redraws, f"{dataset}/repeat_{repeat}"):
                label = {"dataset": dataset, "target": target, "repeat": repeat, "procedure": procedure, "draw": draw}
                sigma_new, interval_new = evaluate_draw(table, calibration, test, alphas, analysis["sigma_alpha"], analysis["ence_bins"])
                shifts = conformal_shifts(table, calibration, alphas, analysis["sigma_alpha"])
                raw_width = {(row["method"], row["alpha"]): row["median_width"] for row in interval_new if row["calibration"] == "raw"}
                for row in interval_new:
                    key = (row["method"], row["alpha"])
                    row["delta"] = shifts[key] if row["calibration"] == "conformal" else math.nan
                    with np.errstate(divide="ignore", invalid="ignore"):  # a zero raw width gives infinity, as numpy divides
                        row["relative_delta"] = float(np.float64(row["delta"]) / np.float64(raw_width[key])) if row["calibration"] == "conformal" else math.nan
                sigma_rows += [label | row for row in sigma_new]
                interval_rows += [label | row for row in interval_new]
    return pd.DataFrame(sigma_rows), pd.DataFrame(interval_rows)


SIGMA_KEYS = ["dataset", "target", "repeat", "procedure", "draw", "method", "calibration"]
INTERVAL_KEYS = [*SIGMA_KEYS, "alpha"]
REFERENCES = ("exchangeable", "shift")
CONFIDENCE = 0.95


def without_infinite_deltas(table: pd.DataFrame) -> pd.DataFrame:
    """Return the table with the infinite shifts (calibration sets too small for the level) as missing values."""
    table = table.copy()
    for column in ("delta", "relative_delta"):
        if column in table:
            table[column] = table[column].replace([np.inf, -np.inf], np.nan)
    return table


def summarize_procedures(sigma: pd.DataFrame, interval: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the summaries of the two tables: the mean and the sample standard deviation over repeats.

    The draws of a repeat are averaged first, as in :func:`uqbench.metrics.summarize`. The infinite shifts are left out of
    the averages and counted in ``n_infinite_delta`` (over the draws and repeats of a row).
    """
    sigma_summary = summarize(sigma, SIGMA_KEYS) if len(sigma) else pd.DataFrame()
    if not len(interval):
        return sigma_summary, pd.DataFrame()
    groups = [key for key in INTERVAL_KEYS if key not in ("repeat", "draw")]
    infinite = np.isinf(interval["delta"]).groupby([interval[key] for key in groups], sort=False).sum().rename("n_infinite_delta")
    summary = summarize(without_infinite_deltas(interval), INTERVAL_KEYS).merge(infinite.reset_index(), on=groups)
    return sigma_summary, summary


def per_repeat(table: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Return the measures of a table averaged over the draws, by the keys without ``draw``, with ``repeat`` last."""
    groups = [key for key in keys if key != "draw"]
    values = [name for name in table if name not in keys and not name.startswith("n_")]
    return without_infinite_deltas(table).groupby(groups, sort=False)[values].mean()


def paired_differences(sigma: pd.DataFrame, interval: pd.DataFrame) -> pd.DataFrame:
    """Return ``validation - exchangeable`` and ``validation - shift``, paired by repeat, for every measure.

    One row per dataset, target, method, calibration, level (``alpha``, empty for the measures of the standard
    deviation), measure and reference: the mean difference over the repeats, the half-width of its 95% interval
    (Student's t, n - 1; empty for a single repeat) and the number of repeats. Only repeats and levels that both
    procedures have are paired.
    """
    from scipy.stats import t

    rows = []
    for table, keys in ((sigma, SIGMA_KEYS), (interval, INTERVAL_KEYS)):
        if not len(table):
            continue
        means = per_repeat(table, keys)
        by_procedure = means.unstack("procedure")
        others = [key for key in means.index.names if key not in ("repeat", "procedure")]
        for measure in means.columns:
            values = by_procedure[measure]
            for reference in REFERENCES:
                if reference not in values or "validation" not in values:
                    continue
                difference = (values["validation"] - values[reference]).dropna()
                for key, group in difference.groupby(level=others, sort=False):
                    n = len(group)
                    half = t.ppf((1 + CONFIDENCE) / 2, n - 1) * group.std(ddof=1) / math.sqrt(n) if n > 1 else math.nan
                    key = key if isinstance(key, tuple) else (key,)
                    label = dict(zip(others, key))
                    rows.append(label | {"measure": measure, "reference": reference, "difference_mean": float(group.mean()),
                                         "difference_half_width": float(half), "n_repeats": n})  # fmt: skip
    return pd.DataFrame(rows).reindex(columns=["dataset", "target", "method", "calibration", "alpha", "measure", "reference", "difference_mean", "difference_half_width", "n_repeats"])


VALIDATION = "validation"
OUTPUTS = ("sigma", "interval")


def missing_validation(root: Path, scheme: str, folds: list[tuple[str, int]]) -> list[tuple[str, int]]:
    """Return the (dataset, repeat) that lack the predictions of the validation molecules of some model."""
    present = listed(root, scheme)
    missing = []
    for dataset, repeat in folds:
        models = [job.model for job in list_jobs(root, [dataset], [repeat], scheme)]
        if any((dataset, repeat, part_name(VALIDATION, name)) not in present for name in [KEYS, *models]):
            missing.append((dataset, repeat))
    return missing


def repeat_job(root: Path, scheme: str, dataset: str, repeat: int, analysis: dict, redraws: int):
    """Evaluate one repeat from the predictions of its held-back and validation molecules."""
    predictions = repeat_predictions(root, scheme, dataset, repeat)
    validation = load_predictions(root, scheme, dataset, repeat, part=VALIDATION)
    return evaluate_repeat(predictions, validation, dataset, repeat, analysis, redraws)


def calibration_procedures(root: Path, datasets: list[str] | None = None, workers: int = 8, scheme: str = DEFAULT_SCHEME) -> bool:
    """Compare the calibration procedures on every repeat of the datasets and write the tables, summaries and differences.

    The datasets are those of the benchmark forest plots by default. Nothing is written, and False is returned, if the
    predictions of the validation molecules of some repeat are missing or differ from the manifest. The rows of the datasets that are not
    named stay in the tables, so that a run of a few datasets updates theirs only. A name that has no predictions in the
    manifest is refused.
    """
    if not datasets:
        from .figures import forest_panels

        datasets = [dataset for _, dataset, _ in forest_panels()]
    folds = manifest_folds(root, scheme, datasets)
    if not folds:
        print(f"  {scheme}: no predictions in the manifest. {HOW_TO_GET}")
        return False
    unknown = [dataset for dataset in datasets if dataset not in {name for name, _ in folds}]
    if unknown:
        print(f"  {scheme}: no predictions in the manifest for {', '.join(unknown)}. Nothing was written.")
        return False
    absent = missing_validation(root, scheme, folds)
    for dataset, repeat in absent:
        print(
            f"  {scheme} {dataset} repeat {repeat}: no predictions of the validation molecules. "
            f"Run `uqbench --scheme {scheme} predict {dataset} --part validation`."
        )
    if absent:
        return False
    analysis, redraws = load_analysis(root), load_procedures(root)["redraws"]
    try:
        if workers <= 1:
            done = [repeat_job(root, scheme, dataset, repeat, analysis, redraws) for dataset, repeat in folds]
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                jobs = [pool.submit(repeat_job, root, scheme, dataset, repeat, analysis, redraws) for dataset, repeat in folds]
                done = [job.result() for job in jobs]
    except PredictionError as error:
        print(f"  {error}")
        return False
    tables = [pd.concat([result[index] for result in done], ignore_index=True) for index in range(2)]
    for index, name in enumerate(OUTPUTS):  # the datasets that were not run keep their rows
        stored_file = root / results_dir(scheme) / f"calibration_procedures_{name}.csv"
        if stored_file.exists():
            kept = pd.read_csv(stored_file)
            kept = kept[~kept["dataset"].isin({dataset for dataset, _ in folds})]
            tables[index] = pd.concat([kept, tables[index]], ignore_index=True) if len(kept) else tables[index]
    texts = [table.to_csv(index=False, lineterminator="\n", float_format="%.8g") for table in tables]
    for name, text in zip(OUTPUTS, texts):
        write_if_changed(root / results_dir(scheme) / f"calibration_procedures_{name}.csv", text.encode())
    stored = [pd.read_csv(io.StringIO(text)) for text in texts]  # as stored, so that the summaries can be made from the files
    summaries = summarize_procedures(*stored)
    reports = root / scheme_reports_dir(scheme)
    for name, summary in zip(OUTPUTS, summaries):
        write_if_changed(reports / f"calibration_procedures_{name}_summary.csv", summary.to_csv(index=False, lineterminator="\n", float_format="%.6g").encode())
    differences = paired_differences(*stored).to_csv(index=False, lineterminator="\n", float_format="%.6g")
    write_if_changed(reports / "calibration_procedures_differences.csv", differences.encode())
    print(f"{len(folds)} repeats of {len({dataset for dataset, _ in folds})} datasets run; the tables of {results_dir(scheme)} hold {len(stored[1])} interval rows of {stored[1]['dataset'].nunique()} datasets")
    return True


METHOD_LABELS = {"quantile": "CQR", "mve": "CMVE"}  # the methods that the calibration procedures change, in the figure
FIGURE_MEASURES = ("coverage_error", "relative_delta")
FIGURE_NAME = "calibration_procedures"


def procedure_values(interval: pd.DataFrame, sigma_alpha: float) -> pd.DataFrame:
    """Return the numbers of the figure: for CQR and CMVE at the level of one standard deviation, per dataset and procedure,
    the mean over the repeats and the half-width of its 95% interval (Student's t, n - 1).

    ``coverage_error`` is the coverage minus its nominal level ``1 - sigma_alpha``; ``relative_delta`` is the conformal
    shift over the median raw width (the infinite shifts are left out, ``n_repeats`` counts the repeats that remain). The
    targets and draws of a repeat are averaged first. The row ``Mean`` averages the datasets in each repeat.
    """
    from scipy.stats import t

    chosen = interval[(interval["calibration"] == "conformal") & interval["method"].isin(METHOD_LABELS) & np.isclose(interval["alpha"], sigma_alpha)].copy()
    chosen["method"] = chosen["method"].map(METHOD_LABELS)
    chosen["coverage_error"] = chosen["coverage"] - (1 - sigma_alpha)
    chosen["relative_delta"] = chosen["relative_delta"].replace([np.inf, -np.inf], np.nan)
    per_repeat = chosen.groupby(["dataset", "method", "procedure", "repeat"], sort=False)[list(FIGURE_MEASURES)].mean().reset_index()
    average = per_repeat.groupby(["method", "procedure", "repeat"], sort=False)[list(FIGURE_MEASURES)].mean().reset_index().assign(dataset="Mean")
    rows = []
    for measure in FIGURE_MEASURES:
        for (dataset, method, procedure), group in pd.concat([per_repeat, average], ignore_index=True).groupby(["dataset", "method", "procedure"], sort=False):
            values = group[measure].dropna()
            n = len(values)
            half = t.ppf((1 + CONFIDENCE) / 2, n - 1) * values.std(ddof=1) / math.sqrt(n) if n > 1 else math.nan
            rows.append({"measure": measure, "dataset": dataset, "method": method, "procedure": procedure,
                         "mean": float(values.mean()) if n else math.nan, "half_width": float(half), "n_repeats": n})  # fmt: skip
    return pd.DataFrame(rows)


def procedures_figure(root: Path, scheme: str = DEFAULT_SCHEME) -> list[Path]:
    """Draw the figure of the comparison from the files of ``calibration_procedures``. Return the files (PDF, PNG, SVG, CSV)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .figures import FOREST_COLORS, FOREST_STYLE, forest_panels, save

    sigma_alpha = load_analysis(root)["sigma_alpha"]
    numbers = procedure_values(pd.read_csv(root / results_dir(scheme) / "calibration_procedures_interval.csv"), sigma_alpha)
    titles = {dataset: title for title, dataset, _ in forest_panels()}
    order = [dataset for _, dataset, _ in forest_panels() if dataset in set(numbers["dataset"])]
    order += sorted(set(numbers["dataset"]) - set(order) - {"Mean"})
    names = [titles.get(dataset, dataset) for dataset in order]
    summary = len(order) + 0.7
    heights = np.append(np.arange(len(order), dtype=float), summary)
    series = [(method, procedure) for method in METHOD_LABELS.values() for procedure in PROCEDURES]
    offsets = dict(zip(series, np.linspace(-0.34, 0.34, len(series))))
    markers = {"exchangeable": "o", "shift": "s", "validation": "^"}
    colors = {"CQR": FOREST_COLORS["QR"], "CMVE": FOREST_COLORS["MVE"]}
    headings = {"coverage_error": "Coverage minus nominal", "relative_delta": "Conformal shift over raw width"}
    left, top = 0.03, 1.006
    with plt.rc_context():  # the style ends with the figure
        matplotlib.rcdefaults()
        plt.rcParams.update(FOREST_STYLE)
        fig = plt.figure(figsize=(7.0, 0.32 * (len(order) + 1) + 1.0))
        grid = fig.add_gridspec(1, 3, width_ratios=(0.85, 2, 2))
        text = fig.add_subplot(grid[0])
        axes = [fig.add_subplot(grid[1 + position], sharey=text) for position in range(2)]
        text.set_axis_off()
        text.set_xlim(0, 1)
        for position, title in enumerate(names):
            text.text(left, position, title, va="center", ha="left")
        text.text(left, top, "Dataset", transform=text.transAxes, va="bottom", ha="left", fontweight="bold")
        text.text(left, summary, "Mean", va="center", ha="left", fontstyle="italic")
        for letter, ax, measure in zip("ab", axes, FIGURE_MEASURES):
            ax.axvline(0.0, color="0.45", linewidth=0.8, zorder=1)
            for method, procedure in series:
                part = numbers[(numbers["measure"] == measure) & (numbers["method"] == method) & (numbers["procedure"] == procedure)].set_index("dataset")
                part = part.reindex([*order, "Mean"])
                ax.errorbar(part["mean"], heights + offsets[(method, procedure)], xerr=part["half_width"].fillna(0), fmt=markers[procedure],
                            color=colors[method], capsize=0, markersize=3, linewidth=1.0, label=f"{method}, {procedure}", zorder=3)  # fmt: skip
            ax.text(0.0, top, f"({letter}) {headings[measure]}", transform=ax.transAxes, va="bottom", ha="left", fontweight="bold")
            ax.tick_params(axis="y", left=False, labelleft=False)
            ax.spines["left"].set_visible(False)
        for ax in (text, *axes):
            for position in heights[:-1:2]:
                ax.axhspan(position - 0.5, position + 0.5, color="0.95", linewidth=0, zorder=0)
            ax.axhline(len(order) - 0.4, color="0.45", linewidth=0.8)
        text.set_ylim(summary + 0.6, -0.6)
        fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=3, columnspacing=1.0, handletextpad=0.3)
        return save(fig, root, FIGURE_NAME, numbers, scheme)


COMPARISONS = (("shift", "exchangeable"), ("validation", "exchangeable"))  # (minuend, subtrahend): the procedures against the exchangeable one
DIFFERENCES_NAME = "calibration_procedure_differences"


def repeat_differences(interval: pd.DataFrame, sigma_alpha: float) -> pd.DataFrame:
    """Return the difference in coverage between the procedures of each comparison, per dataset, method and repeat.

    CQR and CMVE at the level of one standard deviation; the targets and draws of a repeat are averaged first. The
    rows of ``Mean`` average the datasets in each repeat.
    """
    chosen = interval[(interval["calibration"] == "conformal") & interval["method"].isin(METHOD_LABELS) & np.isclose(interval["alpha"], sigma_alpha)]
    coverage = chosen.assign(method=chosen["method"].map(METHOD_LABELS)).groupby(["dataset", "method", "repeat", "procedure"], sort=False)["coverage"].mean().unstack("procedure")
    rows = [(minuend + " - " + subtrahend, (coverage[minuend] - coverage[subtrahend]).dropna().rename("difference").reset_index()) for minuend, subtrahend in COMPARISONS]
    per_repeat = pd.concat([table.assign(comparison=name) for name, table in rows], ignore_index=True)
    average = per_repeat.groupby(["comparison", "method", "repeat"], sort=False)["difference"].mean().reset_index().assign(dataset="Mean")
    return pd.concat([per_repeat, average], ignore_index=True)[["dataset", "method", "comparison", "repeat", "difference"]]


def difference_values(interval: pd.DataFrame, sigma_alpha: float) -> pd.DataFrame:
    """Return the numbers of the figure of the differences: mean over the repeats and half-width of its 95% interval
    (Student's t, n - 1), per dataset, method and comparison."""
    from scipy.stats import t

    rows = []
    for (dataset, method, comparison), group in repeat_differences(interval, sigma_alpha).groupby(["dataset", "method", "comparison"], sort=False):
        n = len(group)
        half = t.ppf((1 + CONFIDENCE) / 2, n - 1) * group["difference"].std(ddof=1) / math.sqrt(n) if n > 1 else math.nan
        rows.append({"comparison": comparison, "dataset": dataset, "method": method, "mean": float(group["difference"].mean()), "half_width": float(half), "n_repeats": n})
    return pd.DataFrame(rows)


def level_differences(interval: pd.DataFrame, alphas: list[float]) -> pd.DataFrame:
    """Return :func:`difference_values` at every level of ``alphas``, for the datasets that have all of them.

    The datasets that lack a level (the datasets trained for fewer quantile levels) are left out of every level, so that
    the rows ``Mean`` of the levels average the same datasets. The rows ``Mean`` also count the datasets whose mean
    difference is negative and positive (``negative``, ``positive``). ``level`` is the alpha of the level.
    """
    conformal = interval[(interval["calibration"] == "conformal") & interval["method"].isin(METHOD_LABELS)]
    have = [set(conformal.loc[np.isclose(conformal["alpha"], alpha), "dataset"]) for alpha in alphas]
    datasets = set.intersection(*have)
    if not datasets:
        raise ValueError(f"no dataset has every level {alphas}")
    kept = interval[interval["dataset"].isin(datasets)]
    tables = []
    for alpha in alphas:
        values = difference_values(kept, alpha).assign(level=alpha)
        single = values[values["dataset"] != "Mean"]
        signs = single.groupby(["comparison", "method"])["mean"].agg(negative=lambda x: int((x < 0).sum()), positive=lambda x: int((x > 0).sum()))
        tables.append(values.join(signs, on=["comparison", "method"]).assign(**{
            "negative": lambda t: t["negative"].where(t["dataset"] == "Mean"), "positive": lambda t: t["positive"].where(t["dataset"] == "Mean")}))
    return pd.concat(tables, ignore_index=True)[["level", "comparison", "dataset", "method", "mean", "half_width", "n_repeats", "negative", "positive"]]


# The colors of the series: those of CQR and CMVE in the forest plots for the shift procedure, and two more (Okabe-Ito blue and
# reddish purple) for the validation procedure, which pass the color-vision checks with them.
SERIES_COLORS = {("shift - exchangeable", "CQR"): "QR", ("shift - exchangeable", "CMVE"): "MVE", ("validation - exchangeable", "CQR"): "#0072B2", ("validation - exchangeable", "CMVE"): "#CC79A7"}


def differences_figure(root: Path, scheme: str = DEFAULT_SCHEME) -> list[Path]:
    """Draw the forest plot of the differences between the procedures from the files of ``calibration_procedures``.

    One panel per level (the level of one standard deviation and ``figure_alphas`` of ``config/procedures.yaml``), the
    datasets that have every level as rows, and for CQR and CMVE the difference in coverage ``shift - exchangeable``
    (orange, green) and ``validation - exchangeable`` (blue, purple), with the 95% interval over the repeats. In the row ``Mean``
    the numbers of datasets with a negative (left of the zero line) and a positive difference (right) stand at the
    height of their marker. Return the files (PDF, PNG, SVG, CSV).
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    from .figures import FOREST_COLORS, FOREST_STYLE, forest_panels, save

    alphas = [load_analysis(root)["sigma_alpha"], *load_procedures(root)["figure_alphas"]]
    numbers = level_differences(pd.read_csv(root / results_dir(scheme) / "calibration_procedures_interval.csv"), alphas)
    colors = {key: FOREST_COLORS.get(color, color) for key, color in SERIES_COLORS.items()}
    titles = {dataset: title for title, dataset, _ in forest_panels()}
    present = set(numbers["dataset"]) - {"Mean"}
    order = [dataset for _, dataset, _ in forest_panels() if dataset in present] + sorted(present - set(titles))
    summary = len(order) + 0.95
    heights = np.append(np.arange(len(order), dtype=float), summary)
    offsets = dict(zip(colors, np.linspace(-0.33, 0.33, len(colors))))
    mean_offsets = dict(zip(colors, np.linspace(-0.63, 0.63, len(colors))))  # the numbers of the row Mean need more room
    visible = numbers[numbers["dataset"] != "Mean"]
    limit = 1.08 * float((visible["mean"].abs() + visible["half_width"].fillna(0)).max())
    with plt.rc_context():  # the style ends with the figure
        matplotlib.rcdefaults()
        plt.rcParams.update(FOREST_STYLE)
        plt.rcParams["figure.constrained_layout.use"] = False  # the layout is explicit; a later save would re-lay it out
        fig = plt.figure(figsize=(7.5, 0.36 * (len(order) + 1.8) + 0.7), layout="none")
        grid = fig.add_gridspec(1, 1 + len(alphas), width_ratios=(0.7, *[1.6] * len(alphas)), wspace=0.06, left=0.02, right=0.99, top=0.915, bottom=0.075)
        text = fig.add_subplot(grid[0])
        axes = [fig.add_subplot(grid[1 + position], sharey=text, sharex=None if position == 0 else None) for position in range(len(alphas))]
        for ax in axes[1:]:
            ax.sharex(axes[0])
        text.set_axis_off()
        text.set_xlim(0, 1)
        for position, dataset in enumerate(order):
            text.text(0.03, position, titles.get(dataset, dataset), va="center", ha="left")
        text.text(0.03, summary, "Mean", va="center", ha="left", fontstyle="italic")
        for ax, alpha in zip(axes, alphas):
            ax.axvline(0.0, color="0.45", linewidth=0.8, zorder=1)
            for (comparison, method), color in colors.items():
                part = numbers[(numbers["level"] == alpha) & (numbers["comparison"] == comparison) & (numbers["method"] == method)].set_index("dataset")
                part = part.reindex([*order, "Mean"])
                ax.errorbar(part["mean"], heights + np.append(np.full(len(order), offsets[(comparison, method)]), mean_offsets[(comparison, method)]), xerr=part["half_width"], fmt="o", color=color, capsize=0, markersize=2.6, linewidth=0.9, zorder=3)
                for sign, key in ((-0.72, "negative"), (0.72, "positive")):
                    ax.text(sign * limit, summary + mean_offsets[(comparison, method)], f"{part.loc['Mean', key]:.0f}", ha="center", va="center", fontsize=8, fontweight="bold", color=color)
            ax.set_title(f"{100 * (1 - alpha):.2f}".rstrip("0").rstrip(".") + "% nominal", loc="left", fontweight="bold", fontsize=7.5)
            ax.set_xlim(-limit, limit)
            ax.set_xlabel("Difference in coverage")
            ax.tick_params(axis="y", left=False, labelleft=False)
            ax.spines["left"].set_visible(False)
        for ax in (text, *axes):
            for position in heights[:-1:2]:
                ax.axhspan(position - 0.5, position + 0.5, color="0.95", linewidth=0, zorder=0)
            ax.axhline(len(order) - 0.4, color="0.45", linewidth=0.8)
        text.set_ylim(summary + 1.0, -0.7)
        # The legend names the procedure and the method; the baseline of each difference is explained in the caption.
        handles = [Line2D([], [], marker="o", linestyle="-", color=color, markersize=3.5, linewidth=1.0, label=f"{comparison.split(' - ')[0].capitalize()}, {method}") for (comparison, method), color in colors.items()]
        fig.legend(handles=handles, loc="upper center", ncols=len(handles), handletextpad=0.3, columnspacing=1.0, bbox_to_anchor=(0.5, 1.0), frameon=False)
        return save(fig, root, DIFFERENCES_NAME, numbers, scheme)
