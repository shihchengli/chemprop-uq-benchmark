"""Compare three ways of choosing the calibration molecules (``uqbench calibration-procedures``).

``exchangeable``
    The two held-back subsets are pooled and divided at random into halves, ``redraws`` times
    (``config/procedures.yaml``). Draw 0 is the draw of the benchmark (:func:`uqbench.metrics.draws`).
``shift``
    One held-back subset calibrates and the other tests, and then the reverse.
``validation``
    The molecules that selected the epoch of the models calibrate, and all the held-back molecules test.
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
    table = pd.concat([held_back, validation], ignore_index=True)
    calibration = np.arange(len(table)) >= len(held_back)
    yield 0, table, calibration, ~calibration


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
                    with np.errstate(divide="ignore", invalid="ignore"):
                        row["relative_delta"] = row["delta"] / raw_width[key] if row["calibration"] == "conformal" else math.nan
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
    predictions of the validation molecules of some repeat are missing or differ from the manifest.
    """
    if not datasets:
        from .figures import forest_panels

        datasets = [dataset for _, dataset, _ in forest_panels()]
    folds = manifest_folds(root, scheme, datasets)
    if not folds:
        print(f"  {scheme}: no predictions in the manifest. {HOW_TO_GET}")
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
    print(f"{len(folds)} repeats of {len({dataset for dataset, _ in folds})} datasets: {len(stored[1])} interval rows in {results_dir(scheme)}")
    return True
