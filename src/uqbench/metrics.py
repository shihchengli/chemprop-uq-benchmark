"""Calibrate on part of the held-back molecules and measure the uncertainties on the rest.

This stage needs no GPU. It reads the raw model outputs written by
:mod:`uqbench.predict` and, for every dataset, target and repeat, divides the
held-back molecules into a calibration set and a test set in two ways:

``exchangeable``
    The two held-back subsets are pooled and divided at random into halves,
    ``redraws`` times (``config/analysis.yaml``; once in the benchmark). Whole molecules are
    moved, so a molecule measured in several species is never on both sides.
    Calibration and test molecules then come from the same distribution, which
    is the condition of the conformal coverage guarantee.
``shift``
    One held-back subset is the calibration set and the other is the test set,
    and then the reverse. The subsets hold different clusters of molecules, so
    the test molecules differ from the calibration ones and the guarantee does
    not apply.

Uncertainty methods and their calibration:

``ensemble``, ``dropout``, ``mve``, ``evidential``
    A mean and a variance per molecule (for the ensemble, the variance of its
    members; for the evidential model, the total variance).

    * ``raw``: as given by the model. Intervals are the mean plus or minus the
      normal quantile times the standard deviation.
    * ``scaled``: all variances are multiplied by one factor, the mean of
      squared error over variance on the calibration set (the factor that
      minimizes the negative log-likelihood). Intervals as above.
    * ``conformal``: the recipe of conformal quantile regression applied to
      the raw intervals. For each level alpha, the interval of the raw method
      at that level (mean plus or minus the normal quantile times the standard
      deviation) has both ends moved outward by the conformal quantile of
      ``max(lower - y, y - upper)`` on the calibration set (inward if it is
      negative). The standard deviation is half the width of the interval at
      ``sigma_alpha``, divided by its normal quantile; where that width is not
      positive, the molecule has no usable standard deviation. The rank
      correlation ranks the molecules by the width itself, positive or not
      (as for the quantile method), so it is that of the raw method.
``quantile``
    * ``raw``: the interval between the two quantiles given by the model
      trained at that alpha.
    * ``conformal``: conformal quantile regression. Both ends are moved outward
      by the conformal quantile of ``max(lower - y, y - upper)`` on the
      calibration set (inward if it is negative).

Everything here is done for one split scheme at a time, and every path below
is under ``results/<scheme>`` (or ``data/reports/<scheme>`` for the summaries).
Each repeat of a dataset is evaluated on its own and its rows are written to
``metrics/<dataset>/repeat_<n>_sigma.csv`` and ``..._interval.csv``.
Two tables are assembled from those files, with one row per dataset, target,
repeat, protocol, draw, method and calibration (and, in the second, alpha):

``metrics_sigma.csv``
    Measures that take a standard deviation per molecule, as in the original
    study: errors of the point prediction, Spearman correlation between
    absolute error and uncertainty, negative log-likelihood, miscalibration
    area, expected normalized calibration error, sharpness, dispersion, and
    the area between the confidence curve and its oracle. For the quantile
    method the point prediction is the midpoint of the interval of the model
    trained at ``sigma_alpha`` (one standard deviation on each side), and the
    standard deviation is half its width.
``metrics_interval.csv``
    Measures of the intervals themselves at each alpha: the fraction of test
    values inside, the mean and median width, and the interval score.

``metrics_sigma_summary.csv`` and ``metrics_interval_summary.csv`` average these over the draws of
each repeat and give the mean and standard deviation over the repeats.
"""

from __future__ import annotations

import hashlib
import io
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .store import HOW_TO_GET, PredictionError, listed, load_predictions, manifest_folds
from .train import list_jobs
from .reports import write_if_changed
from .split import DEFAULT_SCHEME, scheme_reports_dir

ANALYSIS_CONFIG = Path("config/analysis.yaml")
RESULTS_DIR = Path("results")
TABLES = ("sigma", "interval")
# Raise this number when the calculation changes, so that the workflow
# (Snakefile) evaluates every repeat again.
FORMAT = 1
VARIANCE_METHODS = ("ensemble", "dropout", "mve", "evidential")
KEYS = ["dataset", "target", "repeat", "protocol", "draw", "method", "calibration"]


def results_dir(scheme: str) -> Path:
    """The directory of the metric tables of a scheme."""
    return RESULTS_DIR / scheme


def load_analysis(root: Path) -> dict:
    """Read ``config/analysis.yaml`` under the repository root."""
    with open(root / ANALYSIS_CONFIG) as file:
        return yaml.safe_load(file)


def normal_quantile(coverage: float) -> float:
    """Return z such that a normal variable is within z standard deviations with this probability."""
    from scipy.special import erfinv

    return float(erfinv(coverage) * math.sqrt(2))


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Return the split-conformal quantile: the ceil((n + 1)(1 - alpha))-th smallest score.

    It is infinite when the calibration set is too small for the level, and a
    score that is not a number counts as infinitely large.
    """
    scores = np.sort(np.where(np.isnan(scores), np.inf, scores))
    rank = math.ceil((len(scores) + 1) * (1 - alpha))
    return math.inf if rank > len(scores) else float(scores[rank - 1])


def quantile_levels(predictions: pd.DataFrame) -> list[float]:
    """The levels (alpha) of the quantile models in a prediction file, from the widest interval to the narrowest.

    The levels a dataset has depend on its size (see :func:`uqbench.train.usable_alphas`).
    """
    found = [float(name[len("quantile_") : -len("_lower")]) for name in predictions if name.startswith("quantile_") and name.endswith("_lower")]
    return sorted(found)


def mean_and_variance(table: pd.DataFrame, method: str) -> tuple[np.ndarray, np.ndarray]:
    """Return the mean and variance that a method gives for every row."""
    if method == "ensemble":
        members = table[[name for name in table if name.startswith("ensemble_")]].to_numpy()
        return members.mean(axis=1), members.var(axis=1)
    if method == "evidential":
        aleatoric = table["evidential_beta"] / (table["evidential_alpha"] - 1)
        total = aleatoric * (1 + 1 / table["evidential_v"])
        return table["evidential_mean"].to_numpy(), total.to_numpy()
    return table[f"{method}_mean"].to_numpy(), table[f"{method}_var"].to_numpy()


def draws(table: pd.DataFrame, protocol: str, redraws: int, name: str):
    """Yield (draw, calibration rows, test rows) as boolean arrays over the rows of a repeat."""
    if protocol == "shift":
        subsets = sorted(table["subset"].unique())
        if len(subsets) != 2:
            raise ValueError(f"{name}: expected two held-back subsets, found {subsets}")
        for draw, subset in enumerate(subsets):
            calibration = (table["subset"] == subset).to_numpy()
            yield draw, calibration, ~calibration
        return
    molecules = np.sort(table["id"].unique())
    for draw in range(redraws):
        seed = int(hashlib.sha256(f"{name}/draw_{draw}".encode()).hexdigest(), 16) % 2**63
        shuffled = np.random.default_rng(seed).permutation(molecules)
        calibration = table["id"].isin(shuffled[: len(shuffled) // 2]).to_numpy()
        yield draw, calibration, ~calibration


def sigma_metrics(y: np.ndarray, mean: np.ndarray, sigma: np.ndarray, ence_bins: int, ranking: np.ndarray | None = None) -> dict:
    """Return the measures that take one standard deviation per molecule.

    ``ranking``: what the rank correlation and the confidence-curve area rank the
    molecules by, if not the standard deviation (for a method that leaves some
    molecules without one).
    """
    error = np.abs(mean - y)
    variance = sigma**2
    usable = np.isfinite(sigma) & (sigma > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        nll = np.log(2 * np.pi * variance) / 2 + error**2 / (2 * variance)
    levels = np.arange(1, 100) / 100
    inside = [np.mean(sigma * normal_quantile(level) >= error) for level in levels]
    miscalibration_area = float(0.01 * np.abs(np.array(inside) - levels).sum())

    order = np.argsort(variance, kind="stable")
    bins = min(len(y), ence_bins)
    root_mean_variance = np.array([np.sqrt(part.mean()) for part in np.array_split(variance[order], bins)])
    rmse = np.array([np.sqrt((part**2).mean()) for part in np.array_split(error[order], bins)])
    with np.errstate(divide="ignore", invalid="ignore"):
        relative = np.abs(root_mean_variance - rmse) / root_mean_variance
    finite = sigma[np.isfinite(sigma)]
    return {
        "n_test": len(y),
        "n_unusable_sigma": int((~usable).sum()),
        "rmse": float(np.sqrt((error**2).mean())),
        "mae": float(error.mean()),
        "spearman": rank_correlation(error, sigma, usable) if ranking is None else rank_correlation(error, ranking, np.isfinite(ranking)),
        "nll": float(nll[np.isfinite(nll)].mean()) if np.isfinite(nll).any() else math.nan,
        "miscalibration_area": miscalibration_area,
        "ence": float(relative[np.isfinite(relative)].mean()) if np.isfinite(relative).any() else math.nan,
        "sharpness": float(np.sqrt((finite**2).mean())),
        "cv": float(finite.std(ddof=1) / finite.mean()) if len(finite) > 1 and finite.mean() > 0 else math.nan,
        "confidence_curve_area": confidence_curve_area(error, sigma if ranking is None else ranking),
    }


def rank_correlation(error: np.ndarray, uncertainty: np.ndarray, varied: np.ndarray) -> float:
    """Return Spearman's correlation of error and uncertainty, if the uncertainty differs among the ``varied`` molecules."""
    from scipy.stats import spearmanr

    return float(spearmanr(error, uncertainty).correlation) if np.ptp(uncertainty[varied]) > 0 else math.nan


def confidence_curve_area(error: np.ndarray, sigma: np.ndarray) -> float:
    """Return the area between the confidence curve (RMSE) and its oracle.

    The most uncertain 0%, 2%, ..., 98% of the molecules are left out in turn
    and the RMSE of the rest is taken; the oracle leaves out the largest errors
    instead. The area is the sum of the differences, as in the original study.
    """

    def curve(key: np.ndarray) -> np.ndarray:
        squared = error[np.argsort(key, kind="stable")] ** 2
        running = np.sqrt(np.cumsum(squared) / np.arange(1, len(squared) + 1))
        kept = np.rint((len(squared) - 1) * (1 - np.arange(0, 1, 0.02))).astype(int)
        return running[kept]

    return float((curve(np.where(np.isnan(sigma), np.inf, sigma)) - curve(error)).sum())


def interval_metrics(y: np.ndarray, lower: np.ndarray, upper: np.ndarray, alpha: float) -> dict:
    """Return the measures of intervals meant to hold the value with probability 1 - alpha."""
    width = upper - lower
    below = np.clip(lower - y, 0, None)
    above = np.clip(y - upper, 0, None)
    return {
        "n_test": len(y),
        "coverage": float(((y >= lower) & (y <= upper)).mean()),
        "mean_width": float(width.mean()),
        "median_width": float(np.median(width)),
        "interval_score": float((width + 2 / alpha * (below + above)).mean()),
    }


def quantile_bounds(lower: np.ndarray, upper: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the bounds of quantile intervals in order: the lower value of each pair first.

    Chemprop's quantile regression gives the two bounds as separate outputs and nothing keeps the lower one below the
    upper one, so a pair can come out inverted. Sorting the pair is the rearrangement of crossing quantiles
    (Chernozhukov, Fernandez-Val and Galichon, Econometrica 2010): it keeps the midpoint, and gives a pair at least as
    close to the true quantiles as the inverted one. A pair that is not a number stays so.
    """
    return np.minimum(lower, upper), np.maximum(lower, upper)


def interval_sigma(lower: np.ndarray, upper: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    """Return (standard deviation, signed half-width) of intervals that cover with probability ``1 - alpha``.

    The standard deviation is the half-width over the normal quantile of the level. An interval that has no width
    (a conformal shift can narrow one past nothing) has no standard deviation, but it is still the one the method is
    most confident about: the half-width is signed, and the molecules are ranked by it. This is the rule of every
    method that is calibrated by conformal prediction, quantile regression included.
    """
    half = (upper - lower) / 2
    with np.errstate(invalid="ignore"):
        return np.where(half > 0, half / normal_quantile(1 - alpha), np.nan), half


def conformalize(y: np.ndarray, lower: np.ndarray, upper: np.ndarray, calibration: np.ndarray, alpha: float):
    """Move both ends of the intervals by the conformal quantile of ``max(lower - y, y - upper)``."""
    shift = conformal_quantile(np.maximum(lower - y, y - upper)[calibration], alpha)
    return lower - shift, upper + shift


def evaluate_draw(
    table: pd.DataFrame, calibration: np.ndarray, test: np.ndarray, alphas: list[float], sigma_alpha: float, ence_bins: int
) -> tuple[list[dict], list[dict]]:
    """Calibrate on some rows of one target and measure on others. Return the two lists of table rows."""
    y = table["y"].to_numpy()
    sigma_rows, interval_rows = [], []

    def record(method: str, kind: str, mean, sigma, intervals: dict, ranking=None) -> None:
        label = {"method": method, "calibration": kind, "n_calibration": int(calibration.sum())}
        ranked = None if ranking is None else ranking[test]
        sigma_rows.append(label | sigma_metrics(y[test], mean[test], sigma[test], ence_bins, ranked))
        for alpha, (lower, upper) in intervals.items():
            interval_rows.append(label | {"alpha": alpha} | interval_metrics(y[test], lower[test], upper[test], alpha))

    for method in VARIANCE_METHODS:
        mean, variance = mean_and_variance(table, method)
        with np.errstate(invalid="ignore"):
            sigma = np.sqrt(variance)
        error = np.abs(mean - y)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = error / sigma
        record(method, "raw", mean, sigma, {a: (mean - normal_quantile(1 - a) * sigma, mean + normal_quantile(1 - a) * sigma) for a in alphas})  # fmt: skip
        squared = ratio[calibration] ** 2
        factor = math.sqrt(squared[np.isfinite(squared)].mean())
        scaled = factor * sigma
        record(method, "scaled", mean, scaled, {a: (mean - normal_quantile(1 - a) * scaled, mean + normal_quantile(1 - a) * scaled) for a in alphas})  # fmt: skip
        conformal = {}
        for alpha in {*alphas, sigma_alpha}:
            z = normal_quantile(1 - alpha)
            with np.errstate(invalid="ignore"):
                conformal[alpha] = conformalize(y, mean - z * sigma, mean + z * sigma, calibration, alpha)
        calibrated, half = interval_sigma(*conformal[sigma_alpha], sigma_alpha)
        record(method, "conformal", mean, calibrated, {a: conformal[a] for a in alphas}, ranking=half)

    raw = {a: quantile_bounds(table[f"quantile_{a}_lower"].to_numpy(), table[f"quantile_{a}_upper"].to_numpy()) for a in alphas}
    conformal = {alpha: conformalize(y, lower, upper, calibration, alpha) for alpha, (lower, upper) in raw.items()}
    for kind, intervals in (("raw", raw), ("conformal", conformal)):
        sigma, half = interval_sigma(*intervals[sigma_alpha], sigma_alpha)
        record("quantile", kind, (raw[sigma_alpha][0] + raw[sigma_alpha][1]) / 2, sigma, intervals, ranking=half)
    return sigma_rows, interval_rows


def repeat_predictions(root: Path, scheme: str, dataset: str, repeat: int) -> pd.DataFrame:
    """Return the predictions of a repeat, which must have every model of the configuration.

    A repeat that lacks a model (not trained or not predicted yet) is refused,
    so that no method is evaluated from a part of its models, such as an
    ensemble of fewer members.
    """
    present = listed(root, scheme)
    configured = [job.model for job in list_jobs(root, [dataset], [repeat], scheme)]
    missing = [model for model in configured if (dataset, repeat, model) not in present]
    if missing and len(missing) < len(configured):
        raise PredictionError(
            f"{scheme} {dataset} repeat {repeat}: the manifest has no predictions of {', '.join(missing)}. "
            "Run `uqbench train` and `uqbench predict`, or take the models out of config/training.yaml."
        )
    return load_predictions(root, scheme, dataset, repeat)


def evaluate_fold(
    root: Path, dataset: str, repeat: int, scheme: str = DEFAULT_SCHEME
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate every target, protocol and draw of one repeat of a dataset."""
    predictions = repeat_predictions(root, scheme, dataset, repeat)
    analysis = load_analysis(root)
    alphas = quantile_levels(predictions)
    sigma_rows, interval_rows = [], []
    for target, table in predictions.groupby("target", sort=False):
        table = table.reset_index(drop=True)
        for protocol in ("exchangeable", "shift"):
            name = f"{dataset}/repeat_{repeat}"
            for draw, calibration, test in draws(table, protocol, analysis["redraws"], name):
                label = {"dataset": dataset, "target": target, "repeat": repeat, "protocol": protocol, "draw": draw}
                new = evaluate_draw(table, calibration, test, alphas, analysis["sigma_alpha"], analysis["ence_bins"])
                sigma_rows += [label | row for row in new[0]]
                interval_rows += [label | row for row in new[1]]
    return pd.DataFrame(sigma_rows), pd.DataFrame(interval_rows)


def summarize(table: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Average over the draws of each repeat, then give the mean and the sample standard deviation (n - 1) over repeats."""
    groups = [key for key in keys if key not in ("repeat", "draw")]
    values = [name for name in table if name not in keys and not name.startswith("n_")]
    per_repeat = table.groupby([*groups, "repeat"], sort=False)[values].mean()
    grouped = per_repeat.groupby(groups, sort=False)
    summary = grouped.mean().add_suffix("_mean").join(grouped.std(ddof=1).add_suffix("_std"))
    summary.insert(0, "repeats", grouped.size())
    return summary[["repeats", *(f"{name}_{part}" for name in values for part in ("mean", "std"))]].reset_index()


def fold_file(root: Path, dataset: str, repeat: int, table: str, scheme: str = DEFAULT_SCHEME) -> Path:
    """The file with the rows of one repeat of a dataset in one of the tables."""
    return root / results_dir(scheme) / "metrics" / dataset / f"repeat_{repeat}_{table}.csv"


def metrics_job(root: Path, dataset: str, repeat: int, scheme: str = DEFAULT_SCHEME) -> bool:
    """Evaluate one repeat of a dataset and write its rows. Return whether it had predictions."""
    try:
        tables = evaluate_fold(root, dataset, repeat, scheme)
    except PredictionError as error:
        print(f"  {error}")
        return False
    for name, table in zip(TABLES, tables):
        text = table.to_csv(index=False, lineterminator="\n", float_format="%.8g")
        write_if_changed(fold_file(root, dataset, repeat, name, scheme), text.encode())
    return True


def write_tables(root: Path, scheme: str = DEFAULT_SCHEME) -> None:
    """Assemble the two tables of a scheme from the files of the repeats, and write their summaries."""
    folds = manifest_folds(root, scheme)
    for name, keys in zip(TABLES, (KEYS, [*KEYS, "alpha"])):
        files = [fold_file(root, *fold, name, scheme) for fold in folds]
        texts = [path.read_text() for path in files if path.exists()]
        if not texts:
            continue
        headers = {text.split("\n", 1)[0] for text in texts}
        if len(headers) > 1:
            raise ValueError(f"the {name} files in {results_dir(scheme) / 'metrics'} have different columns")
        content = headers.pop() + "\n" + "".join(text.split("\n", 1)[1] for text in texts)
        output = results_dir(scheme) / f"metrics_{name}.csv"
        write_if_changed(root / output, content.encode())
        table = pd.read_csv(io.StringIO(content))
        summary = summarize(table, keys).to_csv(index=False, lineterminator="\n", float_format="%.6g")
        write_if_changed(root / scheme_reports_dir(scheme) / f"metrics_{name}_summary.csv", summary.encode())
        print(f"{len(table)} rows in {output}, {summary.count(chr(10)) - 1} in the summary")


def metrics_all(
    root: Path, datasets: list[str] | None = None, workers: int = 8, scheme: str = DEFAULT_SCHEME
) -> bool:
    """Evaluate every repeat of a scheme that the prediction manifest lists and write the tables.

    Return whether there were predictions and all of them were as the manifest says.
    """
    folds = manifest_folds(root, scheme, datasets)
    if not folds:
        print(f"  {scheme}: no predictions in the manifest. {HOW_TO_GET}")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(metrics_job, root, dataset, repeat, scheme) for dataset, repeat in folds]
        done = [job.result() for job in jobs]
    write_tables(root, scheme)
    return bool(done) and all(done)
