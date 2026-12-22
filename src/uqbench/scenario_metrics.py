"""Measures of the controlled experiments (:mod:`uqbench.scenarios`), by group of molecules.

The calibration molecules of a scenario are the held-back molecules of subset 0
and the test molecules those of subset 1, as stored with the predictions. For
every model that has predictions, the standard deviation and the interval of
one standard deviation on each side (level ``sigma_alpha``) are taken as the
model gives them (``raw``) and after the conformal correction that the
calibration molecules give (``conformal``; for the MVE model this is CMVE, for
the quantile model CQR). The table has one row per scenario, method,
calibration and group of test molecules:

``n``, ``n_calibration``, ``n_unusable_sigma``, ``n_infinite_sigma``
    The test molecules of the group, the calibration molecules, the test
    molecules without a finite positive standard deviation (left out of the
    standard deviations, kept in the errors and the coverage), and those among
    them whose standard deviation is infinite (the evidential variance when
    alpha is 1), as opposed to zero, negative or undefined.
``mae``, ``rmse``
    Of the point prediction against the label of the test molecules.
``mean_sigma``, ``rms_sigma``
    The mean and the root mean square of the standard deviation.
``coverage``, ``delta_coverage``
    The fraction of the test molecules inside the interval, and its difference
    from the nominal level ``1 - sigma_alpha``.
``delta``
    The conformal correction Delta (added to both ends of the interval, in the
    units of the target); empty for ``raw``.

Groups (``grouping``, ``group``): ``all``; ``domain`` (inside or outside the
domain the models were trained on); ``nitrogen`` (the molecule has a nitrogen
atom); ``noise`` (the molecule is in the group with the larger noise);
``heavy_atoms``; ``h298_bin`` (the clean value rounded to a multiple of 30, the
centre of its bin); and ``domain_bin`` (``<in_domain>|<bin centre>``).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import conformal_quantile, conformalize, load_analysis, mean_and_variance, normal_quantile, quantile_bounds
from .reports import write_if_changed
from .scenarios import SCHEME, load_scenarios
from .store import HOW_TO_GET, PredictionError, load_predictions, manifest_folds

BIN = 30
GROUPINGS = {"domain": "in_domain", "nitrogen": "has_nitrogen", "noise": "high_noise", "heavy_atoms": "heavy_atoms"}
RESULTS = Path("results") / SCHEME


def methods_present(table: pd.DataFrame) -> list[str]:
    """Return the variance methods that have predictions in the table, in the order of the benchmark."""
    present = {
        "ensemble": any(name.startswith("ensemble_") for name in table),
        "dropout": "dropout_mean" in table,
        "mve": "mve_mean" in table,
        "evidential": "evidential_mean" in table,
    }
    return [method for method, found in present.items() if found]


def estimates(table: pd.DataFrame, calibration: np.ndarray, sigma_alpha: float):
    """Yield (method, calibration kind, mean, sigma, lower, upper, delta) for every model of the table."""
    y = table["y"].to_numpy()
    z = normal_quantile(1 - sigma_alpha)
    for method in methods_present(table):
        mean, variance = mean_and_variance(table, method)
        with np.errstate(invalid="ignore"):
            sigma = np.sqrt(variance)
            lower, upper = mean - z * sigma, mean + z * sigma
            yield method, "raw", mean, sigma, lower, upper, math.nan
            delta = conformal_quantile(np.maximum(lower - y, y - upper)[calibration], sigma_alpha)
            low, high = conformalize(y, lower, upper, calibration, sigma_alpha)
            yield method, "conformal", mean, (high - low) / 2 / z, low, high, delta
    name = f"quantile_{sigma_alpha}"
    if f"{name}_lower" in table:
        lower, upper = quantile_bounds(table[f"{name}_lower"].to_numpy(), table[f"{name}_upper"].to_numpy())
        mean = (lower + upper) / 2
        yield "quantile", "raw", mean, (upper - lower) / 2 / z, lower, upper, math.nan
        delta = conformal_quantile(np.maximum(lower - y, y - upper)[calibration], sigma_alpha)
        low, high = conformalize(y, lower, upper, calibration, sigma_alpha)
        yield "quantile", "conformal", mean, (high - low) / 2 / z, low, high, delta


def groups_of(table: pd.DataFrame, test: np.ndarray):
    """Yield (grouping, group, rows) with the test rows of each group, as boolean arrays."""
    yield "all", "all", test
    for grouping, column in GROUPINGS.items():
        if column not in table or table[column].isna().all():
            continue
        values = table[column]
        for value in sorted(values[test].dropna().unique()):
            yield grouping, str(value), test & (values == value).to_numpy()
    if "y_clean" in table:
        centre = (np.round(table["y_clean"] / BIN) * BIN).astype(int)
        for value in sorted(centre[test].unique()):
            yield "h298_bin", str(value), test & (centre == value).to_numpy()
        if "in_domain" in table:
            # Inside and outside the domain in the same bin, as "<in_domain>|<bin>".
            inside = table["in_domain"].astype(bool)
            for domain in (True, False):
                for value in sorted(centre[test & (inside == domain).to_numpy()].unique()):
                    yield "domain_bin", f"{domain}|{value}", test & (inside == domain).to_numpy() & (centre == value).to_numpy()


def group_rows(table: pd.DataFrame, sigma_alpha: float) -> list[dict]:
    """Return the rows of the table of measures for the held-back molecules of one scenario."""
    calibration = (table["subset"] == 0).to_numpy()
    test = (table["subset"] == 1).to_numpy()
    y = table["y"].to_numpy()
    rows = []
    for method, kind, mean, sigma, lower, upper, delta in estimates(table, calibration, sigma_alpha):
        usable = np.isfinite(sigma) & (sigma > 0)
        for grouping, group, rows_of in groups_of(table, test):
            error = mean[rows_of] - y[rows_of]
            kept = sigma[rows_of][usable[rows_of]]
            coverage = float(((y[rows_of] >= lower[rows_of]) & (y[rows_of] <= upper[rows_of])).mean())
            rows.append(
                {
                    "method": method,
                    "calibration": kind,
                    "grouping": grouping,
                    "group": group,
                    "n": int(rows_of.sum()),
                    "n_calibration": int(calibration.sum()),
                    "n_unusable_sigma": int((~usable[rows_of]).sum()),
                    "n_infinite_sigma": int(np.isposinf(sigma[rows_of]).sum()),
                    "mae": float(np.abs(error).mean()),
                    "rmse": float(np.sqrt((error**2).mean())),
                    "mean_sigma": float(kept.mean()) if len(kept) else math.nan,
                    "rms_sigma": float(np.sqrt((kept**2).mean())) if len(kept) else math.nan,
                    "coverage": coverage,
                    "delta_coverage": coverage - (1 - sigma_alpha),
                    "delta": delta,
                }
            )
    return rows


def scenario_metrics(root: Path) -> bool:
    """Write ``results/controlled/metrics_groups.csv`` for the scenarios that have predictions.

    Return whether every scenario has predictions.
    """
    sigma_alpha = load_analysis(root)["sigma_alpha"]
    frames, complete = [], True
    for name in load_scenarios(root)["scenarios"]:
        if (name, 0) not in set(manifest_folds(root, SCHEME)):
            print(f"  {name}: no predictions in the manifest. {HOW_TO_GET}")
            complete = False
            continue
        try:
            table = load_predictions(root, SCHEME, name, 0)
        except PredictionError as error:
            print(f"  {error}")
            complete = False
            continue
        frames.append(pd.DataFrame(group_rows(table, sigma_alpha)).assign(scenario=name))
    if frames:
        result = pd.concat(frames, ignore_index=True)
        result = result[["scenario", *(column for column in result if column != "scenario")]]
        text = result.to_csv(index=False, lineterminator="\n", float_format="%.8g")
        write_if_changed(root / RESULTS / "metrics_groups.csv", text.encode())
        print(f"{len(result)} rows in {RESULTS / 'metrics_groups.csv'}")
    return complete and bool(frames)
