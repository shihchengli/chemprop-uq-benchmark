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

import math
from collections.abc import Iterator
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
    quantile_levels,
)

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
