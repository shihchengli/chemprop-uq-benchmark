"""Tests of the uncertainty-guided virtual screening of the antibiotic section."""

import numpy as np
import pandas as pd
import pytest

from uqbench import screening, store

ALPHA = 0.3173


def test_the_hit_rate_of_the_top_ranked_molecules_rises_when_the_least_confident_are_left_out():
    prediction = np.arange(100.0)  # the ten lowest predictions are the shortlist
    y = np.where(np.arange(100) < 6, 0.1, 0.5)  # six hits in it, the others are not
    uncertainty = np.where(np.arange(100) < 6, 0.01, 1.0) + np.arange(100) * 1e-6  # the hits are the confident ones
    curve, baseline = screening.hit_rate_curve(y, prediction, uncertainty, k=10, limit=0.2)
    assert baseline == pytest.approx(0.6)
    assert curve[0] == pytest.approx(0.6)  # nothing is left out
    assert curve[-1] == pytest.approx(1.0)  # only the most confident one is kept
    assert len(curve) == len(screening.CUTOFFS) and np.all(np.diff(curve) >= -1e-12)


def test_a_molecule_without_an_uncertainty_is_the_least_confident_one():
    prediction = np.arange(20.0)
    y = np.where(np.arange(20) == 0, 0.5, 0.1)  # the first molecule is the only miss, and has no uncertainty
    uncertainty = np.arange(20.0) + 1
    uncertainty[0] = np.nan
    curve, _ = screening.hit_rate_curve(y, prediction, uncertainty, k=10, limit=0.2)
    assert curve[0] == pytest.approx(0.9) and curve[-1] == pytest.approx(1.0)


def parts(n_held=40, n_validation=20, n_discovery=60, seed=0):
    """Held-back (subsets 4 and 5), validation (subset 6) and discovery (subset -1) predictions of one repeat."""
    rng = np.random.default_rng(seed)

    def frame(n, subsets, spread):
        truth = rng.normal(0.4, 0.3, n)
        y = truth + rng.normal(0, spread, n)
        members = {f"ensemble_{k}": truth + rng.normal(0, 0.05, n) for k in range(3)}
        return pd.DataFrame(
            {
                "id": [f"{subsets[0]}_{i}" for i in range(n)],
                "subset": np.resize(subsets, n),
                "target": "od600",
                "y": y,
                **members,
                "dropout_mean": truth,
                "dropout_var": np.full(n, 0.01),
                "mve_mean": truth,
                "mve_var": np.full(n, spread**2) * (1 + np.arange(n) / n),
                "evidential_mean": truth,
                "evidential_v": np.full(n, 2.0),
                "evidential_alpha": np.full(n, 3.0),
                "evidential_beta": np.full(n, 0.02),
                f"quantile_{ALPHA}_lower": truth - 0.5 * spread * (1 + np.arange(n) % 7),  # widths that differ, so that the ranking is not a tie
                f"quantile_{ALPHA}_upper": truth + 0.5 * spread * (1 + np.arange(n) % 7),
            }
        )

    return frame(n_held, [4, 5], 0.2), frame(n_validation, [6], 0.2), frame(n_discovery, [-1], 0.2)


def test_the_discovery_outputs_of_a_replicate_have_every_method_and_the_calibration_only_changes_the_calibrated_ones():
    held, validation, discovery = parts()
    on_held = screening.replicate_outputs(held, validation, discovery, "heldout", ALPHA)
    on_validation = screening.replicate_outputs(held, validation, discovery, "validation", ALPHA)
    assert tuple(on_held) == screening.LABELS
    for label, (prediction, variance, y) in on_held.items():
        assert len(prediction) == len(variance) == len(y) == len(discovery)
        assert np.array_equal(y, discovery["y"].to_numpy())
    for label in ("Ensemble", "Dropout", "Evidential", "MVE", "QR"):  # not calibrated
        assert np.array_equal(on_held[label][1], on_validation[label][1])
    for label in ("CMVE", "CQR"):  # calibrated on other molecules
        assert not np.allclose(on_held[label][1], on_validation[label][1])
    # a conformal interval is the raw one widened by the same amount, so the ranking of the molecules is the same
    assert np.array_equal(np.argsort(on_held["CQR"][1], kind="stable"), np.argsort(on_held["QR"][1], kind="stable"))
    assert np.array_equal(np.argsort(on_held["CMVE"][1], kind="stable"), np.argsort(on_held["MVE"][1], kind="stable"))


def test_the_calibration_sets_are_the_first_held_back_subset_and_the_validation_set():
    held, validation, discovery = parts()
    calibration = screening.calibration_rows(held, validation, "heldout")
    assert calibration.sum() == (held["subset"] == 4).sum() and not calibration[len(held) :].any()
    calibration = screening.calibration_rows(held, validation, "validation")
    assert calibration.sum() == len(validation) and calibration[len(held) :].sum() == len(validation) and not calibration[: len(held)].any()
    with pytest.raises(ValueError, match="calibration"):
        screening.calibration_rows(held, validation, "test")


def write_store(root, repeats=3):
    """A store of three repeats of a dataset with the three parts of the predictions."""
    entries = []
    for repeat in range(repeats):
        held, validation, discovery = parts(seed=repeat)
        models = ["ensemble_0", "ensemble_1", "ensemble_2", "dropout", "mve", "evidential", f"quantile_{ALPHA}"]
        for part, frame in (("", held), ("validation", validation), ("discovery", discovery)):
            keys = frame[["id", "subset", "target", "y"]].astype(str)
            store.write_keys(root, "random", "stokes", repeat, keys, {}, part)
            for model in models:
                columns = frame[[name for name in frame if store.model_of_column(name) == model]].astype(str)
                store.write_model(root, "random", "stokes", repeat, model, columns, {}, part)
            entries += [("stokes", repeat, store.part_name(part, model)) for model in models]
    store.write_manifest(root, "random", sorted(entries, key=lambda entry: (entry[1], entry[2].count("/"))))


def test_the_curves_of_a_dataset_have_a_row_for_each_repeat(tmp_path):
    write_store(tmp_path)
    for calibration in screening.CALIBRATIONS:
        curves = screening.screening_curves(tmp_path, "stokes", "random", calibration, ALPHA)
        assert set(curves) == {"rmse", "calibration", "hit_rate", "baseline"}
        assert set(curves["rmse"]) == set(screening.LABELS)
        assert curves["rmse"]["CQR"].shape == (3, len(screening.CUTOFFS))
        assert curves["calibration"]["MVE"].shape == (3, len(screening.LEVELS))
        assert curves["hit_rate"]["Dropout"].shape == (3, len(screening.CUTOFFS))
        assert curves["baseline"]["Dropout"].shape == (3,)


def test_the_figure_is_written_with_its_numbers_for_both_calibrations(tmp_path):
    write_store(tmp_path)
    for name in ("stokes", "stokes-validation"):
        files = screening.screening_figure(tmp_path, name, "random", ALPHA)
        assert {path.suffix for path in files} == {".pdf", ".png", ".svg", ".csv"} and all(path.exists() for path in files)
    numbers = pd.read_csv(tmp_path / "figures" / "random" / "stokes.csv")
    assert {"panel", "label", "x", "mean", "ci"} <= set(numbers) and set(numbers["panel"]) == {"A", "B", "C"}
    with pytest.raises(ValueError, match="no screening figure"):
        screening.screening_figure(tmp_path, "nope", "random", ALPHA)
