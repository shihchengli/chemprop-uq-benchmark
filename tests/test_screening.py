"""Tests of the uncertainty-guided virtual screening of the antibiotic section."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm, t

from uqbench import cli, screening, store

ALPHA = 0.3173
Z = norm.ppf(1 - ALPHA / 2)  # the standard deviations of the central interval of probability 1 - ALPHA


def test_the_hit_rate_of_the_top_ranked_molecules_rises_when_the_least_confident_are_left_out():
    prediction = np.arange(100.0)  # the ten lowest predictions are the shortlist
    y = np.where(np.arange(100) < 6, 0.1, 0.5)  # six hits in it, the others are not
    uncertainty = np.where(np.arange(100) < 6, 0.01, 1.0) + np.arange(100) * 1e-6  # the hits are the confident ones
    curve, baseline = screening.hit_rate_curve(y, prediction, uncertainty, k=10, limit=0.2)
    assert baseline == pytest.approx(0.6)
    assert curve[0] == pytest.approx(0.6)  # nothing is left out
    assert curve[-1] == pytest.approx(1.0)  # only the most confident one is kept
    assert len(curve) == len(screening.CUTOFFS) and np.all(np.diff(curve) >= -1e-12)


def test_the_hit_rate_of_a_small_shortlist_is_what_a_count_by_hand_gives():
    # the three lowest predictions are molecules 0, 1, 2 (uncertainties 0.3, 0.1, 0.2; molecule 2 is not a hit)
    prediction = np.array([1.0, 2.0, 3.0, 4.0])
    y = np.array([0.1, 0.1, 0.3, 0.1])
    uncertainty = np.array([0.3, 0.1, 0.2, 0.05])
    curve, baseline = screening.hit_rate_curve(y, prediction, uncertainty, k=3, limit=0.2)
    cutoffs = list(np.round(screening.CUTOFFS, 2))
    assert baseline == pytest.approx(2 / 3)
    assert curve[cutoffs.index(0.2)] == pytest.approx(2 / 3)  # the threshold is 0.3: all three are kept
    assert curve[cutoffs.index(0.6)] == pytest.approx(0.5)  # the threshold is 0.2: molecules 1 and 2 are kept
    assert curve[cutoffs.index(0.8)] == pytest.approx(1.0)  # the threshold is 0.1: only molecule 1 is kept


def test_a_measured_value_at_the_limit_is_not_a_hit():
    curve, baseline = screening.hit_rate_curve(np.array([0.2, 0.2, 0.1]), np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0]), k=3, limit=0.2)
    assert baseline == pytest.approx(1 / 3)


def test_a_molecule_without_an_uncertainty_is_the_least_confident_one():
    prediction = np.arange(20.0)
    y = np.where(np.arange(20) == 0, 0.5, 0.1)  # the first molecule is the only miss, and has no uncertainty
    uncertainty = np.arange(20.0) + 1
    uncertainty[0] = np.nan
    curve, _ = screening.hit_rate_curve(y, prediction, uncertainty, k=10, limit=0.2)
    assert curve[0] == pytest.approx(0.9) and curve[-1] == pytest.approx(1.0)


def parts(n_held=50, n_first=15, n_validation=20, n_discovery=60, seed=0, inverted=True):
    """Held-back (subsets 4 and 5, of ``n_first`` and the other molecules), validation (subset 6) and discovery
    (subset -1) predictions of one repeat. With ``inverted``, every fifth quantile pair has the lower bound above the
    upper one, as the quantile models of Chemprop give at times."""
    rng = np.random.default_rng(seed)

    def frame(n, label, subset):
        truth = rng.normal(0.4, 0.3, n)
        y = truth + rng.normal(0, 0.2, n)
        members = {f"ensemble_{k}": truth + rng.normal(0, 0.05, n) for k in range(3)}
        half = 0.05 + 0.01 * rng.permutation(n)  # all different: no ties in a ranking
        sign = np.where(inverted & (np.arange(n) % 5 == 0), -1.0, 1.0)
        return pd.DataFrame(
            {
                "id": [f"{label}_{i}" for i in range(n)],
                "subset": subset,
                "target": "od600",
                "y": y,
                **members,
                "dropout_mean": truth,
                "dropout_var": np.full(n, 0.01),
                "mve_mean": truth,
                "mve_var": 0.04 * (1 + np.arange(n) / n),
                "evidential_mean": truth,
                "evidential_v": np.full(n, 2.0),
                "evidential_alpha": np.full(n, 3.0),
                "evidential_beta": np.full(n, 0.02),
                f"quantile_{ALPHA}_lower": truth - sign * half,
                f"quantile_{ALPHA}_upper": truth + sign * half,
            }
        )

    held = frame(n_held, "held", np.where(np.arange(n_held) < n_first, 4, 5))
    return held, frame(n_validation, "validation", 6), frame(n_discovery, "discovery", -1)


def test_the_discovery_outputs_of_a_replicate_have_every_method_and_the_calibration_only_changes_the_calibrated_ones():
    held, validation, discovery = parts()
    on_held = screening.replicate_outputs(held, validation, discovery, "heldout", ALPHA)
    on_validation = screening.replicate_outputs(held, validation, discovery, "validation", ALPHA)
    assert tuple(on_held) == screening.LABELS
    for label, (prediction, uncertainty, variance, y) in on_held.items():
        assert len(prediction) == len(uncertainty) == len(variance) == len(y) == len(discovery)
        assert np.array_equal(y, discovery["y"].to_numpy())
    for label in ("Ensemble", "Dropout", "Evidential", "MVE", "QR"):  # not calibrated
        assert np.array_equal(on_held[label][1], on_validation[label][1])
    for label in ("CMVE", "CQR"):  # calibrated on other molecules
        assert not np.allclose(on_held[label][1], on_validation[label][1])


def test_inverted_quantile_bounds_are_sorted_so_that_qr_and_cqr_rank_the_molecules_alike():
    held, validation, discovery = parts()
    lower, upper = discovery[f"quantile_{ALPHA}_lower"].to_numpy(), discovery[f"quantile_{ALPHA}_upper"].to_numpy()
    assert (lower > upper).sum() == 12  # the fixture has inverted pairs
    for calibration in screening.CALIBRATIONS:
        out = screening.replicate_outputs(held, validation, discovery, calibration, ALPHA)
        qr_prediction, qr_uncertainty, qr_variance, _ = out["QR"]
        assert np.allclose(qr_prediction, (lower + upper) / 2)  # the midpoint does not depend on the order
        assert np.allclose(qr_uncertainty, np.abs(upper - lower) / 2 / Z)  # the width of the sorted pair
        assert np.allclose(qr_variance, qr_uncertainty**2)
        cqr_uncertainty = out["CQR"][1]
        assert not np.allclose(cqr_uncertainty, qr_uncertainty)  # the calibration widens (or narrows) the intervals
        # the same amount is added to every width: the ranking is the same, which includes the inverted pairs
        assert np.array_equal(np.argsort(cqr_uncertainty, kind="stable"), np.argsort(qr_uncertainty, kind="stable"))
        assert np.array_equal(np.argsort(out["CMVE"][1], kind="stable"), np.argsort(out["MVE"][1], kind="stable"))


def test_an_empty_conformal_interval_is_the_most_confident_one_and_covers_nothing():
    held, validation, discovery = parts()
    middle = validation["dropout_mean"]  # wide intervals on the calibration molecules: the conformal shift is negative
    validation = validation.assign(**{f"quantile_{ALPHA}_lower": middle - 0.4, f"quantile_{ALPHA}_upper": middle + 0.4})
    out = screening.replicate_outputs(held, validation, discovery, "validation", ALPHA)
    uncertainty, variance = out["CQR"][1:3]
    narrowed = uncertainty < 0  # the narrowest intervals are narrowed past nothing
    assert narrowed.any() and not narrowed.all()
    assert np.all(variance[narrowed] == 0) and np.all(variance >= 0)
    assert np.argmin(uncertainty) == np.argmin(out["QR"][1])  # the narrowest of QR is the most confident of CQR
    assert np.array_equal(np.argsort(uncertainty, kind="stable"), np.argsort(out["QR"][1], kind="stable"))


def test_calibrating_never_looks_at_the_discovery_molecules():
    held, validation, discovery = parts()
    other = discovery.assign(y=discovery["y"] + 5.0)  # measured values that no calibration may have used
    for calibration in screening.CALIBRATIONS:
        first = screening.replicate_outputs(held, validation, discovery, calibration, ALPHA)
        second = screening.replicate_outputs(held, validation, other, calibration, ALPHA)
        for label in screening.LABELS:
            assert np.array_equal(first[label][1], second[label][1]), label


def test_the_calibration_sets_are_the_first_held_back_subset_and_the_validation_set():
    held, validation, discovery = parts()  # the subsets of the held-back molecules have 15 and 35 molecules
    calibration = screening.calibration_rows(held, validation, "heldout")
    assert np.array_equal(calibration, np.r_[(held["subset"] == 4).to_numpy(), np.zeros(len(validation), bool)])
    assert calibration.sum() == 15
    calibration = screening.calibration_rows(held, validation, "validation")
    assert np.array_equal(calibration, np.r_[np.zeros(len(held), bool), np.ones(len(validation), bool)])
    with pytest.raises(ValueError, match="calibration"):
        screening.calibration_rows(held, validation, "test")


def write_store(root, repeats=3, inverted=True, models=None):
    """A store of repeats of a dataset with the three parts of the predictions."""
    entries = []
    for repeat in range(repeats):
        held, validation, discovery = parts(seed=repeat, inverted=inverted)
        names = models or ["ensemble_0", "ensemble_1", "ensemble_2", "dropout", "mve", "evidential", f"quantile_{ALPHA}"]
        for part, frame in (("", held), ("validation", validation), ("discovery", discovery)):
            keys = frame[["id", "subset", "target", "y"]].astype(str)
            store.write_keys(root, "random", "stokes", repeat, keys, {}, part)
            for model in names:
                columns = frame[[name for name in frame if store.model_of_column(name) == model]].astype(str)
                store.write_model(root, "random", "stokes", repeat, model, columns, {}, part)
            entries += [("stokes", repeat, store.part_name(part, model)) for model in names]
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


def test_the_curves_of_dropout_and_mve_are_what_a_calculation_by_hand_gives(tmp_path):
    """The calibration curve of Dropout (a constant standard deviation of 0.1) and the confidence curve of MVE
    (the uncertainty grows with the index of the molecule), from the discovery molecules of each repeat."""
    write_store(tmp_path)
    curves = screening.screening_curves(tmp_path, "stokes", "random", "heldout", ALPHA)
    for repeat in range(3):
        discovery = parts(seed=repeat)[2]
        error = np.abs(discovery["dropout_mean"] - discovery["y"]).to_numpy()
        inside = [np.mean(error <= norm.ppf((1 + level) / 2) * 0.1) for level in screening.LEVELS[1:-1]]
        assert np.allclose(curves["calibration"]["Dropout"][repeat], [0.0, *inside, 1.0])
        sigma = np.sqrt(discovery["mve_var"].to_numpy())
        for position in (0, 25, 49):
            kept = sigma <= np.quantile(sigma, 1 - screening.CUTOFFS[position], method="nearest")
            assert curves["rmse"]["MVE"][repeat][position] == pytest.approx(np.sqrt(np.mean(error[kept] ** 2)))


def test_the_numbers_of_the_figure_have_the_mean_and_the_student_interval_of_the_repeats(tmp_path):
    write_store(tmp_path)
    screening.screening_figure(tmp_path, "stokes", "random", ALPHA)
    numbers = pd.read_csv(tmp_path / "figures" / "random" / "stokes.csv")
    per_repeat = np.array(
        [
            [np.mean(np.abs(parts(seed=r)[2]["dropout_mean"] - parts(seed=r)[2]["y"]).to_numpy() <= norm.ppf((1 + level) / 2) * 0.1) for level in screening.LEVELS[1:-1]]
            for r in range(3)
        ]
    )
    row = numbers[(numbers["panel"] == "B") & (numbers["label"] == "Dropout")].reset_index(drop=True).iloc[40]  # an inner level
    sample = per_repeat[:, 39]
    assert row["x"] == pytest.approx(screening.LEVELS[40])
    assert row["mean"] == pytest.approx(sample.mean())
    assert row["ci"] == pytest.approx(t.ppf(0.975, 2) * sample.std(ddof=1) / np.sqrt(3))


def test_the_figure_is_written_with_its_numbers_for_both_calibrations(tmp_path):
    write_store(tmp_path)
    for name in ("stokes", "stokes-validation"):
        files = screening.screening_figure(tmp_path, name, "random", ALPHA)
        assert {path.suffix for path in files} == {".pdf", ".png", ".svg", ".csv"} and all(path.exists() for path in files)
    numbers = pd.read_csv(tmp_path / "figures" / "random" / "stokes.csv")
    assert {"panel", "label", "x", "mean", "ci"} <= set(numbers) and set(numbers["panel"]) == {"A", "B", "C"}
    with pytest.raises(ValueError, match="no screening figure"):
        screening.screening_figure(tmp_path, "nope", "random", ALPHA)


def test_the_level_of_the_standard_deviation_is_that_of_the_analysis_settings(tmp_path):
    write_store(tmp_path)
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "analysis.yaml").write_text(f"sigma_alpha: {ALPHA}\n")
    assert screening.screening_figure(tmp_path, "stokes", "random")  # no level given: the one of the settings
    (tmp_path / "config" / "analysis.yaml").write_text("sigma_alpha: 0.3\n")  # no quantile models at that level
    with pytest.raises(ValueError, match="QR"):
        screening.screening_figure(tmp_path, "stokes", "random")


def test_a_figure_needs_two_repeats_to_have_confidence_intervals(tmp_path):
    write_store(tmp_path, repeats=1)
    with pytest.raises(ValueError, match="at least 2 repeats"):
        screening.screening_curves(tmp_path, "stokes", "random", "heldout", ALPHA)


def test_a_scheme_without_the_dataset_is_explained_and_not_a_key_error(tmp_path, capsys):
    write_store(tmp_path)
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "analysis.yaml").write_text(f"sigma_alpha: {ALPHA}\n")
    with pytest.raises(ValueError, match="--scheme random"):
        screening.screening_curves(tmp_path, "stokes", "cluster", "heldout", ALPHA)
    assert screening.screening_figures_all(tmp_path, ["stokes"], "cluster") is False
    assert "--scheme random" in capsys.readouterr().out


def test_the_inverted_quantile_pairs_of_the_discovery_molecules_are_counted(tmp_path):
    write_store(tmp_path)
    assert screening.inverted_bounds(tmp_path, "stokes", "random", ALPHA) == (36, 180)  # 12 of 60 in each of 3 repeats
    other = tmp_path / "without"
    write_store(other, inverted=False)
    assert screening.inverted_bounds(other, "stokes", "random", ALPHA) == (0, 180)


def test_the_command_draws_the_figures_and_says_why_it_cannot_in_a_scheme_without_the_data(tmp_path, capsys):
    write_store(tmp_path)
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "analysis.yaml").write_text(f"sigma_alpha: {ALPHA}\n")
    with pytest.raises(SystemExit) as drawn:
        cli.main(["--root", str(tmp_path), "--scheme", "random", "screening-figures", "stokes"])
    assert drawn.value.code == 0 and (tmp_path / "figures" / "random" / "stokes.pdf").exists()
    assert "36 of 180" in capsys.readouterr().out  # the inverted pairs are reported
    with pytest.raises(SystemExit) as refused:
        cli.main(["--root", str(tmp_path), "screening-figures"])  # the default scheme has no stokes
    assert refused.value.code == 1 and "--scheme random" in capsys.readouterr().out
