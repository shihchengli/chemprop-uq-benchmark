"""Tests of the uncertainty-guided virtual screening of the antibiotic section."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm, t

from uqbench import clean, cli, screening, store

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


def parts(n_held=50, n_first=15, n_validation=20, n_discovery=60, seed=0, inverted=True, levels=(ALPHA,)):
    """Held-back (subsets 4 and 5, of ``n_first`` and the other molecules), validation (subset 6) and discovery
    (subset -1) predictions of one repeat. With ``inverted``, every fifth quantile pair has the lower bound above the
    upper one, as the quantile models of Chemprop give at times. The quantile models have the ``levels`` (alpha), the
    interval of each wider than that of ALPHA in proportion to the normal quantile."""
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
                **{f"quantile_{a}_lower": truth - sign * half * norm.ppf(1 - a / 2) / Z for a in levels},
                **{f"quantile_{a}_upper": truth + sign * half * norm.ppf(1 - a / 2) / Z for a in levels},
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


def write_store(root, repeats=3, inverted=True, models=None, levels=(ALPHA,)):
    """A store of repeats of a dataset with the three parts of the predictions."""
    entries = []
    for repeat in range(repeats):
        held, validation, discovery = parts(seed=repeat, inverted=inverted, levels=levels)
        names = models or ["ensemble_0", "ensemble_1", "ensemble_2", "dropout", "mve", "evidential", *[f"quantile_{a}" for a in levels]]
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
        assert set(curves) == {"rmse", "calibration", "hit_rate", "baseline", "levels"}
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


def test_molecules_with_the_same_parent_compound_are_found_whatever_their_salt_or_stereoisomer():
    training = ["CC(=O)Oc1ccccc1C(=O)O", "C[C@H](N)C(=O)O", "CCCCCCN.Cl", "CCCCCCCCN"]
    found = screening.shares_parent(training, ["CCCCCCCCN.Cl", "C[C@@H](N)C(=O)O", "CCCCO.Cl", "CCO", "C[C@H](N)C(=O)O", "CC(=O)Oc1ccccc1C(=O)O.[Na+]"])
    # a salt of a training molecule, its other stereoisomer, a molecule that only shares the counterion, an unrelated one, the same molecule, and a sodium adduct
    assert found.tolist() == [True, True, False, False, True, True]


def test_the_parent_of_a_molecule_is_its_largest_fragment():
    assert screening.shares_parent(["CCCCCCN.Cl"], ["CCCCCCN", "Cl"]).tolist() == [True, False]


def test_the_curves_leave_out_the_discovery_molecules_that_are_not_kept(tmp_path):
    write_store(tmp_path)
    keep = np.arange(60) % 12 != 0  # 55 of the 60 molecules
    curves = screening.screening_curves(tmp_path, "stokes", "random", "heldout", ALPHA, keep=keep)
    everything = screening.screening_curves(tmp_path, "stokes", "random", "heldout", ALPHA)
    for repeat in range(3):
        discovery = parts(seed=repeat)[2][keep]
        error = np.abs(discovery["dropout_mean"] - discovery["y"]).to_numpy()
        inside = [np.mean(error <= norm.ppf((1 + level) / 2) * 0.1) for level in screening.LEVELS[1:-1]]
        assert np.allclose(curves["calibration"]["Dropout"][repeat], [0.0, *inside, 1.0])
        assert curves["rmse"]["MVE"][repeat][0] == pytest.approx(np.sqrt(np.mean(error**2)))  # nothing is left out at 0
        chosen = np.argsort(discovery["dropout_mean"].to_numpy(), kind="stable")[:50]
        assert curves["baseline"]["Dropout"][repeat] == pytest.approx(np.mean(discovery["y"].to_numpy()[chosen] < 0.2))
    assert not np.allclose(curves["rmse"]["MVE"], everything["rmse"]["MVE"])


def test_a_mask_of_the_wrong_length_is_refused(tmp_path):
    write_store(tmp_path)
    with pytest.raises(ValueError, match="60 discovery molecules"):
        screening.screening_curves(tmp_path, "stokes", "random", "heldout", ALPHA, keep=np.ones(59, bool))


def test_the_smiles_of_a_dataset_are_read_from_its_source_by_the_id_of_the_canonical_smiles(tmp_path):
    (tmp_path / "config").mkdir()
    (tmp_path / "data" / "external").mkdir(parents=True)
    (tmp_path / "config" / "datasets.yaml").write_text(
        "sources:\n  a: {path: data/external/a.csv}\ndatasets:\n  stokes: {source: a, smiles: SMILES, targets: {od600: Mean_Inhibition}}\n"
    )
    pd.DataFrame({"SMILES": ["OCC", "not a molecule", "CCN"], "Mean_Inhibition": [1, 2, 3]}).to_csv(tmp_path / "data" / "external" / "a.csv", index=False)
    found = screening.smiles_by_id(tmp_path, "stokes")
    assert sorted(found.values()) == ["CCN", "CCO"]  # RDKit's canonical form; the row that is no molecule is left out
    assert all(identifier == clean.molecule_id(smiles) for identifier, smiles in found.items())


def write_relatives(tmp_path, monkeypatch):
    """A store whose discovery molecule 3 is a salt of held-back molecule 3 and whose molecule 7 is validation molecule 0."""
    write_store(tmp_path)
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "datasets.yaml").write_text("sources: {}\ndatasets:\n  stokes: {discovery: stokes_discovery}\n")
    training = {f"held_{i}": "C" * (i + 2) + "O" for i in range(50)} | {f"validation_{i}": "C" * (i + 2) + "N" for i in range(20)}
    discovery = {f"discovery_{i}": "C" * (i + 2) + "S" for i in range(60)} | {"discovery_3": "CCCCCO.Cl", "discovery_7": "CC" + "N"}
    monkeypatch.setattr(screening, "smiles_by_id", lambda root, dataset: {"stokes": training, "stokes_discovery": discovery}[dataset])


def test_the_discovery_molecules_without_a_relative_among_the_training_molecules_are_found(tmp_path, monkeypatch):
    write_relatives(tmp_path, monkeypatch)
    keep = screening.unrelated_discovery(tmp_path, "stokes", "random")
    assert keep.shape == (60,) and np.flatnonzero(~keep).tolist() == [3, 7]


def test_the_figure_of_the_unrelated_molecules_is_written_with_numbers_that_leave_the_relatives_out(tmp_path, monkeypatch):
    write_relatives(tmp_path, monkeypatch)
    files = screening.screening_figure(tmp_path, "stokes-unrelated", "random", ALPHA)
    assert {path.suffix for path in files} == {".pdf", ".png", ".svg", ".csv"}
    screening.screening_figure(tmp_path, "stokes", "random", ALPHA)
    unrelated = pd.read_csv(tmp_path / "figures" / "random" / "stokes-unrelated.csv")
    everything = pd.read_csv(tmp_path / "figures" / "random" / "stokes.csv")
    keep = screening.unrelated_discovery(tmp_path, "stokes", "random")
    expected = screening.numbers_of(screening.screening_curves(tmp_path, "stokes", "random", "heldout", ALPHA, keep=keep))
    assert np.allclose(unrelated["mean"].to_numpy(float), expected["mean"].to_numpy(float), equal_nan=True)
    assert not np.allclose(unrelated["mean"].to_numpy(float), everything["mean"].to_numpy(float), equal_nan=True)


def coverage_by_hand(held, validation, discovery, calibration, alpha, keep=None):
    """The coverage of the discovery molecules by the sorted quantile interval, and by the same interval moved by the
    conformal quantile of the scores of the calibration molecules (the ceil((n + 1)(1 - alpha))-th smallest)."""

    def interval(frame):
        lower, upper = frame[f"quantile_{alpha}_lower"].to_numpy(), frame[f"quantile_{alpha}_upper"].to_numpy()
        return np.minimum(lower, upper), np.maximum(lower, upper), frame["y"].to_numpy()

    rows = held[held["subset"] == held["subset"].min()] if calibration == "heldout" else validation
    lower, upper, y = interval(rows)
    scores = np.sort(np.maximum(lower - y, y - upper))
    rank = int(np.ceil((len(scores) + 1) * (1 - alpha)))
    shift = np.inf if rank > len(scores) else scores[rank - 1]
    lower, upper, y = interval(discovery)
    keep = np.ones(len(y), bool) if keep is None else keep
    inside = lambda low, up: float(np.mean(((y >= low) & (y <= up))[keep]))
    return inside(lower, upper), inside(lower - shift, upper + shift)


LEVELS_TRAINED = (0.01, 0.6, ALPHA)  # the first needs more calibration molecules than the first held-back subset has


@pytest.mark.parametrize("calibration", screening.CALIBRATIONS)
def test_the_quantile_methods_are_drawn_at_their_trained_levels_with_the_coverage_of_their_own_intervals(tmp_path, calibration):
    write_store(tmp_path, levels=LEVELS_TRAINED)
    curves = screening.screening_curves(tmp_path, "stokes", "random", calibration, ALPHA)
    assert np.allclose(curves["levels"], [1 - a for a in sorted(LEVELS_TRAINED, reverse=True)])  # nominal coverage, rising
    assert curves["calibration"]["QR"].shape == curves["calibration"]["CQR"].shape == (3, 3)
    for repeat in range(3):
        held, validation, discovery = parts(seed=repeat, levels=LEVELS_TRAINED)
        for position, alpha in enumerate(sorted(LEVELS_TRAINED, reverse=True)):
            raw, conformal = coverage_by_hand(held, validation, discovery, calibration, alpha)
            assert curves["calibration"]["QR"][repeat][position] == pytest.approx(raw)
            assert curves["calibration"]["CQR"][repeat][position] == pytest.approx(conformal)
    assert curves["calibration"]["CQR"][:, 2].tolist() == [1.0, 1.0, 1.0]  # 99%: too few molecules to calibrate, so the interval is infinite


def test_the_other_methods_keep_the_curve_of_the_normal_interval_at_every_level(tmp_path):
    write_store(tmp_path, levels=LEVELS_TRAINED)
    curves = screening.screening_curves(tmp_path, "stokes", "random", "heldout", ALPHA)
    assert curves["calibration"]["MVE"].shape == (3, len(screening.LEVELS)) and curves["calibration"]["Dropout"].shape == (3, len(screening.LEVELS))


def test_the_coverage_at_the_trained_levels_leaves_out_the_discovery_molecules_that_are_not_kept(tmp_path):
    write_store(tmp_path, levels=LEVELS_TRAINED)
    keep = np.arange(60) % 3 != 0
    curves = screening.screening_curves(tmp_path, "stokes", "random", "heldout", ALPHA, keep=keep)
    for repeat in range(3):
        held, validation, discovery = parts(seed=repeat, levels=LEVELS_TRAINED)
        raw, conformal = coverage_by_hand(held, validation, discovery, "heldout", 0.6, keep)
        assert curves["calibration"]["QR"][repeat][0] == pytest.approx(raw) and curves["calibration"]["CQR"][repeat][0] == pytest.approx(conformal)  # the first is alpha 0.6


def test_the_numbers_of_the_calibration_panel_have_a_row_for_each_trained_level_of_the_quantile_methods(tmp_path):
    write_store(tmp_path, levels=LEVELS_TRAINED)
    screening.screening_figure(tmp_path, "stokes", "random", ALPHA)
    numbers = pd.read_csv(tmp_path / "figures" / "random" / "stokes.csv")
    panel = numbers[numbers["panel"] == "B"]
    for label in ("QR", "CQR"):
        rows = panel[panel["label"] == label]
        assert rows["x"].tolist() == pytest.approx([1 - a for a in sorted(LEVELS_TRAINED, reverse=True)])
    assert len(panel[panel["label"] == "MVE"]) == len(screening.LEVELS)


def test_uncalibrated_methods_are_dashed_with_open_markers_and_calibrated_ones_solid_with_filled_markers_and_the_diagonal_is_black(tmp_path, monkeypatch):
    from matplotlib.colors import to_hex

    write_store(tmp_path, levels=LEVELS_TRAINED)
    saved = []
    monkeypatch.setattr(screening, "save", lambda fig, root, name, numbers, scheme: saved.append(fig) or [])
    screening.screening_figure(tmp_path, "stokes", "random", ALPHA)
    (fig,) = saved
    assert [text.get_text() for text in fig.legends[0].get_texts()][:-1] == list(screening.LABELS)  # the sequence of the manuscript
    for ax in fig.axes[:2]:  # the confidence curves and the calibration curves have a line per method
        styles = {line.get_label(): line.get_linestyle() for line in ax.lines if line.get_label() in screening.LABELS}
        assert all(style == ("-" if label in ("CMVE", "CQR") else "--") for label, style in styles.items())
    (diagonal,) = [line for line in fig.axes[1].lines if list(line.get_xdata()) == [0, 1] and list(line.get_ydata()) == [0, 1]]
    assert diagonal.get_color() == "black" and diagonal.get_linestyle() == ":"
    markers = {container.get_label(): container.lines[0] for container in fig.axes[1].containers}
    assert set(markers) == {"QR", "CQR"}
    assert to_hex(markers["QR"].get_markerfacecolor()) == "#ffffff"  # uncalibrated: open
    assert markers["CQR"].get_markerfacecolor() == markers["CQR"].get_markeredgecolor()  # calibrated: filled
    assert markers["QR"].get_linestyle() == "--" and markers["CQR"].get_linestyle() == "-"
