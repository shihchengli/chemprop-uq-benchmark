import math

import numpy as np
import pandas as pd
import pytest
import scipy.stats
from test_metrics import predictions

from uqbench.metrics import conformalize, draws, quantile_bounds
from uqbench.procedures import PROCEDURES, conformal_shifts, evaluate_repeat, paired_differences, procedure_draws, procedure_values, summarize_procedures

ANALYSIS = {"sigma_alpha": 0.3173, "ence_bins": 50}


def validation_rows(n=400, seed=2):
    return predictions(n=n, seed=seed).assign(id=lambda table: "v" + table["id"], subset=2)


def test_draw_0_of_two_exchangeable_redraws_is_the_draw_of_the_benchmark():
    table = predictions()
    ours = list(procedure_draws(table, None, "exchangeable", 2, "d/repeat_0"))
    theirs = list(draws(table, "exchangeable", 1, "d/repeat_0"))
    assert [draw for draw, *_ in ours] == [0, 1]
    assert np.array_equal(ours[0][2], theirs[0][1]) and np.array_equal(ours[0][3], theirs[0][2])
    assert not np.array_equal(ours[0][2], ours[1][2])


def test_shift_has_two_draws_that_swap_the_subsets():
    ours = list(procedure_draws(predictions(), None, "shift", 2, "d/repeat_0"))
    assert len(ours) == 2 and np.array_equal(ours[0][2], ours[1][3])


def test_validation_calibrates_on_the_validation_rows_and_tests_on_all_held_back_rows():
    held_back, validation = predictions(seed=1), validation_rows()
    ((draw, table, calibration, test),) = list(procedure_draws(held_back, validation, "validation", 2, "d/repeat_0"))
    assert draw == 0 and len(table) == len(held_back) + len(validation)
    assert calibration.sum() == len(validation) and test.sum() == len(held_back) and not (calibration & test).any()
    assert not set(table.loc[calibration, "id"]) & set(table.loc[test, "id"])


def test_validation_without_validation_rows_is_refused():
    with pytest.raises(ValueError, match="validation"):
        list(procedure_draws(predictions(), None, "validation", 2, "d/repeat_0"))


def test_the_procedures_are_the_three_of_the_study():
    assert PROCEDURES == ("exchangeable", "shift", "validation")


def test_the_shift_is_the_one_that_conformalize_applies():
    table = predictions(alphas=(0.3173, 0.1))
    calibration = np.arange(len(table)) < 2000
    shifts = conformal_shifts(table, calibration, [0.3173, 0.1], 0.3173)
    lower, upper = quantile_bounds(table["quantile_0.1_lower"].to_numpy(), table["quantile_0.1_upper"].to_numpy())
    moved = conformalize(table["y"].to_numpy(), lower, upper, calibration, 0.1)
    assert shifts[("quantile", 0.1)] == pytest.approx(moved[1][0] - upper[0])  # both ends move by the same shift
    assert shifts[("quantile", 0.1)] == pytest.approx(lower[0] - moved[0][0])
    assert set(shifts) >= {(m, a) for m in ("ensemble", "dropout", "mve", "evidential", "quantile") for a in (0.3173, 0.1)}


def test_the_shift_is_infinite_when_the_calibration_set_is_too_small():
    table = predictions(n=40)
    calibration = np.arange(40) < 5
    assert conformal_shifts(table, calibration, [0.1], 0.3173)[("mve", 0.1)] == math.inf


def test_evaluating_a_repeat_gives_every_procedure_and_draw_with_relative_delta():
    sigma, interval = evaluate_repeat(predictions(seed=1).assign(target="t"), validation_rows().assign(target="t"), "d", 0, ANALYSIS, 2)
    assert set(interval["procedure"]) == set(PROCEDURES) == set(sigma["procedure"])
    assert sorted(interval.loc[interval.procedure == "exchangeable", "draw"].unique()) == [0, 1]
    conformal = interval[(interval.calibration == "conformal") & (interval.method == "quantile")]
    assert conformal["delta"].notna().all() and conformal["relative_delta"].notna().all()
    assert interval.loc[interval.calibration == "raw", "delta"].isna().all()
    assert (interval.loc[interval.procedure == "validation", "n_test"] == 4000).all()
    assert (interval.loc[interval.procedure == "validation", "n_calibration"] == 400).all()
    assert {"dataset", "target", "repeat", "procedure", "draw", "method", "calibration", "coverage"} <= set(interval)


def coverage_table(coverage_by_procedure, alpha=0.1):
    """The interval table of one dataset, target and method: a row per repeat and procedure, with the given coverages."""
    rows = [
        {"dataset": "a", "target": "t", "repeat": repeat, "procedure": procedure, "draw": 0, "method": "quantile",
         "calibration": "conformal", "alpha": alpha, "n_calibration": 5, "n_test": 9, "coverage": coverage,
         "mean_width": 1.0, "median_width": 1.0, "interval_score": 1.0, "delta": 1.0, "relative_delta": 1.0}
        for procedure, coverages in coverage_by_procedure.items()
        for repeat, coverage in enumerate(coverages)
    ]  # fmt: skip
    return pd.DataFrame(rows)


def test_draws_are_averaged_before_the_repeats_and_infinite_deltas_are_counted_not_averaged():
    interval = pd.DataFrame(
        {"dataset": "a", "target": "t", "repeat": [0, 0, 1, 1], "procedure": "shift", "draw": [0, 1, 0, 1],
         "method": "quantile", "calibration": "conformal", "alpha": 0.1, "n_calibration": 5, "n_test": 9,
         "coverage": [0.8, 0.9, 0.7, 0.9], "mean_width": 1.0, "median_width": 1.0, "interval_score": 1.0,
         "delta": [1.0, math.inf, 2.0, 4.0], "relative_delta": [1.0, math.inf, 2.0, 4.0]}
    )  # fmt: skip
    _, summary = summarize_procedures(pd.DataFrame(), interval)
    (row,) = summary.itertuples()
    assert row.repeats == 2 and row.coverage_mean == pytest.approx(0.825)
    assert row.delta_mean == pytest.approx(2.0)  # (1.0 + 3.0) / 2: the infinite delta of repeat 0 is left out
    assert row.n_infinite_delta == 1


def test_paired_differences_pair_by_repeat_and_use_the_t_interval():
    table = coverage_table({"exchangeable": [0.9] * 5, "validation": [0.8, 0.8, 0.8, 0.8, 0.9]})
    differences = paired_differences(pd.DataFrame(), table)
    (row,) = differences[(differences.reference == "exchangeable") & (differences.measure == "coverage")].itertuples()
    assert row.difference_mean == pytest.approx(-0.08) and row.n_repeats == 5
    assert row.difference_half_width == pytest.approx(scipy.stats.t.ppf(0.975, 4) * np.std([-0.1] * 4 + [0.0], ddof=1) / np.sqrt(5))


def test_paired_differences_skip_levels_that_only_one_procedure_has():
    table = pd.concat(
        [coverage_table({"exchangeable": [0.9] * 5, "validation": [0.8] * 5}, alpha=0.1), coverage_table({"validation": [0.8] * 5}, alpha=0.01)]
    )
    assert set(paired_differences(pd.DataFrame(), table)["alpha"].dropna()) == {0.1}


def test_a_single_repeat_has_no_interval_for_the_difference():
    table = coverage_table({"exchangeable": [0.9], "validation": [0.8]})
    differences = paired_differences(pd.DataFrame(), table)
    row = differences[(differences.reference == "exchangeable") & (differences.measure == "coverage")].iloc[0]
    assert row["n_repeats"] == 1 and np.isnan(row["difference_half_width"])


def repository(tmp_path, monkeypatch, validated=(0, 1), repeats=(0, 1)):
    """A repository with predictions of a dataset `example`: held-back molecules in every repeat, validation molecules in some."""
    from types import SimpleNamespace

    import yaml

    from uqbench import metrics, procedures, store

    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "analysis.yaml").write_text(yaml.safe_dump({"redraws": 1, "sigma_alpha": 0.3173, "ence_bins": 50}))
    (tmp_path / "config" / "procedures.yaml").write_text(yaml.safe_dump({"redraws": 2}))
    keys, entries = ["id", "subset", "target", "y"], []
    for repeat in repeats:
        for part, table in (("", predictions(n=400, seed=repeat).assign(target="y_name")),
                            ("validation", validation_rows(n=200, seed=10 + repeat).assign(target="y_name"))):  # fmt: skip
            if part and repeat not in validated:
                continue
            store.write_keys(tmp_path, "cluster", "example", repeat, table[keys], {}, part=part)
            models = list(dict.fromkeys(store.model_of_column(name) for name in table if name not in keys))
            for model in models:
                columns = table[[name for name in table if name not in keys and store.model_of_column(name) == model]]
                store.write_model(tmp_path, "cluster", "example", repeat, model, columns, {}, part=part)
            entries += [("example", repeat, store.part_name(part, model)) for model in models]
    store.write_manifest(tmp_path, "cluster", entries)
    configured = lambda root, datasets, repeats, scheme: [SimpleNamespace(model=model) for model in models]  # noqa: E731
    monkeypatch.setattr(metrics, "list_jobs", configured)
    monkeypatch.setattr(procedures, "list_jobs", configured)
    return tmp_path


FILES = (
    "results/cluster/calibration_procedures_sigma.csv",
    "results/cluster/calibration_procedures_interval.csv",
    "data/reports/cluster/calibration_procedures_sigma_summary.csv",
    "data/reports/cluster/calibration_procedures_interval_summary.csv",
    "data/reports/cluster/calibration_procedures_differences.csv",
)


def test_the_command_writes_the_tables_the_summaries_and_the_differences(tmp_path, monkeypatch):
    from uqbench.procedures import calibration_procedures

    root = repository(tmp_path, monkeypatch)
    assert calibration_procedures(root, ["example"], workers=1)
    assert all((root / name).exists() for name in FILES)
    interval = pd.read_csv(root / FILES[1])
    assert set(interval["procedure"]) == set(PROCEDURES) and set(interval["repeat"]) == {0, 1}
    assert sorted(interval.loc[interval.procedure == "exchangeable", "draw"].unique()) == [0, 1]
    differences = pd.read_csv(root / FILES[4])
    assert set(differences["reference"]) == {"exchangeable", "shift"} and (differences["n_repeats"] == 2).all()


def test_a_repeat_without_validation_predictions_stops_the_command_before_anything_is_written(tmp_path, monkeypatch, capsys):
    from uqbench.procedures import calibration_procedures

    root = repository(tmp_path, monkeypatch, validated=(0,))
    assert not calibration_procedures(root, ["example"], workers=1)
    output = capsys.readouterr().out
    assert "example repeat 1" in output and "--part validation" in output
    assert not any((root / name).exists() for name in FILES)


def test_a_second_run_leaves_the_files_as_they_are(tmp_path, monkeypatch):
    from uqbench.procedures import calibration_procedures

    root = repository(tmp_path, monkeypatch)
    calibration_procedures(root, ["example"], workers=1)
    before = {name: (root / name).read_bytes() for name in FILES}
    calibration_procedures(root, ["example"], workers=1)
    assert {name: (root / name).read_bytes() for name in FILES} == before
    assert not list(root.rglob("*.part"))


def test_the_command_line_runs_the_study_of_the_scheme(tmp_path, monkeypatch):
    from uqbench import cli, procedures

    calls = []
    monkeypatch.setattr(procedures, "calibration_procedures", lambda root, datasets, workers, scheme: calls.append((root, datasets, workers, scheme)) or True)
    with pytest.raises(SystemExit) as stop:
        cli.main(["--root", str(tmp_path), "--scheme", "cluster", "calibration-procedures", "delaney", "--workers", "3"])
    assert stop.value.code == 0 and calls == [(tmp_path, ["delaney"], 3, "cluster")]


def figure_table():
    """The interval rows of the two calibrated methods at the level of one standard deviation, for two datasets."""
    rows = []
    for dataset, shift in (("a", 0.0), ("b", 0.1)):
        for method in ("quantile", "mve"):
            for procedure in PROCEDURES:
                for repeat in range(5):
                    coverage = 0.6827 - (0.02 * repeat if procedure == "validation" and dataset == "a" and method == "quantile" else 0.0) - shift
                    delta = math.inf if (procedure == "validation" and dataset == "b" and repeat == 0) else 1.0 + repeat
                    rows.append({"dataset": dataset, "target": "t", "repeat": repeat, "procedure": procedure, "draw": 0, "method": method,
                                 "calibration": "conformal", "alpha": 0.3173, "n_calibration": 5, "n_test": 9, "coverage": coverage,
                                 "mean_width": 1.0, "median_width": 1.0, "interval_score": 1.0, "delta": delta, "relative_delta": delta})  # fmt: skip
    rows += [{**rows[0], "calibration": "raw", "coverage": 0.1}, {**rows[0], "alpha": 0.1, "coverage": 0.2}]  # not the ones of the figure
    return pd.DataFrame(rows)


def test_the_numbers_of_the_figure_are_the_means_and_t_intervals_over_the_repeats():
    values = procedure_values(figure_table(), 0.3173)
    row = values[(values.dataset == "a") & (values.method == "CQR") & (values.procedure == "validation") & (values.measure == "coverage_error")].iloc[0]
    errors = np.array([-0.02 * repeat for repeat in range(5)])
    assert row["mean"] == pytest.approx(errors.mean())
    assert row["half_width"] == pytest.approx(scipy.stats.t.ppf(0.975, 4) * errors.std(ddof=1) / np.sqrt(5))
    assert set(values["method"]) == {"CQR", "CMVE"} and set(values["dataset"]) == {"a", "b", "Mean"}


def test_the_mean_row_averages_the_datasets_in_each_repeat_and_leaves_out_infinite_shifts():
    values = procedure_values(figure_table(), 0.3173)
    mean = values[(values.dataset == "Mean") & (values.method == "CMVE") & (values.procedure == "exchangeable") & (values.measure == "coverage_error")].iloc[0]
    assert mean["mean"] == pytest.approx(-0.05)  # (0 + 0.1) / 2 below the nominal level in every repeat
    assert mean["half_width"] == pytest.approx(0.0, abs=1e-12)
    delta = values[(values.dataset == "b") & (values.method == "CQR") & (values.procedure == "validation") & (values.measure == "relative_delta")].iloc[0]
    assert delta["mean"] == pytest.approx(np.mean([2, 3, 4, 5]))  # the infinite shift of repeat 0 is left out
    assert delta["n_repeats"] == 4


def test_the_figure_is_drawn_from_the_files_of_the_command(tmp_path, monkeypatch):
    from uqbench.procedures import calibration_procedures, procedures_figure

    root = repository(tmp_path, monkeypatch)
    assert calibration_procedures(root, ["example"], workers=1)
    files = procedures_figure(root, "cluster")
    assert [file.suffix for file in files] == [".pdf", ".png", ".svg", ".csv"] and all(file.exists() for file in files)
    assert set(pd.read_csv(files[3])["dataset"]) == {"example", "Mean"}


def test_the_command_line_draws_the_figure(tmp_path, monkeypatch, capsys):
    from uqbench import cli, procedures

    monkeypatch.setattr(procedures, "procedures_figure", lambda root, scheme: [tmp_path / f"{scheme}.pdf"])
    cli.main(["--root", str(tmp_path), "--scheme", "cluster", "calibration-procedures-figure"])
    assert str(tmp_path / "cluster.pdf") in capsys.readouterr().out
