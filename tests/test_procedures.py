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


def test_validation_calibrates_on_the_validation_rows_and_tests_on_each_held_back_subset_in_turn():
    held_back, validation = predictions(seed=1), validation_rows()
    ours = list(procedure_draws(held_back, validation, "validation", 2, "d/repeat_0"))
    assert [draw for draw, *_ in ours] == [0, 1]
    for (draw, table, calibration, test), subset in zip(ours, sorted(held_back["subset"].unique())):
        assert len(table) == len(held_back) + len(validation)
        assert calibration.sum() == len(validation) and not (calibration & test).any()
        assert test.sum() == (held_back["subset"] == subset).sum() and (table.loc[test, "subset"] == subset).all()
        assert not set(table.loc[calibration, "id"]) & set(table.loc[test, "id"])
    assert not (ours[0][3] & ours[1][3]).any() and (ours[0][3] | ours[1][3]).sum() == len(held_back)


def test_validation_needs_the_two_held_back_subsets():
    with pytest.raises(ValueError, match="two held-back subsets"):
        list(procedure_draws(predictions().assign(subset=0), validation_rows(), "validation", 2, "d/repeat_0"))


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
    assert (interval.loc[interval.procedure == "validation", "n_test"] == 2000).all()
    assert sorted(interval.loc[interval.procedure == "validation", "draw"].unique()) == [0, 1]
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
    (tmp_path / "config" / "procedures.yaml").write_text(yaml.safe_dump({"redraws": 2, "figure_alphas": [0.1]}))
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
    monkeypatch.setattr(procedures, "differences_figure", lambda root, scheme: [tmp_path / f"{scheme}_differences.pdf"])
    cli.main(["--root", str(tmp_path), "--scheme", "cluster", "calibration-procedures-figure"])
    output = capsys.readouterr().out
    assert str(tmp_path / "cluster.pdf") in output and str(tmp_path / "cluster_differences.pdf") in output


def test_a_zero_raw_width_gives_an_infinite_relative_shift_instead_of_stopping_the_study():
    table = predictions(seed=1).assign(target="t")
    for column in [name for name in table if name.startswith("quantile_") and name.endswith("_upper")]:
        table[column] = table[column.replace("_upper", "_lower")]  # collapsed intervals: the raw median width is zero
    _, interval = evaluate_repeat(table, validation_rows().assign(target="t"), "d", 0, ANALYSIS, 2)
    collapsed = interval[(interval.method == "quantile") & (interval.calibration == "conformal")]
    assert (collapsed["relative_delta"] == math.inf).all() and collapsed["delta"].notna().all()


def test_the_shift_rows_and_draw_0_of_the_exchangeable_rows_are_those_of_the_benchmark():
    from uqbench.metrics import evaluate_draw, quantile_levels

    table = predictions(seed=1).assign(target="t")
    sigma, interval = evaluate_repeat(table, validation_rows().assign(target="t"), "d", 0, ANALYSIS, 2)
    expected_sigma, expected_interval = [], []
    for protocol in ("exchangeable", "shift"):
        for draw, calibration, test in draws(table, protocol, 1, "d/repeat_0"):
            label = {"dataset": "d", "target": "t", "repeat": 0, "procedure": protocol, "draw": draw}
            new = evaluate_draw(table, calibration, test, quantile_levels(table), ANALYSIS["sigma_alpha"], ANALYSIS["ence_bins"])
            expected_sigma += [label | row for row in new[0]]
            expected_interval += [label | row for row in new[1]]
    for ours, expected in ((sigma, expected_sigma), (interval, expected_interval)):
        ours = ours[ours["procedure"].isin(["exchangeable", "shift"]) & ((ours["procedure"] == "shift") | (ours["draw"] == 0))]
        expected = pd.DataFrame(expected)
        pd.testing.assert_frame_equal(ours[expected.columns].reset_index(drop=True), expected.reset_index(drop=True))


def test_a_name_that_is_not_in_the_manifest_stops_the_command_before_anything_is_written(tmp_path, monkeypatch, capsys):
    from uqbench.procedures import calibration_procedures

    root = repository(tmp_path, monkeypatch)
    assert not calibration_procedures(root, ["example", "exmaple"], workers=1)
    assert "exmaple" in capsys.readouterr().out and not any((root / name).exists() for name in FILES)


def test_running_some_datasets_keeps_the_rows_of_the_others(tmp_path, monkeypatch):
    from uqbench.procedures import calibration_procedures

    root = repository(tmp_path, monkeypatch)
    calibration_procedures(root, ["example"], workers=1)
    for name in FILES[:2]:  # pretend that another dataset was run before
        table = pd.read_csv(root / name)
        pd.concat([table, table.assign(dataset="other")]).to_csv(root / name, index=False, float_format="%.8g", lineterminator="\n")
    calibration_procedures(root, ["example"], workers=1)
    interval = pd.read_csv(root / FILES[1])
    assert set(interval["dataset"]) == {"example", "other"} and (interval["dataset"] == "other").sum() == (interval["dataset"] == "example").sum()
    assert set(pd.read_csv(root / FILES[3])["dataset"]) == {"example", "other"}


def test_the_differences_of_the_figure_are_paired_by_repeat_with_the_t_interval():
    from uqbench.procedures import difference_values

    values = difference_values(figure_table(), 0.3173)
    row = values[(values.dataset == "a") & (values.method == "CQR") & (values.comparison == "validation - exchangeable")].iloc[0]
    differences = np.array([-0.02 * repeat for repeat in range(5)])
    assert row["mean"] == pytest.approx(differences.mean())
    assert row["half_width"] == pytest.approx(scipy.stats.t.ppf(0.975, 4) * differences.std(ddof=1) / np.sqrt(5))
    assert row["n_repeats"] == 5
    flat = values[(values.dataset == "b") & (values.method == "CMVE") & (values.comparison == "shift - exchangeable")].iloc[0]
    assert flat["mean"] == pytest.approx(0.0, abs=1e-12) and flat["half_width"] == pytest.approx(0.0, abs=1e-12)
    mean = values[(values.dataset == "Mean") & (values.method == "CQR") & (values.comparison == "validation - exchangeable")].iloc[0]
    assert mean["mean"] == pytest.approx(differences.mean() / 2)  # the other dataset does not differ
    assert set(values["comparison"]) == {"shift - exchangeable", "validation - exchangeable"}


def levelled_table():
    """Conformal coverage of CQR and CMVE at two levels in datasets a and c, and at one level only in dataset b."""
    rows = []
    for dataset, levels, sign in (("a", (0.3173, 0.1), -1), ("b", (0.3173,), -1), ("c", (0.3173, 0.1), +1)):
        for alpha in levels:
            for method, drift in (("quantile", 0.01), ("mve", -0.01)):
                for procedure in PROCEDURES:
                    for repeat in range(5):
                        offset = {"exchangeable": 0.0, "shift": drift, "validation": drift + sign * 0.02 * (1 + repeat)}[procedure]
                        rows.append({"dataset": dataset, "target": "t", "repeat": repeat, "procedure": procedure, "draw": 0, "method": method,
                                     "calibration": "conformal", "alpha": alpha, "coverage": 1 - alpha + offset})  # fmt: skip
    return pd.DataFrame(rows)


def test_the_levels_of_the_figure_use_only_the_datasets_that_have_every_level():
    from uqbench.procedures import level_differences

    values = level_differences(levelled_table(), [0.3173, 0.1])
    assert set(values["dataset"]) == {"a", "c", "Mean"} and set(values["level"]) == {0.3173, 0.1}
    assert set(values["comparison"]) == {"shift - exchangeable", "validation - exchangeable"} and set(values["method"]) == {"CQR", "CMVE"}
    mean = values[(values.dataset == "Mean") & (values.level == 0.1) & (values.method == "CQR") & (values.comparison == "validation - exchangeable")].iloc[0]
    assert mean["mean"] == pytest.approx(0.01) and mean["n_repeats"] == 5  # the datasets a and c cancel except for the 0.01 of CQR under shift


def test_the_mean_rows_count_the_datasets_with_a_negative_and_a_positive_difference():
    from uqbench.procedures import level_differences

    values = level_differences(levelled_table(), [0.3173, 0.1])
    mean = values[values.dataset == "Mean"].set_index(["level", "method", "comparison"])
    assert mean.loc[(0.3173, "CQR", "validation - exchangeable"), ["negative", "positive"]].tolist() == [1, 1]   # a below zero, c above
    assert mean.loc[(0.3173, "CQR", "shift - exchangeable"), ["negative", "positive"]].tolist() == [0, 2]  # +0.01 in both
    assert mean.loc[(0.3173, "CMVE", "shift - exchangeable"), ["negative", "positive"]].tolist() == [2, 0]  # -0.01 in both
    assert values[values.dataset != "Mean"]["negative"].isna().all()


def test_a_level_that_no_dataset_has_is_refused():
    from uqbench.procedures import level_differences

    with pytest.raises(ValueError, match="every level"):
        level_differences(levelled_table(), [0.3173, 0.01])


def test_the_figure_of_the_differences_is_drawn_from_the_files_of_the_command(tmp_path, monkeypatch):
    from uqbench.procedures import calibration_procedures, differences_figure

    root = repository(tmp_path, monkeypatch)
    assert calibration_procedures(root, ["example"], workers=1)
    files = differences_figure(root, "cluster")
    assert [file.name for file in files] == [f"calibration_procedure_differences.{suffix}" for suffix in ("pdf", "png", "svg", "csv")]
    assert all(file.exists() for file in files)
    numbers = pd.read_csv(files[3])
    assert set(numbers["dataset"]) == {"example", "Mean"} and set(numbers["level"].round(4)) == {0.3173, 0.1}


def test_the_figure_of_the_differences_keeps_its_explicit_layout_through_every_save(tmp_path, monkeypatch):
    """No layout engine takes over after the PDF is written (the style asks for a constrained layout that would move the axes)."""
    import io

    from uqbench import figures
    from uqbench.procedures import calibration_procedures, differences_figure

    root = repository(tmp_path, monkeypatch)
    assert calibration_procedures(root, ["example"], workers=1)
    engines, save = [], figures.save

    def save_twice(fig, *arguments):
        fig.savefig(io.BytesIO(), format="pdf")
        engines.append(fig.get_layout_engine())
        return save(fig, *arguments)

    monkeypatch.setattr(figures, "save", save_twice)
    differences_figure(root, "cluster")
    assert engines == [None]


def test_the_legend_of_the_differences_names_the_procedure_and_the_method_only(tmp_path, monkeypatch):
    """The baseline of each difference is explained in the caption, not in the legend."""
    from uqbench import figures
    from uqbench.procedures import calibration_procedures, differences_figure

    root = repository(tmp_path, monkeypatch)
    assert calibration_procedures(root, ["example"], workers=1)
    labels, save = [], figures.save

    def capture(fig, *arguments):
        labels.extend(text.get_text() for text in fig.legends[0].get_texts())
        return save(fig, *arguments)

    monkeypatch.setattr(figures, "save", capture)
    differences_figure(root, "cluster")
    assert labels == ["Shift, CQR", "Shift, CMVE", "Validation, CQR", "Validation, CMVE"]
