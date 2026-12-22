"""The systematic-noise tables of the manuscript (uqbench.scenario_tables)."""

import re

import pandas as pd
import pytest

from uqbench import scenario_tables
from uqbench.scenario_tables import COLUMNS, NOISE_TABLES, noise_values, update_noise_tables

SEQUENCE = ["Ensemble", "Dropout", "Evidential", "MVE", "QR", "CMVE", "CQR"]
METHODS = [("ensemble", "raw"), ("dropout", "raw"), ("evidential", "raw"), ("mve", "raw"), ("quantile", "raw"), ("mve", "conformal"), ("quantile", "conformal")]


def measures(scenarios=("noise20_nitrogen", "noise20_half")):
    """A table of group measures: the mean sigma of a method is 10 x its place + 1 (high noise) or + 0.5 (low noise)."""
    rows = []
    for scenario in scenarios:
        for place, (method, calibration) in enumerate(METHODS):
            for group, sigma in (("True", 10.0 * place + 1.0), ("False", 10.0 * place + 0.5)):
                rows.append({"scenario": scenario, "method": method, "calibration": calibration, "grouping": "noise", "group": group, "n": 10, "n_unusable_sigma": 0, "n_infinite_sigma": 0, "mean_sigma": sigma})
            rows.append({"scenario": scenario, "method": method, "calibration": calibration, "grouping": "nitrogen", "group": "True", "n": 10, "n_unusable_sigma": 0, "n_infinite_sigma": 0, "mean_sigma": -1.0})  # not the grouping of these tables
    return pd.DataFrame(rows)


def manuscript(extra=""):
    return rf"""Before.
\begin{{table}}[H]
\begin{{tabular}}{{cccccc}}
\toprule
 & CQR & Ensemble & Evidential & Dropout & MVE \\ \cline{{2-6}}
\begin{{tabular}}[c]{{@{{}}c@{{}}}}Nitrogen-containing \\ (High Noise)\end{{tabular}} & 20.02 & 1.07 & 34.04 & 7.99 & 21.01 \\
\begin{{tabular}}[c]{{@{{}}c@{{}}}}Nitrogen-free \\ (Low Noise)\end{{tabular}} & 2.06 & 0.88 & 2.18 & 10.71 & 2.19 \\ \bottomrule
\end{{tabular}}
\caption{{Mean predicted uncertainty (standard deviation, in kcal/mol) with a \begin{{tabular}} in the caption.}}\label{{tab:systematic_noise_violet}}
\end{{table}}

\begin{{table}}[H]
\begin{{tabular}}{{cccccc}}
\toprule
 & CQR & Ensemble & Evidential & Dropout & MVE \\ \cline{{2-6}}
\begin{{tabular}}[c]{{@{{}}c@{{}}}}Positive-Enthalpy \\ (High Noise)\end{{tabular}} & 20.01 & 1.16 & 31.52 & 9.30 & 19.98 \\
\begin{{tabular}}[c]{{@{{}}c@{{}}}}Negative-Enthalpy \\ (Low Noise)\end{{tabular}} & 2.65 & 1.09 & 2.55 & 10.84 & 2.32 \\ \bottomrule
\end{{tabular}}
\caption{{The other scenario.}}
\label{{tab:systematic_noise_orange}}
\end{{table}}
After.{extra}
"""


def test_the_columns_are_in_the_sequence_of_the_manuscript():
    assert [name for name, _, _ in COLUMNS] == SEQUENCE
    assert {label: scenario for label, (scenario, _) in NOISE_TABLES.items()} == {"tab:systematic_noise_violet": "noise20_nitrogen", "tab:systematic_noise_orange": "noise20_half"}


def test_each_row_is_the_mean_sigma_of_a_group_of_the_noise_grouping():
    values = noise_values(measures(), "noise20_nitrogen")
    assert values["True"] == ["1.00", "11.00", "21.00", "31.00", "41.00", "51.00", "61.00"]  # high noise: 10 x place + 1
    assert values["False"] == ["0.50", "10.50", "20.50", "30.50", "40.50", "50.50", "60.50"]  # two decimals


def test_a_table_is_written_with_the_columns_rows_and_values_and_the_rest_is_kept():
    text, notes = update_noise_tables(manuscript(), measures())
    assert r"\begin{tabular}{cccccccc}" in text and r"\cline{2-8}" in text
    assert " & Ensemble & Dropout & Evidential & MVE & QR & CMVE & CQR " + r"\\ \cline{2-8}" in text
    assert r"\begin{tabular}[c]{@{}c@{}}Nitrogen-containing \\ (High Noise)\end{tabular} & 1.00 & 11.00 & 21.00 & 31.00 & 41.00 & 51.00 & 61.00 \\" in text
    assert r"\begin{tabular}[c]{@{}c@{}}Nitrogen-free \\ (Low Noise)\end{tabular} & 0.50 & 10.50 & 20.50 & 30.50 & 40.50 & 50.50 & 60.50 \\ \bottomrule" in text
    assert r"\begin{tabular}[c]{@{}c@{}}Positive-Enthalpy \\ (High Noise)\end{tabular} & 1.00 & 11.00" in text
    assert r"\begin{tabular}[c]{@{}c@{}}Negative-Enthalpy \\ (Low Noise)\end{tabular} & 0.50 & 10.50" in text
    # Captions, labels and everything else are as they were, also a tabular environment named in a caption.
    assert r"\caption{Mean predicted uncertainty (standard deviation, in kcal/mol) with a \begin{tabular} in the caption.}\label{tab:systematic_noise_violet}" in text
    assert r"\caption{The other scenario.}" + "\n" + r"\label{tab:systematic_noise_orange}" in text
    assert text.startswith("Before.\n") and text.endswith("After.\n")
    assert len(notes) == 2 and all("updated" in note for note in notes)


def test_a_second_run_changes_nothing():
    once, _ = update_noise_tables(manuscript(), measures())
    twice, notes = update_noise_tables(once, measures())
    assert twice == once and all("no change" in note for note in notes)


def test_a_scenario_without_results_leaves_its_table_unchanged():
    text, notes = update_noise_tables(manuscript(), measures(("noise20_nitrogen",)))
    assert "Positive-Enthalpy \\\\ (High Noise)\\end{tabular} & 20.01 & 1.16 & 31.52 & 9.30 & 19.98" in text  # as it was
    assert any(note.startswith("tab:systematic_noise_orange: left unchanged") and "noise20_half" in note for note in notes)
    assert "& 1.00 & 11.00 & 21.00" in text  # the other table is updated


def test_an_unusable_sigma_is_reported():
    table = measures()
    table.loc[(table["scenario"] == "noise20_nitrogen") & (table["method"] == "mve") & (table["calibration"] == "raw") & (table["group"] == "True"), "n_unusable_sigma"] = 3
    _, notes = update_noise_tables(manuscript(), table)
    assert any("3 molecules" in note and "MVE" in note for note in notes)


def test_a_missing_table_or_group_is_an_error():
    with pytest.raises(ValueError, match="expected exactly one"):
        update_noise_tables("no tables here", measures())
    with pytest.raises(ValueError, match="no rows"):
        noise_values(measures().query("grouping != 'noise'"), "noise20_nitrogen")
    assert scenario_tables.NOISE_TABLES  # the configuration of the tables is part of the module


def test_the_command_shows_the_changes_and_writes_them_only_when_asked(tmp_path, capsys):
    (tmp_path / "results" / "controlled").mkdir(parents=True)
    measures().to_csv(tmp_path / "results" / "controlled" / "metrics_groups.csv", index=False)
    path = tmp_path / "main.tex"
    path.write_text(manuscript())
    assert scenario_tables.update_manuscript(tmp_path, path) is False
    assert path.read_text() == manuscript() and "Nothing written" in capsys.readouterr().out
    assert scenario_tables.update_manuscript(tmp_path, path, write=True) is False
    assert "& 1.00 & 11.00 & 21.00" in path.read_text() and f"Updated {path}" in capsys.readouterr().out
    assert scenario_tables.update_manuscript(tmp_path, path) is True
    assert "The tables are up to date." in capsys.readouterr().out


def test_the_command_asks_for_the_measures_first(tmp_path):
    path = tmp_path / "main.tex"
    path.write_text(manuscript())
    with pytest.raises(FileNotFoundError, match="scenario-metrics"):
        scenario_tables.update_manuscript(tmp_path, path)


def test_the_command_is_registered(capsys, tmp_path, monkeypatch):
    from uqbench.cli import main

    with pytest.raises(SystemExit) as help_asked:
        main(["scenario-tables", "--help"])
    assert help_asked.value.code == 0 and "--write" in capsys.readouterr().out
    (tmp_path / "results" / "controlled").mkdir(parents=True)
    measures().to_csv(tmp_path / "results" / "controlled" / "metrics_groups.csv", index=False)
    path = tmp_path / "main.tex"
    path.write_text(manuscript())
    monkeypatch.chdir(tmp_path)
    main(["--root", str(tmp_path), "scenario-tables", str(path), "--write"])
    assert "& 1.00 & 11.00 & 21.00" in path.read_text()


def test_a_raw_method_with_molecules_without_a_finite_standard_deviation_has_an_unbounded_mean():
    """The evidential variance is infinite for some molecules, so the mean is not a number; a conformalized interval that collapsed is left out of the mean instead."""
    table = measures()
    mark = (table["scenario"] == "noise20_nitrogen") & (table["group"] == "True") & (table["grouping"] == "noise")
    table.loc[mark & (table["method"] == "evidential") & (table["calibration"] == "raw"), ["n_unusable_sigma", "n_infinite_sigma"]] = 5
    table.loc[mark & (table["method"] == "quantile") & (table["calibration"] == "conformal"), ["n_unusable_sigma", "n_infinite_sigma"]] = 2
    table.loc[mark & (table["method"] == "quantile") & (table["calibration"] == "raw"), "n_unusable_sigma"] = 1  # an interval of no width: not infinite
    values = noise_values(table, "noise20_nitrogen")["True"]
    names = [name for name, _, _ in scenario_tables.COLUMNS]
    assert values[names.index("Evidential")] == r"$\infty$"
    assert all(re.fullmatch(r"-?\d+\.\d\d", value) for name, value in zip(names, values) if name != "Evidential")  # CQR and QR keep their means
    _, notes = update_noise_tables(manuscript(), table)
    assert any("Evidential" in note and "unbounded" in note for note in notes) and any("CQR" in note and "left out" in note for note in notes)


def test_a_table_of_measures_from_before_the_count_of_infinite_sigmas_is_refused_with_the_way_out(tmp_path):
    from uqbench.scenario_tables import update_manuscript

    root = tmp_path
    (root / "results" / "controlled").mkdir(parents=True)
    measures().drop(columns="n_infinite_sigma").to_csv(root / "results" / "controlled" / "metrics_groups.csv", index=False)
    manuscript = root / "main.tex"
    manuscript.write_text("text\n")
    with pytest.raises(ValueError, match="scenario-metrics"):
        update_manuscript(root, manuscript)
