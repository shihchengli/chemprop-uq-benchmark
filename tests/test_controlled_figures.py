import numpy as np
import pandas as pd
import pytest

from uqbench.controlled_figures import CONTROLLED_FIGURES, MIN_BIN, bin_series, draw_controlled, label_of, noise_values

LABELS = [("ensemble", "raw"), ("dropout", "raw"), ("mve", "raw"), ("mve", "conformal"), ("evidential", "raw"), ("quantile", "raw"), ("quantile", "conformal")]


def metrics(scenarios: dict[str, str]) -> pd.DataFrame:
    """A table of measures: noise groups for the 'noise' scenarios, bins inside and outside the domain for the others."""
    rows = []
    for scenario, kind in scenarios.items():
        for method, calibration in LABELS:
            base = {"scenario": scenario, "method": method, "calibration": calibration, "n_calibration": 100, "n_unusable_sigma": 0,
                    "rmse": 0.2, "rms_sigma": 0.3, "coverage": 0.68, "delta_coverage": 0.0, "delta": np.nan}  # fmt: skip
            if kind == "noise":
                for group, sigma in (("True", 20.0), ("False", 2.0)):
                    rows.append(base | {"grouping": "noise", "group": group, "n": 500, "mae": sigma, "mean_sigma": sigma * 0.9})
            else:
                for domain in (True, False):
                    for centre, n in ((-360, 500), (-330, 80), (-300, 10)):
                        rows.append(base | {"grouping": "domain_bin", "group": f"{domain}|{centre}", "n": n, "mae": 0.1 * (not domain) + 0.05, "mean_sigma": 0.08})
    return pd.DataFrame(rows)


@pytest.fixture
def root(tmp_path):
    scenarios = {name: "noise" for name in ("noise20_nitrogen", "noise20_half")}
    scenarios |= {name: "bins" for name in ("heavy_atoms_h298", "values_split_h298", "nitrogen_free_h298", "qm9_noise5", "qm9_noise5_nitrogen")}
    table = metrics(scenarios)
    (tmp_path / "results" / "controlled").mkdir(parents=True)
    table.to_csv(tmp_path / "results" / "controlled" / "metrics_groups.csv", index=False)
    return tmp_path


def test_methods_are_named_as_in_the_manuscript():
    assert [label_of(*pair) for pair in LABELS] == ["Ensemble", "Dropout", "MVE", "CMVE", "Evidential", "QR", "CQR"]


def test_the_noise_values_are_the_mean_standard_deviation_of_each_group_and_method(root):
    table = pd.read_csv(root / "results" / "controlled" / "metrics_groups.csv")
    values = noise_values(table, "noise20_nitrogen")
    assert set(values["method"]) == {"Ensemble", "Dropout", "MVE", "CMVE", "Evidential", "QR", "CQR"}
    high = values[(values["method"] == "CQR") & (values["group"] == "high")]
    assert high["mean_sigma"].iloc[0] == pytest.approx(18.0)


def test_bins_with_few_molecules_are_left_out_of_the_curves(root):
    table = pd.read_csv(root / "results" / "controlled" / "metrics_groups.csv")
    series = bin_series(table, "heavy_atoms_h298")
    assert MIN_BIN > 10 and set(series["centre"]) == {-360, -330}
    assert set(series["domain"]) == {True, False}


@pytest.mark.parametrize("name", list(CONTROLLED_FIGURES))
def test_every_controlled_figure_is_written_in_four_formats(root, name):
    files = draw_controlled(root, name)
    assert sorted(path.suffix for path in files) == [".csv", ".pdf", ".png", ".svg"]
    assert all(path.exists() and path.stat().st_size > 0 for path in files)
    assert all(path.parent == root / "figures" / "controlled" for path in files)


def test_the_numbers_of_a_figure_are_written_with_it(root):
    csv = next(path for path in draw_controlled(root, "noise-ga") if path.suffix == ".csv")
    numbers = pd.read_csv(csv)
    assert {"scenario", "method", "group", "mean_sigma"} <= set(numbers)
