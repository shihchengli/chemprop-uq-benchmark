import math

import numpy as np
import pytest
from test_metrics import predictions

from uqbench.metrics import conformalize, draws, quantile_bounds
from uqbench.procedures import PROCEDURES, conformal_shifts, evaluate_repeat, procedure_draws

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
