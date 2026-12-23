import numpy as np
import pytest
from test_metrics import predictions

from uqbench.metrics import draws
from uqbench.procedures import PROCEDURES, procedure_draws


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
