import pytest

from uqbench.predict import output_columns
from uqbench.train import Job


@pytest.mark.parametrize(
    ("model", "task", "expected"),
    [
        ("ensemble_3", "regression", ["ensemble_3"]),
        ("dropout", "regression", ["dropout_mean", "dropout_var"]),
        ("mve", "regression-mve", ["mve_mean", "mve_var"]),
        (
            "evidential",
            "regression-evidential",
            ["evidential_mean", "evidential_v", "evidential_alpha", "evidential_beta"],
        ),
        ("quantile_0.1", "regression-quantile", ["quantile_0.1_lower", "quantile_0.1_upper"]),
    ],
)
def test_output_columns(model, task, expected):
    assert output_columns(Job("example", 0, model, task, ())) == expected
