"""The evidential loss of Chemprop 1 (uqbench.v1)."""

import numpy as np
import torch
from chemprop.nn import LossFunctionRegistry
from chemprop.nn.metrics import EvidentialLoss

from uqbench.train import OWN_LOSSES, Job, chemprop_command
from uqbench.v1 import LOSS_NAME, V_MIN, ClampedEvidentialLoss


def chemprop_1_loss(mu, v, alpha, beta, targets, lam, epsilon=1e-8, v_min=1e-5):
    """The formula of ``evidential_loss`` in Chemprop 1.7.1, written out again."""
    v = torch.clamp(v, v_min)
    two_b_lambda = 2 * beta * (1 + v)
    nll = (
        0.5 * torch.log(np.pi / v)
        - alpha * torch.log(two_b_lambda)
        + (alpha + 0.5) * torch.log(v * (targets - mu) ** 2 + two_b_lambda)
        + torch.lgamma(alpha)
        - torch.lgamma(alpha + 0.5)
    )
    return nll + lam * (torch.abs(targets - mu) * (2 * v + alpha) - epsilon)


def outputs(v: float) -> tuple[torch.Tensor, ...]:
    generator = torch.Generator().manual_seed(1)
    shape = (8, 2)
    mean = torch.randn(shape, generator=generator, dtype=torch.float64)
    alpha = 1 + torch.rand(shape, generator=generator, dtype=torch.float64)
    beta = 0.1 + torch.rand(shape, generator=generator, dtype=torch.float64)
    targets = torch.randn(shape, generator=generator, dtype=torch.float64)
    return mean, torch.full(shape, v, dtype=torch.float64), alpha, beta, targets


def test_the_loss_is_registered_under_the_name_the_training_stage_knows():
    assert OWN_LOSSES == {LOSS_NAME}
    assert LossFunctionRegistry[LOSS_NAME] is ClampedEvidentialLoss


def test_loss_equals_chemprop_1_above_and_below_the_floor():
    loss = ClampedEvidentialLoss(v_kl=0.2)
    for v in (0.3, V_MIN, 1e-9):
        mean, nu, alpha, beta, targets = outputs(v)
        ours = loss._calc_unreduced_loss(torch.stack((mean, nu, alpha, beta), dim=-1), targets)
        assert torch.allclose(ours, chemprop_1_loss(mean, nu, alpha, beta, targets, lam=0.2), rtol=1e-12)


def test_floor_only_acts_below_it():
    stock, clamped = EvidentialLoss(v_kl=0.2), ClampedEvidentialLoss(v_kl=0.2)
    mean, nu, alpha, beta, targets = outputs(0.3)
    preds = torch.stack((mean, nu, alpha, beta), dim=-1)
    assert torch.equal(stock._calc_unreduced_loss(preds, targets), clamped._calc_unreduced_loss(preds, targets))
    mean, nu, alpha, beta, targets = outputs(1e-9)
    preds = torch.stack((mean, nu, alpha, beta), dim=-1)
    assert not torch.allclose(stock._calc_unreduced_loss(preds, targets), clamped._calc_unreduced_loss(preds, targets))


def test_the_log_line_shows_the_weight_and_the_floor():
    assert "v_kl=0.2" in repr(ClampedEvidentialLoss(v_kl=0.2))
    assert f"v_min={V_MIN}" in repr(ClampedEvidentialLoss(v_kl=0.2))


def test_only_a_job_with_this_loss_runs_through_the_added_command_line(tmp_path):
    def command(options):
        job = Job("delaney", 0, "evidential", "regression-evidential", options)
        return chemprop_command(job, tmp_path / "fold.csv", ["y"], tmp_path / "out")

    ours = command((("loss-function", LOSS_NAME), ("v-kl", "0.2")))
    assert ours[1:4] == ["-m", "uqbench.v1_cli", "train"]
    stock = command((("loss-function", "evidential"), ("v-kl", "0.2")))
    assert stock[0].endswith("chemprop") and stock[1] == "train"
