"""Chemprop 2 with the evidential loss of Chemprop 1.

The evidential loss of Chemprop 2 has the same formula as that of Chemprop 1,
used for the manuscript, except that Chemprop 1 first raises the parameter v
of the predicted distribution to at least 1e-5, in the loss only (the model's
own output is not changed). This module adds a loss with that floor, named
``evidential-v1``, and then runs Chemprop's command line unchanged::

    python -m uqbench.v1_cli train --loss-function evidential-v1 --v-kl 0.2 ...

A saved model names its loss by module, so the command line lives in another
module (``uqbench.v1_cli``): a class defined in the module that Python runs
could not be found again when the model is read back. A model trained this way
is read like any other Chemprop model, as long as this package can be imported.
"""

from __future__ import annotations

import torch
from chemprop.nn import LossFunctionRegistry
from chemprop.nn.metrics import EvidentialLoss

LOSS_NAME = "evidential-v1"
V_MIN = 1e-5  # ``v_min`` of ``evidential_loss`` in Chemprop 1.7.1


class ClampedEvidentialLoss(EvidentialLoss):
    """The evidential loss with v raised to at least ``V_MIN``, as in Chemprop 1."""

    def _calc_unreduced_loss(self, preds: torch.Tensor, targets: torch.Tensor, *args) -> torch.Tensor:
        mean, v, alpha, beta = torch.unbind(preds, dim=-1)
        clamped = torch.stack((mean, torch.clamp(v, min=V_MIN), alpha, beta), dim=-1)
        return super()._calc_unreduced_loss(clamped, targets, *args)

    def extra_repr(self) -> str:
        return super().extra_repr() + f", v_min={V_MIN}"


LossFunctionRegistry.register(LOSS_NAME)(ClampedEvidentialLoss)

