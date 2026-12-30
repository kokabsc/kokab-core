# Copyright 2026 The Kokab-Core Authors
# SPDX-License-Identifier: Apache-2.0


import jax
from jax import numpy as jnp
from jaxtyping import Array

from ..constraints import Constraint, unit_interval
from ._base import Bijection


class Sigmoid(Bijection):
    r"""``y = 1 / (1 + exp(-x))``, elementwise: the real line onto the unit interval."""

    @property
    def codomain(self) -> Constraint:
        return unit_interval

    def forward(self, value: Array) -> tuple[Array, Array]:
        y = jax.nn.sigmoid(value)
        return y, -jax.nn.softplus(value) - jax.nn.softplus(-value)

    def inverse(self, value: Array) -> tuple[Array, Array]:
        x = jax.scipy.special.logit(value)
        # `-log(y (1 - y))` written in terms of `y`: going through `x` instead
        # would push a saturated input to `+-inf` before the logarithm sees it.
        return x, -jnp.log(value) - jnp.log1p(-value)
