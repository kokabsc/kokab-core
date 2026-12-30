# Copyright 2026 The Kokab-Core Authors
# SPDX-License-Identifier: Apache-2.0


import jax
from jax import numpy as jnp
from jaxtyping import Array

from ..constraints import Constraint, positive
from ._base import Bijection


class Softplus(Bijection):
    r"""``y = log(1 + exp(x))``, elementwise: the real line onto the positive one."""

    @property
    def codomain(self) -> Constraint:
        return positive

    def forward(self, value: Array) -> tuple[Array, Array]:
        return jax.nn.softplus(value), -jax.nn.softplus(-value)

    def inverse(self, value: Array) -> tuple[Array, Array]:
        # `log(1 - e^-y)` is both the tail of the inverse and, negated, its
        # log-Jacobian, so it is worth naming.
        log_expm1 = jnp.log(-jnp.expm1(-value))
        return log_expm1 + value, -log_expm1
