# Copyright 2026 The Kokab-Core Authors
# SPDX-License-Identifier: Apache-2.0


from jax import numpy as jnp
from jaxtyping import Array

from .. import constraints
from ..bijections._base import Bijection
from ..constraints import Constraint


class Exp(Bijection):
    r"""``y = exp(x)``, elementwise: the real line onto the positive half of it."""

    @property
    def codomain(self) -> Constraint:
        return constraints.positive

    def forward(self, value: Array) -> tuple[Array, Array]:
        return jnp.exp(value), value

    def inverse(self, value: Array) -> tuple[Array, Array]:
        log_value = jnp.log(value)
        return log_value, -log_value
