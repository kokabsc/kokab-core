# Copyright 2026 The Kokab-Core Authors
# SPDX-License-Identifier: Apache-2.0


import jax
from jax import numpy as jnp
from jaxtyping import Array

from .. import constraints
from ..constraints import Constraint
from ._base import Bijection


#: Built once rather than per access, so that the codomain of a given ``Tanh`` is one
#: object: a constraint is metadata a caller may compare, not a value it computes with.
_MINUS_ONE_TO_ONE = constraints.interval(-1.0, 1.0)


class Tanh(Bijection):
    r"""``y = tanh(x)``, elementwise: the real line onto ``(-1, 1)``."""

    @property
    def codomain(self) -> Constraint:
        return _MINUS_ONE_TO_ONE

    def forward(self, value: Array) -> tuple[Array, Array]:
        y = jnp.tanh(value)
        return y, jnp.log(4.0) - 2.0 * (value + jax.nn.softplus(-2.0 * value))

    def inverse(self, value: Array) -> tuple[Array, Array]:
        # `-log(1 - y ** 2)` split over the two factors, which keeps the term that
        # cancels accurate as `y` approaches either asymptote.
        return jnp.arctanh(value), -jnp.log1p(-value) - jnp.log1p(value)
