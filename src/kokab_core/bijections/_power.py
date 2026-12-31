# Copyright 2026 The Kokab-Core Authors
# SPDX-License-Identifier: Apache-2.0


import equinox as eqx
import h5py
from jax import numpy as jnp
from jaxtyping import Array

from .. import constraints
from ..constraints import Constraint, strict_check
from ..serialization import read_dataset, write_dataset
from ._base import Bijection


class Power(Bijection):
    r"""``y = x ** exponent``, elementwise, on the positive half line.

    Negative arguments are outside the domain rather than merely awkward: a fractional
    exponent of one is not real, so the map is a bijection of the positive numbers.
    """

    exponent: Array = eqx.field(converter=jnp.asarray)

    def __check_init__(self) -> None:
        strict_check(constraints.real, self.exponent, "exponent")
        # A zero exponent maps everything to one.
        strict_check(constraints.nonzero, self.exponent, "exponent")

    @property
    def domain(self) -> Constraint:
        return constraints.positive

    @property
    def codomain(self) -> Constraint:
        return constraints.positive

    def forward_shape(self, shape: tuple[int, ...]) -> tuple[int, ...]:
        return jnp.broadcast_shapes(tuple(shape), jnp.shape(self.exponent))

    def inverse_shape(self, shape: tuple[int, ...]) -> tuple[int, ...]:
        return jnp.broadcast_shapes(tuple(shape), jnp.shape(self.exponent))

    def forward(self, value: Array) -> tuple[Array, Array]:
        y = jnp.power(value, self.exponent)
        return y, jnp.log(jnp.abs(self.exponent * y / value))

    def inverse(self, value: Array) -> tuple[Array, Array]:
        x = jnp.power(value, 1 / self.exponent)
        return x, jnp.log(jnp.abs(x / (self.exponent * value)))

    def _serialize(self, group: h5py.Group) -> None:
        write_dataset(group, "exponent", self.exponent)

    @classmethod
    def _deserialize(cls, group: h5py.Group, attrs: dict) -> "Power":
        return cls(exponent=read_dataset(group, "exponent"))
