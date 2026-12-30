# Copyright 2026 The Kokab-Core Authors
# SPDX-License-Identifier: Apache-2.0

# The design follows NumPyro's `numpyro.distributions.continuous`.
#
# Copyright Contributors to the Pyro project.
# SPDX-License-Identifier: Apache-2.0


import equinox as eqx
import h5py
from jax import numpy as jnp, random as jrd
from jaxtyping import Array, PRNGKeyArray

from .. import constraints
from ..constraints import Constraint, strict_check
from ..serialization import read_dataset, write_dataset
from ._base import Distribution, validate_sample


class Uniform(Distribution):
    low: Array = eqx.field(converter=jnp.asarray, default=0.0)
    high: Array = eqx.field(converter=jnp.asarray, default=1.0)

    def __check_init__(self) -> None:
        strict_check(constraints.real, self.low, "low")
        strict_check(constraints.real, self.high, "high")
        strict_check(constraints.greater_than(self.low), self.high, "high")

    def __post_init__(self) -> None:
        self.batch_shape = jnp.broadcast_shapes(
            jnp.shape(self.low), jnp.shape(self.high)
        )

    @property
    def support(self) -> Constraint:
        return constraints.interval(self.low, self.high)

    @validate_sample
    def log_prob(self, value: Array) -> Array:
        shape = jnp.broadcast_shapes(jnp.shape(value), self.batch_shape)
        log_prob_val = -jnp.broadcast_to(jnp.log(self.high - self.low), shape)
        return log_prob_val

    def sample(self, key: PRNGKeyArray, sample_shape: tuple[int, ...] = ()) -> Array:
        return jrd.uniform(
            key,
            shape=self.shape(sample_shape),
            minval=self.low,
            maxval=self.high,
        )

    def _serialize(self, group: h5py.Group) -> None:
        write_dataset(group, "low", self.low)
        write_dataset(group, "high", self.high)

    @classmethod
    def _deserialize(cls, group: h5py.Group, attrs: dict) -> "Uniform":
        return cls(
            low=read_dataset(group, "low"),
            high=read_dataset(group, "high"),
        )
