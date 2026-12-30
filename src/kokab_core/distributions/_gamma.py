# Copyright 2026 The Kokab-Core Authors
# SPDX-License-Identifier: Apache-2.0

# The design follows NumPyro's `numpyro.distributions.continuous.Gamma`.
#
# Copyright Contributors to the Pyro project.
# SPDX-License-Identifier: Apache-2.0


import equinox as eqx
import h5py
from jax import numpy as jnp, random as jrd
from jax._src.numpy.util import promote_args_inexact
from jax.scipy.special import gammaln
from jaxtyping import Array, PRNGKeyArray

from .. import constraints
from ..constraints import Constraint, strict_check
from ..serialization import read_dataset, write_dataset
from ._base import Distribution, validate_sample


class Gamma(Distribution):
    r"""The gamma law on the positive half line, in the shape-and-rate form.

    .. math::

        p(x) = \frac{b^a}{\Gamma(a)}\, x^{a - 1} e^{-b x}, \qquad x > 0,

    ``concentration`` :math:`a` and ``rate`` :math:`b`, NumPyro's names; the mean is
    :math:`a / b` and the variance :math:`a / b^2`. Near zero the density is the power
    :math:`x^{a - 1}` -- infinite for :math:`a < 1`, finite and nonzero at :math:`a =
    1`, vanishing for :math:`a > 1` -- and far out it falls as :math:`e^{-b x}`, so a
    gamma puts no belief in a large value and whatever :math:`a` says in a small one.

    It is here for two things that are both statements about a positive number. It is
    the precision's law :class:`StudentT`'s docstring names, the hyperprior whose
    integral that class is; and it is what :class:`InverseGamma` is built on, the law on
    :math:`1 / x` that puts a lengthscale's belief the other way round, nothing at zero
    and a heavy tail toward the long scales. On a positive leaf of a model the package
    walks -- a lengthscale, an amplitude -- a law with this support is stated through
    its pullback to the leaf's log.
    """

    concentration: Array = eqx.field(converter=jnp.asarray)
    rate: Array = eqx.field(converter=jnp.asarray, default=1.0)

    def __check_init__(self) -> None:
        strict_check(constraints.real, self.concentration, "concentration")
        strict_check(constraints.positive, self.concentration, "concentration")
        strict_check(constraints.real, self.rate, "rate")
        strict_check(constraints.positive, self.rate, "rate")

    def __post_init__(self) -> None:
        self.batch_shape = jnp.broadcast_shapes(
            jnp.shape(self.concentration), jnp.shape(self.rate)
        )

    @property
    def support(self) -> Constraint:
        return constraints.positive

    @validate_sample
    def log_prob(self, value: Array) -> Array:
        value, concentration, rate = promote_args_inexact(
            "kokab_core.distributions.Gamma.log_prob",
            value,
            self.concentration,
            self.rate,
        )
        log_normalizer = gammaln(concentration) - concentration * jnp.log(rate)
        return (concentration - 1.0) * jnp.log(value) - rate * value - log_normalizer

    def sample(self, key: PRNGKeyArray, sample_shape: tuple[int, ...] = ()) -> Array:
        # A standard gamma draw of the concentration's shape, scaled: a gamma's rate
        # is a scale on its draw, as a normal's is.
        standard = jrd.gamma(key, self.concentration, shape=self.shape(sample_shape))
        return standard / self.rate

    def _serialize(self, group: h5py.Group) -> None:
        write_dataset(group, "concentration", self.concentration)
        write_dataset(group, "rate", self.rate)

    @classmethod
    def _deserialize(cls, group: h5py.Group, attrs: dict) -> "Gamma":
        return cls(
            concentration=read_dataset(group, "concentration"),
            rate=read_dataset(group, "rate"),
        )
