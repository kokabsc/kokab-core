# Copyright 2026 The Kokab-Core Authors
# SPDX-License-Identifier: Apache-2.0

# The design follows NumPyro's `numpyro.distributions.continuous.Logistic`.
#
# Copyright Contributors to the Pyro project.
# SPDX-License-Identifier: Apache-2.0


import equinox as eqx
import h5py
import jax
from jax import numpy as jnp, random as jrd
from jax._src.numpy.util import promote_args_inexact
from jaxtyping import Array, PRNGKeyArray

from .. import constraints
from ..constraints import Constraint, strict_check
from ..serialization import read_dataset, write_dataset
from ._base import Distribution, validate_sample


class Logistic(Distribution):
    r"""The logistic law on the line: ``sigmoid`` is its CDF.

    .. math::

        p(x) = \frac{e^{-z}}{s\,(1 + e^{-z})^2}, \qquad z = \frac{x - \mu}{s}

    It is here for one fact and everything that follows from it: a standard logistic
    pushed through a sigmoid is *exactly* ``Uniform(0, 1)``, since the sigmoid is its
    own CDF. A :class:`~kokab_core.bijections.Box` is a sigmoid, then the affine map onto
    the box, so a law of the real line carried through one with this as its base *is*
    the uniform law on the box: flat, and zero nowhere on it. The standard normal in the
    same place is a logit-normal, one hump in the middle of each interval with the
    density and its gradient both vanishing towards the ends, which is the wrong place
    for a fit to be read off from and the reason this class exists.

    Wider than the normal at the same ``scale`` -- the variance is :math:`\pi^2 s^2 / 3`
    -- and heavier in the tails, which fall as :math:`e^{-|z|}` rather than as a
    Gaussian. A spline layer is linear beyond its range, so the fraction of a unit
    logistic past the default ``[-10, 10]``, :math:`2 / (1 + e^{10})`, is carried
    through at unit slope and lost to nothing.

    The density is written in ``softplus`` so that a far tail stays finite: ``-z - 2
    softplus(-z)`` is :math:`\log p` with the :math:`(1 + e^{-z})^2` never formed.
    """

    loc: Array = eqx.field(converter=jnp.asarray, default=0.0)
    scale: Array = eqx.field(converter=jnp.asarray, default=1.0)

    def __check_init__(self) -> None:
        strict_check(constraints.real, self.loc, "loc")
        strict_check(constraints.real, self.scale, "scale")
        strict_check(constraints.positive, self.scale, "scale")

    def __post_init__(self) -> None:
        self.batch_shape = jnp.broadcast_shapes(
            jnp.shape(self.loc), jnp.shape(self.scale)
        )

    @property
    def support(self) -> Constraint:
        return constraints.real

    @validate_sample
    def log_prob(self, value: Array) -> Array:
        value, loc, scale = promote_args_inexact(
            "kokab_core.distributions.Logistic.log_prob", value, self.loc, self.scale
        )
        z = (value - loc) / scale
        return -z - 2.0 * jax.nn.softplus(-z) - jnp.log(scale)

    def sample(self, key: PRNGKeyArray, sample_shape: tuple[int, ...] = ()) -> Array:
        eps = jrd.logistic(key, shape=self.shape(sample_shape))
        return self.loc + eps * self.scale

    def _serialize(self, group: h5py.Group) -> None:
        write_dataset(group, "loc", self.loc)
        write_dataset(group, "scale", self.scale)

    @classmethod
    def _deserialize(cls, group: h5py.Group, attrs: dict) -> "Logistic":
        return cls(
            loc=read_dataset(group, "loc"),
            scale=read_dataset(group, "scale"),
        )
