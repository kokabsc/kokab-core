# Copyright 2026 The Kokab-Core Authors
# SPDX-License-Identifier: Apache-2.0

# The design follows NumPyro's `numpyro.distributions.continuous.StudentT`.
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


class StudentT(Distribution):
    r"""Student's :math:`t` law on the line: a Gaussian whose precision is unknown.

    .. math::

        p(x) = \frac{\Gamma\left(\frac{\nu + 1}{2}\right)}
                    {\Gamma\left(\frac{\nu}{2}\right)\sqrt{\pi\nu}\,s}
               \left(1 + \frac{z^2}{\nu}\right)^{-\frac{\nu + 1}{2}},
        \qquad z = \frac{x - \mu}{s}

    It is here for the reading that puts it in a prior. A normal of precision
    :math:`\lambda` with :math:`\lambda \sim \mathrm{Gamma}(a, b)` integrated out is
    exactly this law with :math:`\nu = 2a` and :math:`s^2 = b / a`: the hyperprior on
    the strength of a Gaussian penalty, done in closed form, so that a prior putting
    this law on the difference of :math:`\log R` across a pair is the hierarchical model
    :math:`p(R \mid \lambda)\,p(\lambda)` with :math:`\lambda` already summed over and
    nothing left for a fit or a chain to walk.

    What the marginalisation buys is the tail. Near zero the density is the Gaussian's,
    quadratic in :math:`z` with precision :math:`(\nu + 1) / (\nu s^2)`; far out it
    falls as a power of :math:`|z|` rather than as :math:`e^{-z^2}`, so the cost of a
    large value grows logarithmically and then stops mattering. On a difference of a log
    density that is the belief that the change is zero almost everywhere and large at a
    few places -- a peak, an edge -- which a Gaussian penalty would flatten to buy
    smoothness where there is nothing to smooth. Small :math:`\nu` is a heavy tail and a
    strong version of that belief; as :math:`\nu \to \infty` this is the normal again.

    The variance is :math:`s^2\,\nu / (\nu - 2)` and exists only for :math:`\nu > 2`,
    the mean only for :math:`\nu > 1`; ``scale`` is the parameter and neither moment is.
    """

    df: Array = eqx.field(converter=jnp.asarray)
    loc: Array = eqx.field(converter=jnp.asarray, default=0.0)
    scale: Array = eqx.field(converter=jnp.asarray, default=1.0)

    def __check_init__(self) -> None:
        strict_check(constraints.real, self.df, "df")
        strict_check(constraints.positive, self.df, "df")
        strict_check(constraints.real, self.loc, "loc")
        strict_check(constraints.real, self.scale, "scale")
        strict_check(constraints.positive, self.scale, "scale")

    def __post_init__(self) -> None:
        self.batch_shape = jnp.broadcast_shapes(
            jnp.shape(self.df), jnp.shape(self.loc), jnp.shape(self.scale)
        )

    @property
    def support(self) -> Constraint:
        return constraints.real

    @validate_sample
    def log_prob(self, value: Array) -> Array:
        value, df, loc, scale = promote_args_inexact(
            "kokab_core.distributions.StudentT.log_prob",
            value,
            self.df,
            self.loc,
            self.scale,
        )
        z = (value - loc) / scale
        log_normalizer = (
            jnp.log(scale)
            + 0.5 * jnp.log(df)
            + 0.5 * jnp.log(jnp.pi)
            + gammaln(0.5 * df)
            - gammaln(0.5 * (df + 1.0))
        )
        return -0.5 * (df + 1.0) * jnp.log1p(jnp.square(z) / df) - log_normalizer

    def sample(self, key: PRNGKeyArray, sample_shape: tuple[int, ...] = ()) -> Array:
        eps = jrd.t(key, self.df, shape=self.shape(sample_shape))
        return self.loc + eps * self.scale

    def _serialize(self, group: h5py.Group) -> None:
        write_dataset(group, "df", self.df)
        write_dataset(group, "loc", self.loc)
        write_dataset(group, "scale", self.scale)

    @classmethod
    def _deserialize(cls, group: h5py.Group, attrs: dict) -> "StudentT":
        return cls(
            df=read_dataset(group, "df"),
            loc=read_dataset(group, "loc"),
            scale=read_dataset(group, "scale"),
        )
