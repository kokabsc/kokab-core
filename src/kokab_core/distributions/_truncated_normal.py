# Copyright 2026 The Kokab-Core Authors
# SPDX-License-Identifier: Apache-2.0

# The design follows NumPyro's `numpyro.distributions.truncated.TruncatedNormal`, and
# the reflection in `_log_normaliser` is its `TwoSidedTruncatedDistribution`'s.
#
# Copyright Contributors to the Pyro project.
# SPDX-License-Identifier: Apache-2.0


import equinox as eqx
import h5py
from jax import numpy as jnp, random as jrd
from jax._src.numpy.util import promote_args_inexact
from jax.scipy.special import log_ndtr, ndtr, ndtri
from jaxtyping import Array, PRNGKeyArray

from .. import constraints
from ..constraints import Constraint, strict_check
from ..serialization import read_dataset, write_dataset
from ._base import Distribution, validate_sample


def _reflected_bounds(
    loc: Array, scale: Array, low: Array, high: Array
) -> tuple[Array, Array, Array]:
    r"""The bounds in standard units, reflected so that the lower one is negative.

    :math:`a = (\text{low} - \mu) / s` and :math:`b = (\text{high} - \mu) / s` are where
    the interval sits under a standard normal, and :math:`\Phi(b) - \Phi(a)` is its
    mass. Where the interval lies in the upper tail, :math:`a \geq 0`, both CDFs are
    within rounding of one and their difference is noise; the normal is symmetric, so
    the mass is also :math:`\Phi(-a) - \Phi(-b)`, two numbers the lower tail resolves to
    full relative precision. The pair returned is the one to read the mass off, and the
    flag says whether a draw made in those coordinates is to be negated on the way back.
    """
    a = (low - loc) / scale
    b = (high - loc) / scale
    reflect = a >= 0.0
    lower = jnp.where(reflect, -b, a)
    upper = jnp.where(reflect, -a, b)
    return lower, upper, reflect


def _log_normaliser(loc: Array, scale: Array, low: Array, high: Array) -> Array:
    r""":math:`\log(\Phi(b) - \Phi(a))`, the log of the normal's mass on the interval.

    Written as :math:`\log \Phi(b') + \log(1 - \Phi(a') / \Phi(b'))` on the reflected
    bounds, where :math:`\Phi(a') < \Phi(b')` and :math:`a' < 0`: ``log_ndtr`` is
    accurate far into the lower tail where ``ndtr`` has already rounded to zero, so an
    interval many standard deviations out still has a finite log mass and a finite
    density.
    """
    lower, upper, _ = _reflected_bounds(loc, scale, low, high)
    log_upper = log_ndtr(upper)
    return log_upper + jnp.log1p(-jnp.exp(log_ndtr(lower) - log_upper))


def truncated_normal_log_prob(
    value: Array, loc: Array, scale: Array, low: Array, high: Array
) -> Array:
    r"""The density of :class:`TruncatedNormal` on its support, with no check of it.

    The normal's log density less the log of its mass on the interval. It is a function
    and not a method so that a law built on it -- the aligned spin component, the cosine
    of a tilt -- can call it with its bounds as Python constants and keep two leaves
    where this class carries four.
    """
    value, loc, scale, low, high = promote_args_inexact(
        "kokab_core.distributions.truncated_normal_log_prob",
        value,
        loc,
        scale,
        low,
        high,
    )
    scale_sqrd = jnp.square(scale)
    log_normalizer = jnp.log(2.0 * jnp.pi * scale_sqrd)
    quadratic = jnp.square(value - loc) / scale_sqrd
    return (log_normalizer + quadratic) / -2.0 - _log_normaliser(loc, scale, low, high)


def truncated_normal_sample(
    key: PRNGKeyArray,
    loc: Array,
    scale: Array,
    low: Array,
    high: Array,
    shape: tuple[int, ...],
) -> Array:
    r"""``shape`` draws of a normal held to ``[low, high]``, by its inverse CDF.

    A uniform draw is placed between the CDFs of the two bounds and sent back through
    :math:`\Phi^{-1}`, in the reflected coordinates of ``_reflected_bounds`` so that the
    CDFs read are the lower tail's. The one limit is single precision itself: an
    interval so far out that :math:`\Phi` of both its reflected bounds underflows the
    dtype -- some thirteen standard deviations in ``float32`` -- has no CDF left to
    place the draw between, and every draw is put at the bound the mass is against, the
    width of the law lost. The clip is what holds a draw that rounds past a bound inside
    the closed support.
    """
    loc, scale, low, high = promote_args_inexact(
        "kokab_core.distributions.truncated_normal_sample", loc, scale, low, high
    )
    lower, upper, reflect = _reflected_bounds(loc, scale, low, high)
    cdf_lower = ndtr(lower)
    cdf_upper = ndtr(upper)
    u = jrd.uniform(key, shape, dtype=cdf_lower.dtype)
    standard = ndtri(cdf_lower + u * (cdf_upper - cdf_lower))
    # Both CDFs underflown: the mass is against the reflected upper bound, the one
    # nearer `loc`, and that is where the draw goes rather than to the far bound
    # `ndtri(0)` would send it.
    standard = jnp.where(jnp.isfinite(standard), standard, upper)
    standard = jnp.where(reflect, -standard, standard)
    return jnp.clip(loc + scale * standard, low, high)


class TruncatedNormal(Distribution):
    r"""A normal held to an interval: the law on :math:`[a, b]` with the normal's shape.

    .. math::

        p(x) = \frac{1}{s\,(\Phi(\beta) - \Phi(\alpha))}\,
               \phi\!\left(\frac{x - \mu}{s}\right), \qquad a \leq x \leq b,

    :math:`\alpha = (a - \mu) / s`, :math:`\beta = (b - \mu) / s`, :math:`\phi` and
    :math:`\Phi` the standard normal's density and CDF; ``loc`` :math:`\mu`, ``scale``
    :math:`s`, ``low`` :math:`a`, ``high`` :math:`b`, NumPyro's names. ``loc`` need not
    lie inside the interval: a normal centred past a bound, cut to the interval, is the
    law that piles up against that bound and falls away from it, and is as much a
    truncated normal as one centred in the middle.

    It is here because the spins of a compact binary live on intervals. The aligned
    component :math:`a \cos\theta` and the cosine of a tilt are both on :math:`[-1, 1]`,
    and the law the population analyses write there is a normal cut to it -- the
    Gaussian half of the GWTC-3 "Default" tilt model, the aligned-spin Gaussian, the
    :math:`\chi_{\text{eff}}` Gaussian. This class is the one with the bounds as
    parameters, for a study that states its own; a law with the bounds fixed at
    :math:`\pm 1` as Python constants, so that no fit can move them, is a study's own
    class over the arithmetic that lives beside this one as
    ``truncated_normal_log_prob`` and ``truncated_normal_sample``.

    The four are leaves and all are required. A bound is a parameter here as a
    :class:`Uniform`'s is -- a fit may walk it, a prior may weigh it -- which is exactly
    why a law whose bounds are physics and not parameters does not subclass this one:
    the default ``trainable`` selects every inexact leaf, and :math:`\pm 1` is not a
    number a fit should move. An infinite bound is admitted and is the one-sided
    truncation; there is no ``None`` for it.

    The mass on the interval is read in the lower tail whatever side of ``loc`` the
    interval lies on, the normal being symmetric, and through ``log_ndtr`` rather than
    ``ndtr``: an interval far into a tail then keeps a finite log mass where the
    difference of two CDFs near one would be rounding noise or zero. The draw is the
    inverse CDF in the same coordinates and is bounded by the precision of ``ndtr``
    itself, as ``truncated_normal_sample`` says.
    """

    loc: Array = eqx.field(converter=jnp.asarray)
    scale: Array = eqx.field(converter=jnp.asarray)
    low: Array = eqx.field(converter=jnp.asarray)
    high: Array = eqx.field(converter=jnp.asarray)

    def __check_init__(self) -> None:
        strict_check(constraints.real, self.loc, "loc")
        strict_check(constraints.real, self.scale, "scale")
        strict_check(constraints.positive, self.scale, "scale")
        strict_check(constraints.greater_than(self.low), self.high, "high")

    def __post_init__(self) -> None:
        self.batch_shape = jnp.broadcast_shapes(
            jnp.shape(self.loc),
            jnp.shape(self.scale),
            jnp.shape(self.low),
            jnp.shape(self.high),
        )

    @property
    def support(self) -> Constraint:
        return constraints.interval(self.low, self.high)

    @validate_sample
    def log_prob(self, value: Array) -> Array:
        return truncated_normal_log_prob(
            value, self.loc, self.scale, self.low, self.high
        )

    def sample(self, key: PRNGKeyArray, sample_shape: tuple[int, ...] = ()) -> Array:
        return truncated_normal_sample(
            key, self.loc, self.scale, self.low, self.high, self.shape(sample_shape)
        )

    def _serialize(self, group: h5py.Group) -> None:
        write_dataset(group, "loc", self.loc)
        write_dataset(group, "scale", self.scale)
        write_dataset(group, "low", self.low)
        write_dataset(group, "high", self.high)

    @classmethod
    def _deserialize(cls, group: h5py.Group, attrs: dict) -> "TruncatedNormal":
        return cls(
            loc=read_dataset(group, "loc"),
            scale=read_dataset(group, "scale"),
            low=read_dataset(group, "low"),
            high=read_dataset(group, "high"),
        )
