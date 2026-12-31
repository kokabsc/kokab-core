# Copyright 2026 The Kokab-Core Authors
# SPDX-License-Identifier: Apache-2.0


import h5py
from jax import numpy as jnp
from jaxtyping import Array, ArrayLike, PRNGKeyArray

from .. import constraints
from ..constraints import Constraint, strict_check
from ..serialization import read_dataset, write_dataset
from ._base import Distribution


class ScaledDistribution(Distribution):
    r"""``base_dist`` times a constant, :math:`e^{\text{log\_factor}}`.

    A density integrates to whatever it integrates to, and what tells a rate density
    from a probability density is nothing but the constant in front -- the number of
    events against a one. This is how a density that comes normalised is given that
    constant: a flow is the law of the data and nothing else, a
    :class:`~kokab_core.distributions.Blockwise` of normalised blocks is a shape, and a
    population is an amplitude times a shape. ``log_prob`` is the base's plus
    ``log_factor``; ``sample`` is the base's untouched, because a draw is from the shape
    and the constant does not change which values are likely, only how many there are.

    The leaf is the logarithm of the factor and not the factor, for the reason a rate's
    own amplitude is kept as a logarithm: nobody knows the decade of a rate before the
    fit, a step in the log is a fraction of the rate wherever the rate lives, the
    Poisson likelihood's derivative with respect to it is :math:`N - \mu`, and the
    factor stays positive by construction rather than by a check. Any real number is the
    logarithm of some constant, so what construction refuses is a NaN or an infinity --
    no constant at all, and one every density asked would come back as -- and a number
    that is not floating-point, which no fit could walk. It is a leaf and never static,
    so a fit walks it, a chain samples it, a prior
    puts a law on it by path (``lambda m: m.log_factor``) and a filter frees or
    freezes it.

    Shapes
    ------
    ``log_factor`` may carry a batch of its own, one constant per member of the base's
    batch, and the batch shape is the two broadcast together. A factor wider than the
    base ``expand``\ s the base to match, as
    :class:`~kokab_core.distributions.TransformedDistribution` does for a bijection whose
    parameters are wider than its base: the added axes are independent draws, and a
    density over three amplitudes is three densities and not one repeated. The event
    shape is the base's. ``expand`` and ``to_event`` are inherited and right as they are
    -- an :class:`Independent` over this sums the factor once per component it
    reinterprets, which is the constant a product of scaled densities carries.

    Written as the base's group and a ``log_factor`` dataset. The base written is the
    one construction settled on, expanded where the factor was wider; expanding it to
    its own shape on the way back in returns it unchanged, so the file reads back as the
    distribution written.
    """

    base_dist: Distribution
    #: The logarithm of the constant, a leaf a fit walks.
    log_factor: Array

    def __init__(self, base_dist: Distribution, log_factor: ArrayLike) -> None:
        # A non-density and nothing subtler: every density is a `Distribution`.
        if not isinstance(base_dist, Distribution):
            raise ValueError(
                f"base_dist must be a Distribution, got {type(base_dist).__name__}"
            )
        factor = jnp.asarray(log_factor)
        if not jnp.issubdtype(factor.dtype, jnp.inexact):
            raise ValueError(
                "log_factor is the logarithm of a constant a fit walks, so it is"
                f" floating-point; got {log_factor!r} of dtype {factor.dtype}"
            )
        # Any real number is the logarithm of some constant; a NaN or an infinity is
        # none, and would come back from every density asked.
        strict_check(constraints.real, factor, "log_factor")
        # Raises if the two cannot be lined up, i.e. if the factor is not one constant
        # per member of the base's batch or a batch of them the base can be widened to.
        batch_shape = jnp.broadcast_shapes(base_dist.batch_shape, jnp.shape(factor))
        if batch_shape != base_dist.batch_shape:
            base_dist = base_dist.expand(batch_shape)
        self.base_dist = base_dist
        self.log_factor = factor
        self.batch_shape = batch_shape
        self.event_shape = base_dist.event_shape

    @property
    def support(self) -> Constraint:
        return self.base_dist.support

    def sample(self, key: PRNGKeyArray, sample_shape: tuple[int, ...] = ()) -> Array:
        return self.base_dist.sample(key, sample_shape)

    def log_prob(self, value: Array) -> Array:
        # The base has already sent anything outside its support to `-inf`, and a
        # constant added to one of those is one, so this needs no support check of its
        # own -- and a second one would warn a second time.
        return self.base_dist.log_prob(value) + self.log_factor

    def _serialize(self, group: h5py.Group) -> None:
        self.base_dist.serialize(group, "base_dist")
        write_dataset(group, "log_factor", self.log_factor)

    @classmethod
    def _deserialize(cls, group: h5py.Group, attrs: dict) -> "ScaledDistribution":
        return cls(
            Distribution.deserialize(group, "base_dist"),
            read_dataset(group, "log_factor"),
        )
