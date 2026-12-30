# Copyright 2026 The Kokab-Core Authors
# SPDX-License-Identifier: Apache-2.0


from collections.abc import Sequence
from typing import Self

import equinox as eqx
import h5py
from jax import nn as jnn, numpy as jnp, random as jrd
from jaxtyping import Array, PRNGKeyArray

from ..constraints import Constraint
from ..serialization import read_sequence, write_sequence
from ._base import Distribution


class Mixture(Distribution):
    r"""The average of several densities over the same event, in equal parts.

    .. math::

        p(x) = \frac{1}{K} \sum_{k=1}^{K} p_k(x)

    What an ensemble is, and what a chain of weights is once it has been walked. Both
    hand back :math:`K` populations where a model was wanted, and this is the population
    they are: a fit is a point estimate and says nothing about how many other
    populations would have described the catalogue as well, while the average of several
    of them is a density that is smoother exactly where they disagreed. It is also, for
    the ordinary reason an average of unbiased estimates is, usually a better density
    than any one member.

    Being a distribution rather than a helper is the point. The members came out of
    a fit, run once a key, or a chain, as models, and what is wanted next is to
    evaluate the average, draw from it, put it in a block of a
    :class:`~kokab_core.distributions.Blockwise`, or write it to a file -- all of which
    this inherits and none of which a loop over the members in caller code would.

    Equal parts, and no weights
    ---------------------------
    There is no mixing distribution here, and its absence is a claim rather than an
    omission. What these are built out of is exchangeable by construction: the members
    of an ensemble differ only in the key that initialised them, and the draws of a
    chain are states of one Markov chain. Nothing distinguishes them, so nothing should
    weight them -- and a weight fitted on the catalogue that fitted the members would be
    reading the same data twice. A sum whose terms mean different things -- channels,
    each with a rate of its own -- is not this class and is the caller's to write.

    The draw
    --------
    A member is chosen uniformly and drawn from, which is the sampling counterpart of
    the equal weights. Over members that carry a constant -- populations, each a rate
    density -- that is the equal-parts mixture of their *shapes*, and it is the shape of
    the average density only when the members integrate to the same rate: a member
    predicting twice the events of another contributes twice the mass to the average and
    the same number of draws to the mixture. The draws of a chain differ in their total
    rate, so a draw from the mixture of them leans toward the lower ones by exactly that
    ratio. Nothing here integrates a member, so nothing here corrects for it; the
    average density is what ``log_prob`` says and the draw is what this says.

    Shapes
    ------
    Every member is over the same event -- an average of densities over different events
    is not a density -- and their batch shapes are broadcast together, each member being
    expanded to the result. ``log_prob`` therefore takes whatever a member takes and
    returns one number per datum.
    """

    dists: tuple[Distribution, ...] = eqx.field(converter=tuple)

    def __init__(self, dists: Sequence[Distribution]) -> None:
        members = tuple(dists)
        if not members:
            raise ValueError("at least one distribution is required")
        for i, dist in enumerate(members):
            if not isinstance(dist, Distribution):
                raise ValueError(
                    f"dists[{i}] must be a distribution, got {type(dist).__name__}"
                )
        event_shape = members[0].event_shape
        for i, dist in enumerate(members[1:], start=1):
            if dist.event_shape != event_shape:
                raise ValueError(
                    f"dists[{i}] is over an event of shape {dist.event_shape} and"
                    f" dists[0] is over one of shape {event_shape}: an average of"
                    " densities over different events is not a density"
                )
        support = members[0].support
        for i, dist in enumerate(members[1:], start=1):
            if dist.support != support:
                raise ValueError(
                    f"dists[{i}] is supported on {dist.support} and dists[0] on"
                    f" {support}: the average is defined on the union of the two, which"
                    " is not something this says"
                )
        # Raises if the members cannot be lined up at all.
        batch_shape = jnp.broadcast_shapes(*(dist.batch_shape for dist in members))
        # Widened once here rather than at every evaluation, for the reason
        # `Blockwise` widens its blocks.
        self.dists = tuple(dist.expand(batch_shape) for dist in members)
        self.batch_shape = batch_shape
        self.event_shape = event_shape

    @property
    def support(self) -> Constraint:
        # Every member's, `__init__` having refused any set of them that disagreed.
        return self.dists[0].support

    def log_prob(self, value: Array) -> Array:
        # No support check of its own, for the reason `Blockwise` has none: every
        # member has already sent a value outside the support to `-inf`.
        log_probs = jnp.stack([dist.log_prob(value) for dist in self.dists], axis=0)
        # A value no member reaches is one the mixture does not either, and saying so
        # is a `logsumexp` over nothing but `-inf`, whose derivative is zero over
        # zero. Substituting on the branch not taken is how the rest of the package
        # keeps such a value out of the reverse pass: the NaN would otherwise come back
        # through it even though the value never came out.
        reachable = jnp.any(log_probs > -jnp.inf, axis=0)
        safe = jnp.where(reachable, log_probs, 0.0)
        mixed = jnn.logsumexp(safe, axis=0) - jnp.log(len(self.dists))
        return jnp.where(reachable, mixed, -jnp.inf)

    def sample(self, key: PRNGKeyArray, sample_shape: tuple[int, ...] = ()) -> Array:
        # Every member is drawn and all but one of the draws is thrown away, which is
        # not the obvious way round. The obvious way is to pick a member and draw from
        # it, and it cannot be written: which member that is differs per datum, and a
        # branch taken per datum is a `switch` under a mapped transform -- which this
        # package does not use, and which would require every member to be structurally
        # identical besides. The cost is a factor of the member count on a draw, paid
        # where draws are cheap and structure is not.
        keys = jrd.split(key, len(self.dists) + 1)
        draws = jnp.stack(
            [
                dist.sample(member_key, sample_shape)
                for dist, member_key in zip(self.dists, keys[1:])
            ],
            axis=0,
        )
        chosen = jrd.randint(
            keys[0], tuple(sample_shape) + self.batch_shape, 0, len(self.dists)
        )
        # One index per datum, lined up against the axis the members were stacked on and
        # broadcast across the event.
        chosen = jnp.reshape(chosen, (1, *chosen.shape, *(1,) * self.event_dim))
        return jnp.take_along_axis(
            draws, jnp.broadcast_to(chosen, (1, *draws.shape[1:])), axis=0
        )[0]

    def _serialize(self, group: h5py.Group) -> None:
        # Numbered subgroups, as a `Chain` and a `Blockwise` have: the members are
        # a sequence, and an ensemble's are all the same class by construction.
        write_sequence(
            group,
            "dists",
            self.dists,
            lambda dist, parent, name: dist.serialize(parent, name),
        )

    @classmethod
    def _deserialize(cls, group: h5py.Group, attrs: dict) -> Self:
        return cls(read_sequence(group, "dists", Distribution.deserialize))
