# Copyright 2026 The Kokab-Core Authors
# SPDX-License-Identifier: Apache-2.0


from collections.abc import Sequence
from typing import Self

import equinox as eqx
import h5py
from jax import numpy as jnp, random as jrd
from jaxtyping import Array, PRNGKeyArray

from .. import constraints
from ..constraints import Constraint
from ..serialization import read_sequence, write_sequence
from ._base import Distribution


def _block_width(dist: Distribution) -> int:
    """How many components of the event ``dist`` fills.

    A member over one vector event fills as many as that event is wide; a member over a
    single number fills one.
    """
    return dist.event_shape[0] if dist.event_shape else 1


def _block_log_prob(dist: Distribution, part: Array) -> Array:
    """``dist`` evaluated on the components it was given.

    A member over a single number is handed one rather than a run of one: it is written
    over a component, and would read the trailing axis of a width-one slice as a batch.
    """
    if not dist.event_shape:
        part = jnp.squeeze(part, axis=-1)
    return dist.log_prob(part)


def _block_sample(
    dist: Distribution, key: PRNGKeyArray, sample_shape: tuple[int, ...]
) -> Array:
    """``dist`` drawn as the block it fills.

    A member over a single number is given back the axis ``_block_log_prob`` takes away,
    so that its draw is a run of one and can be laid beside the others.
    """
    draw = dist.sample(key, sample_shape)
    if not dist.event_shape:
        draw = draw[..., jnp.newaxis]
    return draw


def _as_block(dist: Distribution, i: int, name: str = "dists") -> Distribution:
    r"""``dist`` as a density over one block, i.e. over one contiguous run of the event.

    A distribution written over a batch of components rather than over an event of them
    is reinterpreted here, the way ``TransformedDistribution`` reinterprets a base a
    bijection reads more of at a time: the difference between the two ways of writing
    three components is not one a joint density has any use for. A
    distribution over one event already needs no accommodation of its own.

    A distribution over a single number with no batch fills one component, the only
    width it could fill. A rate density over redshift is the case that matters: it is
    over one number, and it is the last block of every population here.

    ``name`` is what the caller calls the sequence ``dist`` came from, so that a refusal
    names what was passed rather than what this happens to call it.
    """
    if not isinstance(dist, Distribution):
        raise ValueError(
            f"{name}[{i}] must be a distribution, got {type(dist).__name__}"
        )
    if dist.event_dim == 0 and dist.batch_shape:
        dist = dist.to_event(1)
    if dist.event_dim > 1:
        raise ValueError(
            f"{name}[{i}] has event shape {dist.event_shape}, and a block is a"
            " contiguous run of one axis"
        )
    return dist


class Blockwise(Distribution):
    r"""A joint density over one event, cut into contiguous blocks along its last axis.

    Each member of ``dists`` is given a slice of the event and nothing else, so the
    components of a datum are split at fixed places and each run of them is modelled by
    whatever suits it: a normalising flow over the
    parameters that are correlated, an analytic distribution over the ones whose law is
    known, and another model or another distribution over the rest. Where a block ends
    is where the distribution filling it says its event ends, so the blocks are read off
    the members rather than declared twice:

    .. code-block:: python

        joint = Blockwise([
            flow,  # components 0, 1: a model over two correlated parameters
            rate,  # component 2: a rate density over redshift
        ])

    The blocks are independent of one another -- that is what makes the joint density
    the sum of theirs, and a joint draw theirs laid side by side -- so this says
    something about the data, and dependence that crosses a block boundary is
    dependence it cannot express. One model over the whole event is what expresses
    that; the point of cutting the event up is that the parts which do not need one
    need not pay for it.

    The constant a block carries
    ----------------------------
    A product of densities carries the product of their constants, so a block that is a
    rate density hands its rate to the joint. That is the shape a population model has
    -- a rate density over redshift times the shapes of everything else. Nothing here
    counts which blocks carry a constant: a rate density and a probability density are
    one kind of distribution, so a joint of two rates is a rate per rate that the
    arithmetic will form without comment. Which blocks carry one is the caller's to keep
    straight.

    What may fill a block
    ---------------------
    Any distribution over one vector event, which a
    normalising flow is, or over one number, which
    a rate density over redshift is. A network on its own is not a density and so does
    not fill a block by itself; it fills one as the network of a model, which is a
    distribution by the time it arrives here. A member written over a batch of
    components rather than an event of them -- ``Normal(loc=zeros(3))``, or a batch of
    three rates -- is taken ``to_event(1)``, so the two ways of writing three components
    fill the same block; see ``_as_block``.

    Shapes
    ------
    ``event_shape`` is ``(sum of the block widths,)`` and ``batch_shape`` is the
    members' broadcast together, each member being expanded to it so that a draw of one
    block is a draw of all of them. A member widened that way comes back inside an
    ``ExpandedDistribution``, so a scalar rate beside a batched flow is reached as
    ``dists[1].base_dist``. ``log_prob`` takes anything ending in the full event and
    returns one number per datum.
    """

    dists: tuple[Distribution, ...] = eqx.field(converter=tuple)

    def __init__(self, dists: Sequence[Distribution]) -> None:
        blocks = tuple(_as_block(dist, i) for i, dist in enumerate(dists))
        if not blocks:
            raise ValueError("at least one distribution is required")
        # Raises if the members cannot be lined up, i.e. if they are not batches of the
        # same thing at all.
        batch_shape = jnp.broadcast_shapes(*(block.batch_shape for block in blocks))
        # Widened here rather than at every draw: a member over a narrower batch would
        # otherwise return fewer axes than the block beside it, and the two could not be
        # laid side by side.
        self.dists = tuple(block.expand(batch_shape) for block in blocks)
        self.batch_shape = batch_shape
        self.event_shape = (sum(_block_width(block) for block in blocks),)

    @property
    def block_slices(self) -> tuple[slice, ...]:
        r"""Which components of the event each member is given, in order."""
        slices = []
        offset = 0
        for dist in self.dists:
            width = _block_width(dist)
            slices.append(slice(offset, offset + width))
            offset += width
        return tuple(slices)

    @property
    def support(self) -> Constraint:
        return constraints.blockwise(
            tuple(dist.support for dist in self.dists),
            tuple(_block_width(dist) for dist in self.dists),
        )

    def sample(self, key: PRNGKeyArray, sample_shape: tuple[int, ...] = ()) -> Array:
        # One key per block rather than one key reused: the blocks are independent, and
        # two of them may well be the same distribution, which would otherwise draw the
        # same numbers twice.
        keys = jrd.split(key, len(self.dists))
        return jnp.concatenate(
            [
                _block_sample(dist, block_key, sample_shape)
                for dist, block_key in zip(self.dists, keys)
            ],
            axis=-1,
        )

    def log_prob(self, value: Array) -> Array:
        width = self.event_shape[0]
        if jnp.ndim(value) < 1 or jnp.shape(value)[-1] != width:
            raise ValueError(
                f"a value of shape {jnp.shape(value)} does not end in the {width}"
                " components this distribution is over"
            )
        # No support check of its own, for the reason `Independent` has none: every
        # member has already sent anything outside its own support to `-inf`, and a
        # sum containing one of those is one.
        slices = self.block_slices
        log_prob = _block_log_prob(self.dists[0], value[..., slices[0]])
        for dist, block in zip(self.dists[1:], slices[1:]):
            log_prob = log_prob + _block_log_prob(dist, value[..., block])
        return log_prob

    def _serialize(self, group: h5py.Group) -> None:
        # Numbered subgroups rather than one group per name, for the reason a `Chain`
        # has them: the members are a sequence, and two of them may well be the same
        # class.
        write_sequence(
            group,
            "dists",
            self.dists,
            lambda dist, parent, name: dist.serialize(parent, name),
        )

    @classmethod
    def _deserialize(cls, group: h5py.Group, attrs: dict) -> Self:
        # What was written is the members `__init__` settled on rather than the ones
        # it was given, so passing them back through is not a second adjustment: a
        # member already over one event is reinterpreted over no axes and expanded to
        # its own batch shape, both of which return it unchanged.
        return cls(read_sequence(group, "dists", Distribution.deserialize))
