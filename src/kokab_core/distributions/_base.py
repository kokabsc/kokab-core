# Copyright 2026 The Kokab-Core Authors
# SPDX-License-Identifier: Apache-2.0

# The design follows NumPyro's `numpyro.distributions.distribution`.
#
# Copyright Contributors to the Pyro project.
# SPDX-License-Identifier: Apache-2.0


import dataclasses
import functools as ft
import warnings
from collections.abc import Callable, Sequence
from typing import ClassVar, Self

import equinox as eqx
import h5py
import numpy as np
from jax import numpy as jnp
from jaxtyping import Array, PRNGKeyArray

from ..bijections import Bijection, Chain
from ..constraints import Constraint, independent
from ..serialization import (
    read_int_attr,
    read_shape_attr,
    Serializable,
    write_shape_attr,
)
from ..utils import not_jax_tracer, sum_rightmost


def _warn_out_of_support(mask: Array) -> None:
    r"""Warns if any entry of ``mask`` is ``False``, outside of a trace.

    Under a trace the entries are not known, and a warning would fire once at trace time
    and then never again, which is worse than staying quiet.
    """
    if not_jax_tracer(mask) and not np.all(mask):
        warnings.warn(
            "Out-of-support values provided to log prob method. "
            "The value argument should be within the support.",
        )


def validate_sample(
    log_prob_fn: Callable[..., Array],
) -> Callable[..., Array]:
    r"""Sends the log density of anything outside the support to ``-inf``.

    A density is only written for the support, so the expression a distribution
    implements says nothing about what happens off it: a uniform's is a constant
    everywhere, and a normal's applied to a NaN is a NaN. This is what makes those the
    one answer a density can give off its support, and it is applied to ``log_prob``
    rather than left to the caller so that ``support`` cannot be forgotten.

    Nothing here needs the density to integrate to one: ``-inf`` off the support is the
    right answer whatever what is on it integrates to, so a rate density is decorated
    exactly as a probability density is.
    """

    @ft.wraps(log_prob_fn)
    def wrapper(self: "Distribution", value: Array, *args, **kwargs) -> Array:
        log_prob = log_prob_fn(self, value, *args, **kwargs)
        mask = self.support(value)
        _warn_out_of_support(mask)
        return jnp.where(mask, log_prob, -jnp.inf)

    return wrapper


#: Every ``Distribution`` subclass under the name a written group is tagged with. A
#: group on disk is parameters and a name, so reading one back is a lookup from that
#: name to the class that knows what the parameters mean.
_DISTRIBUTIONS: dict[str, type["Distribution"]] = {}


class Distribution(Serializable):
    r"""A density over arrays, and a draw from it.

    What the density integrates to is whatever it integrates to. A probability density
    integrates to one and a merger rate density to a number of events, and nothing here
    tells the two apart. ``log_prob`` reports the density as it stands, constant
    included, because for a rate that constant is the answer -- the likelihood counts
    events against it -- and for a probability density it is nothing. ``sample`` draws
    from the *shape*, the density over whatever it integrates to, which is the one draw
    both kinds can offer and the one either is asked for. There was a class between this
    one and ``Serializable`` once, for the densities that could not draw; a rate draws
    from its shape as well as anything does, so the split bought nothing and is gone.

    ``batch_shape`` is the axes along which this is a product of independent factors and
    ``event_shape`` the trailing axes that make up one value of it, so ``sample``
    returns ``sample_shape + batch_shape + event_shape`` and ``log_prob`` returns
    ``sample_shape + batch_shape``: exactly the event axes are reduced. ``support`` is
    the constraint the values live under, and its ``event_dim`` is ``event_shape``'s
    length; every batch/event split in the package is read off that one number.

    ``expand`` widens the batch shape and ``to_event`` moves batch axes into the event
    shape, which are the two ways of restating what counts as one draw without changing
    what is drawn. Both return a wrapper that is itself a distribution.

    Serialization
    -------------
    A distribution is written as its class name, its two shapes and its parameters, and
    read back by resolving that name; :class:`~kokab_core.serialization.Serializable` is
    where that happens and where ``serialize`` and ``deserialize`` come from. A
    distribution of the caller's own joins in by implementing the two hooks there. The
    shapes are the one thing written that nothing is built from, which is what leaves
    them free to be checked against the parameters on the way back in.
    """

    _REGISTRY: ClassVar[dict[str, type["Distribution"]]] = _DISTRIBUTIONS
    _CLASS_ATTR: ClassVar[str] = "distribution"

    # Shapes are compile-time metadata, so they must be static: a plain tuple field is a
    # pytree container whose integers become traced leaves the moment the distribution
    # crosses a `jit`/`scan`/`cond` boundary.
    batch_shape: tuple[int, ...] = eqx.field(converter=tuple, init=False, static=True)
    event_shape: tuple[int, ...] = eqx.field(
        converter=tuple, init=False, default=(), static=True
    )

    @property
    def support(self) -> Constraint:
        r"""The constraint the values of this density satisfy."""
        raise NotImplementedError

    @property
    def event_dim(self) -> int:
        return len(self.event_shape)

    def shape(self, sample_shape: tuple[int, ...] = ()) -> tuple[int, ...]:
        r"""The shape of ``sample_shape`` independent values of this.

        The shape ``log_prob`` takes and ``sample`` returns.
        """
        return tuple(sample_shape) + self.batch_shape + self.event_shape

    def sample(self, key: PRNGKeyArray, sample_shape: tuple[int, ...] = ()) -> Array:
        r"""``sample_shape`` draws from the shape of this density."""
        raise NotImplementedError

    def log_prob(self, value: Array) -> Array:
        r"""The log density of ``value``, as it stands.

        The constant is included, and it is the same for every ``value``: a rate
        density's is the rate, a probability density's is nothing, and neither is
        promised to be the same as any other density's.
        """
        raise NotImplementedError

    def expand(self, batch_shape: tuple[int, ...]) -> "Distribution":
        r"""The same distribution over a batch shape broadcast against ``batch_shape``.

        The added axes are independent draws, not copies of one.
        """
        batch_shape = tuple(batch_shape)
        if batch_shape == self.batch_shape:
            return self
        return ExpandedDistribution(self, batch_shape)

    def to_event(self, reinterpreted_batch_ndims: int | None = None) -> "Distribution":
        r"""The same distribution with trailing batch axes counted as one event.

        Nothing about the draws changes; ``log_prob`` sums over those axes instead of
        returning one number per component of them. ``None`` takes the whole batch
        shape.
        """
        if reinterpreted_batch_ndims is None:
            reinterpreted_batch_ndims = len(self.batch_shape)
        if reinterpreted_batch_ndims == 0:
            return self
        return Independent(self, reinterpreted_batch_ndims)

    def _write_metadata(self, group: h5py.Group) -> None:
        r"""Writes the two shapes, which every density has and none is built from.

        They follow from the parameters, which is exactly what makes them worth writing:
        they are the only statement in the file that can be checked against the rest of
        it, and ``_check_metadata`` is where that is done.
        """
        for kind in ("batch", "event"):
            write_shape_attr(group, f"{kind}_shape", getattr(self, f"{kind}_shape"))

    def _check_metadata(self, group: h5py.Group, attrs: dict) -> None:
        r"""Fails unless the written shapes are the ones the parameters describe."""
        for kind in ("batch", "event"):
            written = read_shape_attr(attrs, f"{kind}_shape", group)
            shape = getattr(self, f"{kind}_shape")
            if written != shape:
                raise ValueError(
                    f"'{group.name}' says its {kind} shape is {written}, but the"
                    f" {type(self).__name__} its parameters describe has {shape}"
                )


class ExpandedDistribution(Distribution):
    r"""``base_dist`` over a wider batch shape.

    The point of the wider shape is independent draws along the added axes: a scalar
    normal expanded to a batch of three is three numbers drawn separately, not one
    number repeated. That is what ``TransformedDistribution`` needs of a base whose
    bijection carries array-valued parameters, and it is why this cannot be a
    ``broadcast_to`` of the base's samples.
    """

    base_dist: Distribution

    def __init__(
        self, base_dist: Distribution, batch_shape: tuple[int, ...] = ()
    ) -> None:
        # A non-density and nothing subtler: every density is a `Distribution`.
        if not isinstance(base_dist, Distribution):
            raise ValueError(
                f"base_dist must be a Distribution, got {type(base_dist).__name__}"
            )
        self.base_dist = base_dist
        # Raises if the two cannot be lined up, i.e. if this is not an expansion of the
        # base's batch shape at all.
        self.batch_shape = jnp.broadcast_shapes(
            base_dist.batch_shape, tuple(batch_shape)
        )
        self.event_shape = base_dist.event_shape

    @property
    def support(self) -> Constraint:
        return self.base_dist.support

    def sample(self, key: PRNGKeyArray, sample_shape: tuple[int, ...] = ()) -> Array:
        base_batch_shape = self.base_dist.batch_shape
        pad = len(self.batch_shape) - len(base_batch_shape)
        # Axes the base does not have at all, and axes it has of size one that are being
        # widened. Both need draws the base would not make on its own, so they are asked
        # for as leading sample axes and then moved into place.
        leading = self.batch_shape[:pad]
        widened = tuple(
            i
            for i, (base, expanded) in enumerate(
                zip(base_batch_shape, self.batch_shape[pad:])
            )
            if base != expanded
        )
        widened_sizes = tuple(self.batch_shape[pad + i] for i in widened)
        samples = self.base_dist.sample(
            key, tuple(sample_shape) + leading + widened_sizes
        )
        if not widened:
            return samples
        # `samples` is `sample_shape + leading + widened_sizes + base_batch + event`
        # and has to become `sample_shape + leading + batch_shape + event`: the base's
        # own axes at those positions are of size one, so they are dropped and the drawn
        # ones take their places.
        front = len(sample_shape) + len(leading)
        samples = jnp.squeeze(
            samples, axis=tuple(front + len(widened) + i for i in widened)
        )
        return jnp.moveaxis(
            samples,
            tuple(range(front, front + len(widened))),
            tuple(front + i for i in widened),
        )

    def log_prob(self, value: Array) -> Array:
        shape = jnp.broadcast_shapes(
            self.batch_shape,
            jnp.shape(value)[: max(jnp.ndim(value) - self.event_dim, 0)],
        )
        return jnp.broadcast_to(self.base_dist.log_prob(value), shape)

    def expand(self, batch_shape: tuple[int, ...]) -> Distribution:
        # Wrapping a wrapper would make `sample` draw for the same axis twice.
        return ExpandedDistribution(self.base_dist, batch_shape)

    def _serialize(self, group: h5py.Group) -> None:
        # The batch shape is the whole of what this class adds, and it is already on the
        # group: every distribution writes its shapes, and for this one that attribute
        # is the constructor argument rather than a restatement of the base's.
        self.base_dist.serialize(group, "base_dist")

    @classmethod
    def _deserialize(cls, group: h5py.Group, attrs: dict) -> "ExpandedDistribution":
        return cls(
            Distribution.deserialize(group, "base_dist"),
            read_shape_attr(attrs, "batch_shape", group),
        )


class Independent(Distribution):
    r"""``base_dist`` with its trailing batch axes counted as one event.

    The components are already independent, so the density of the event they now make up
    is the sum of theirs; that sum is the whole of what this class does.
    """

    base_dist: Distribution
    reinterpreted_batch_ndims: int = eqx.field(static=True)

    def __init__(self, base_dist: Distribution, reinterpreted_batch_ndims: int) -> None:
        # A non-density and nothing subtler: every density is a `Distribution`.
        if not isinstance(base_dist, Distribution):
            raise ValueError(
                f"base_dist must be a Distribution, got {type(base_dist).__name__}"
            )
        if not 0 <= reinterpreted_batch_ndims <= len(base_dist.batch_shape):
            raise ValueError(
                "reinterpreted_batch_ndims must lie in"
                f" [0, {len(base_dist.batch_shape)}] for a base of batch shape"
                f" {base_dist.batch_shape}, got {reinterpreted_batch_ndims}"
            )
        self.base_dist = base_dist
        self.reinterpreted_batch_ndims = reinterpreted_batch_ndims
        split = len(base_dist.batch_shape) - reinterpreted_batch_ndims
        self.batch_shape = base_dist.batch_shape[:split]
        self.event_shape = base_dist.batch_shape[split:] + base_dist.event_shape

    @property
    def support(self) -> Constraint:
        return independent(self.base_dist.support, self.reinterpreted_batch_ndims)

    def sample(self, key: PRNGKeyArray, sample_shape: tuple[int, ...] = ()) -> Array:
        return self.base_dist.sample(key, sample_shape)

    def log_prob(self, value: Array) -> Array:
        # The base has already sent anything outside its support to `-inf`, and a sum
        # containing one of those is one, so this needs no support check of its own.
        return sum_rightmost(
            self.base_dist.log_prob(value), self.reinterpreted_batch_ndims
        )

    def _serialize(self, group: h5py.Group) -> None:
        # Where the two shapes are split cannot be recovered from them -- the batch
        # shape of the base is this one's batch shape and the front of its event shape
        # run together -- so the count of reinterpreted axes is written out.
        group.attrs["reinterpreted_batch_ndims"] = int(self.reinterpreted_batch_ndims)
        self.base_dist.serialize(group, "base_dist")

    @classmethod
    def _deserialize(cls, group: h5py.Group, attrs: dict) -> "Independent":
        return cls(
            Distribution.deserialize(group, "base_dist"),
            read_int_attr(attrs, "reinterpreted_batch_ndims", group),
        )


def _align(
    base_dist: Distribution,
    bijection: Bijection | Sequence[Bijection],
) -> tuple[Distribution, Bijection, tuple[int, ...], tuple[int, ...]]:
    r"""A base and a bijection lined up with one another, and the two shapes that gives.

    This is the whole of what building a ``TransformedDistribution`` is, which is why it
    is a function rather than the body of ``__init__``: reading one out of a file has
    the parts already and must not go through a subclass' ``__init__``, and the two
    routes have to settle on the same four values or the same file would read back as
    two different distributions.

    The shapes come back as tuples rather than as anything convertible, because the
    caller that bypasses ``__init__`` bypasses the fields' converters with it.
    """
    # A non-density and nothing subtler: every density is a `Distribution`.
    if not isinstance(base_dist, Distribution):
        raise ValueError(
            f"base_dist must be a Distribution, got {type(base_dist).__name__}"
        )
    if isinstance(bijection, Sequence):
        bijection = Chain(bijection)
    if not isinstance(bijection, Bijection):
        raise ValueError(
            f"bijection must be a Bijection, got {type(bijection).__name__}"
        )

    base_shape = base_dist.shape()
    base_event_dim = base_dist.event_dim
    domain_event_dim = bijection.domain.event_dim
    if len(base_shape) < domain_event_dim:
        raise ValueError(
            f"a base draw of shape {base_shape} is smaller than the"
            f" {domain_event_dim} axes the bijection reads at once"
        )

    shape = bijection.forward_shape(base_shape)
    expanded_base_shape = bijection.inverse_shape(shape)
    if base_shape != expanded_base_shape:
        base_dist = base_dist.expand(
            expanded_base_shape[: len(expanded_base_shape) - base_event_dim]
        )
    if domain_event_dim > base_event_dim:
        base_dist = base_dist.to_event(domain_event_dim - base_event_dim)

    event_dim = bijection.codomain.event_dim + max(base_event_dim - domain_event_dim, 0)
    split = len(shape) - event_dim
    return base_dist, bijection, tuple(shape[:split]), tuple(shape[split:])


class TransformedDistribution(Distribution):
    r"""The law of ``bijection.forward(x)`` for ``x`` drawn from ``base_dist``.

    ``forward`` is the generating direction, so ``sample`` pushes a base draw through
    it, while ``log_prob`` pulls its argument back through ``inverse`` and pays the
    change of variables,

    .. math::

        \log p_Y(y) = \log p_X(f^{-1}(y)) + \log \left| \det J_{f^{-1}}(y) \right|,

    whose correction term is exactly the second value ``inverse`` returns. Sampling and
    evaluating therefore use opposite directions of the bijection, which is what makes a
    flow cheap at one of the two and expensive at the other; nothing here picks a side.

    Shapes
    ------
    The batch and event shapes come out of the bijection rather than being assumed of
    it. ``forward_shape`` says what a base draw becomes, ``codomain.event_dim`` says how
    much of that is one event, and the two adjustments in between are what let a base be
    written at whatever shape is convenient:

    * a bijection whose parameters are wider than the base -- ``ScalarAffine(loc=
      zeros(3))`` over a scalar base -- ``expand``\ s the base to match, so that the
      three components are three independent draws rather than one draw transformed
      three ways;
    * a bijection that reads more axes at a time than the base calls an event -- one
      that mixes a vector's components, over a base of independent normals -- ``to_event``\ s the
      base, so that the density it contributes is the joint one over the event the
      bijection mixes.

    Both leave what is drawn alone and only move the line between batch and event, which
    is why they can be done here rather than being asked of the caller.
    """

    #: The four fields a ``TransformedDistribution`` is, in the order ``_align``
    #: settles them. Named once because ``_from_parts`` sets them by hand and has
    #: to agree with that order, and because what a subclass may add is measured
    #: against it.
    _PARTS: ClassVar[tuple[str, ...]] = (
        "base_dist",
        "bijection",
        "batch_shape",
        "event_shape",
    )

    base_dist: Distribution
    bijection: Bijection

    def __init__(
        self,
        base_dist: Distribution,
        bijection: Bijection | Sequence[Bijection],
    ) -> None:
        self.base_dist, self.bijection, self.batch_shape, self.event_shape = _align(
            base_dist, bijection
        )

    @classmethod
    def _from_parts(cls, base_dist: Distribution, bijection: Bijection) -> Self:
        r"""A ``cls`` holding exactly these two, without going through ``__init__``.

        A subclass' ``__init__`` may be a builder rather than a constructor: one may be
        handed bounds and grid sizes and build a box and a network from them, which is
        the opposite of what reading a file needs -- the parts are already there, and
        the class is only what they are labelled with. So the fields are set the way
        ``equinox`` itself sets them when a module comes back out of a transformation,
        and ``_align`` is still what settles them, so nothing about the construction is
        skipped along with the builder.

        The assignment has to be ``object.__setattr__``: ``equinox`` allows a field to
        be set only while the instance is one it is itself initialising, and an instance
        made with ``object.__new__`` never enters that state. That also bypasses the
        fields' converters, which is why ``_align`` returns the two shapes as tuples
        rather than as anything a converter would have to fix.

        A subclass carrying more than the four fields declared here is not covered by
        that and has to say how it is read, which is what the refusal below is.
        """
        extra = [
            field.name
            for field in dataclasses.fields(cls)
            if field.name not in cls._PARTS
        ]
        if extra:
            raise NotImplementedError(
                f"{cls.__name__} carries {extra} besides its base distribution and its"
                " bijection, so it must implement _deserialize itself"
            )
        transformed = object.__new__(cls)
        for name, part in zip(cls._PARTS, _align(base_dist, bijection)):
            object.__setattr__(transformed, name, part)
        return transformed

    @property
    def support(self) -> Constraint:
        r"""The bijection's codomain: exactly the values with a preimage.

        A value outside it has none, which ``inverse`` reports by returning something
        non-finite rather than by raising. Nothing is said here about the base's own
        support -- a preimage the base does not support already has a density of
        ``-inf``, which survives the change of variables.

        What that makes the codomain responsible for is being right, since a value it
        admits reaches ``inverse``, and a non-finite preimage is a NaN density and not a
        ``-inf`` one. A chain reports the codomain of its last member, and an affine
        map's is the real line unless it claims a domain: a ``Sigmoid`` followed by the
        :class:`~kokab_core.bijections.ScalarAffine` that carries the unit interval onto a
        box has the box for its support only when that map is given
        ``domain=open_interval(0, 1)``.
        """
        codomain = self.bijection.codomain
        extra = self.event_dim - codomain.event_dim
        if extra > 0:
            return independent(codomain, extra)
        return codomain

    def sample(self, key: PRNGKeyArray, sample_shape: tuple[int, ...] = ()) -> Array:
        return self.bijection.forward(self.base_dist.sample(key, sample_shape))[0]

    @validate_sample
    def log_prob(self, value: Array) -> Array:
        preimage, log_abs_det_jacobian = self.bijection.inverse(value)
        # The base was taken `to_event` in `__init__` to whatever the bijection
        # reads at once, so its density is already one number per event of this
        # distribution and only the log-determinant can still need reducing -- which it
        # does when the base declares an event the bijection does not, as an
        # elementwise map in front of a multivariate base does.
        return sum_rightmost(
            log_abs_det_jacobian, self.event_dim - self.bijection.codomain.event_dim
        ) + self.base_dist.log_prob(preimage)

    def _serialize(self, group: h5py.Group) -> None:
        self.base_dist.serialize(group, "base_dist")
        self.bijection.serialize(group, "bijection")

    @classmethod
    def _deserialize(cls, group: h5py.Group, attrs: dict) -> Self:
        # Construction may `expand` or `to_event` the base to line it up with the
        # bijection, and what is written is the base it settled on rather than the one
        # it was given. Passing that back through is therefore not a second adjustment:
        # a base already of the right shape is expanded to itself and reinterpreted
        # over no axes, both of which return it unchanged.
        return cls._from_parts(
            Distribution.deserialize(group, "base_dist"),
            Bijection.deserialize(group, "bijection"),
        )
