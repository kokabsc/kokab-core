# Copyright 2026 The Kokab-Core Authors
# SPDX-License-Identifier: Apache-2.0

# The design follows NumPyro's `numpyro.distributions.constraints`.
#
# Copyright Contributors to the Pyro project.
# SPDX-License-Identifier: Apache-2.0


import warnings
from typing import ClassVar

import equinox as eqx
from jax import numpy as jnp
from jaxtyping import Array, ArrayLike

from .utils import not_jax_tracer


class Constraint(eqx.Module):
    r"""A predicate on the values a parameter or a sample may take.

    ``constraint(value)`` returns a boolean mask that is ``True`` where ``value``
    satisfies the constraint. ``event_dim`` is how many trailing axes of ``value`` the
    constraint is defined on and therefore reduces over: a constraint on a scalar leaves
    the shape alone, one on a vector returns a mask one axis shorter, and so on. That
    single number is what every event/batch split in the package is read off -- a
    distribution's ``support`` gives its ``event_dim``, and a bijection's ``domain`` and
    ``codomain`` give the shape of the log-determinant it returns.
    """

    #: Whether the constrained values are discrete, i.e. not something a density can be
    #: differentiated with respect to.
    is_discrete: ClassVar[bool] = False
    #: Trailing axes of the argument the constraint reduces over.
    event_dim: ClassVar[int] = 0

    def __call__(self, value: ArrayLike) -> Array:
        r"""Returns a boolean mask of where ``value`` satisfies the constraint."""
        raise NotImplementedError

    def check(self, value: ArrayLike) -> Array:
        r"""Alias of ``__call__``."""
        return self(value)

    def feasible_like(self, prototype: ArrayLike) -> Array:
        r"""A value of ``prototype``'s shape that satisfies the constraint.

        Somewhere to start from: an initialisation for a parameter the constraint
        describes, or a stand-in for a value that is not known yet. What comes back has
        the shape of ``prototype`` and nothing else of it -- the value is the
        constraint's own, so its dtype is whatever that value needs rather than
        ``prototype``'s.

        Parameters
        ----------
        prototype : ArrayLike
            The value to take the shape from.

        Returns
        -------
        Array
            A value of that shape satisfying ``self``.
        """
        raise NotImplementedError

    def __repr__(self) -> str:
        return type(self).__name__.lstrip("_") + "()"


def _finite_or_zero(value: Array) -> Array:
    r"""``value`` where it is finite, and zero where it is not.

    The bounded constraints below place their feasible point relative to a bound, which
    says nothing at all when that bound is infinite. Zero is the answer there: an
    infinite bound is one the constraint does not really have -- unless it is infinite
    the other way, ``greater_than(inf)`` and its like, which nothing at all satisfies
    and for which no answer exists to give.
    """
    return jnp.where(jnp.isfinite(value), value, 0.0)


def _identity_like(prototype: ArrayLike) -> Array:
    r"""A batch of identity matrices of ``prototype``'s shape."""
    shape = jnp.shape(prototype)
    if len(shape) < 2 or shape[-1] != shape[-2]:
        raise ValueError(
            f"a matrix constraint needs a prototype square on its last two axes, got"
            f" shape {shape}"
        )
    return jnp.broadcast_to(jnp.eye(shape[-1]), shape)


class _Real(Constraint):
    r"""A real number a density can be evaluated at: not complex, and finite.

    Both halves are needed and neither implies the other. ``jnp.isreal`` alone admits a
    NaN, which every expression here would carry through silently, and ``jnp.isfinite``
    alone admits a complex number with finite parts, which the real-valued densities and
    bijections in this package would misread rather than refuse.
    """

    def __call__(self, value: ArrayLike) -> Array:
        value = jnp.asarray(value)
        return jnp.logical_and(jnp.isreal(value), jnp.isfinite(value))

    def feasible_like(self, prototype: ArrayLike) -> Array:
        return jnp.zeros_like(prototype)


class _Boolean(Constraint):
    is_discrete: ClassVar[bool] = True

    def __call__(self, value: ArrayLike) -> Array:
        return jnp.logical_or(jnp.equal(value, 0), jnp.equal(value, 1))

    def feasible_like(self, prototype: ArrayLike) -> Array:
        return jnp.zeros_like(prototype, dtype=bool)


class _Nonzero(Constraint):
    def __call__(self, value: ArrayLike) -> Array:
        value = jnp.asarray(value)
        return jnp.logical_and(real(value), jnp.not_equal(value, 0))

    def feasible_like(self, prototype: ArrayLike) -> Array:
        return jnp.ones_like(prototype)


class _GreaterThan(Constraint):
    lower_bound: Array = eqx.field(converter=jnp.asarray)

    def __call__(self, value: ArrayLike) -> Array:
        return jnp.greater(value, self.lower_bound)

    def feasible_like(self, prototype: ArrayLike) -> Array:
        # A unit above the bound rather than at it, which the strict inequality excludes.
        return jnp.broadcast_to(
            _finite_or_zero(self.lower_bound + 1.0), jnp.shape(prototype)
        )

    def __repr__(self) -> str:
        return f"{type(self).__name__.lstrip('_')}(lower_bound={self.lower_bound})"


class _GreaterThanEq(_GreaterThan):
    def __call__(self, value: ArrayLike) -> Array:
        return jnp.greater_equal(value, self.lower_bound)

    def feasible_like(self, prototype: ArrayLike) -> Array:
        return jnp.broadcast_to(_finite_or_zero(self.lower_bound), jnp.shape(prototype))


class _LessThan(Constraint):
    upper_bound: Array = eqx.field(converter=jnp.asarray)

    def __call__(self, value: ArrayLike) -> Array:
        return jnp.less(value, self.upper_bound)

    def feasible_like(self, prototype: ArrayLike) -> Array:
        return jnp.broadcast_to(
            _finite_or_zero(self.upper_bound - 1.0), jnp.shape(prototype)
        )

    def __repr__(self) -> str:
        return f"{type(self).__name__.lstrip('_')}(upper_bound={self.upper_bound})"


class _LessThanEq(_LessThan):
    def __call__(self, value: ArrayLike) -> Array:
        return jnp.less_equal(value, self.upper_bound)

    def feasible_like(self, prototype: ArrayLike) -> Array:
        return jnp.broadcast_to(_finite_or_zero(self.upper_bound), jnp.shape(prototype))


class _Interval(Constraint):
    lower_bound: Array = eqx.field(converter=jnp.asarray)
    upper_bound: Array = eqx.field(converter=jnp.asarray)

    def __call__(self, value: ArrayLike) -> Array:
        return jnp.logical_and(
            jnp.greater_equal(value, self.lower_bound),
            jnp.less_equal(value, self.upper_bound),
        )

    def feasible_like(self, prototype: ArrayLike) -> Array:
        # The midpoint, which is strictly inside and so serves the open interval too.
        # With one bound infinite there is no midpoint and the finite bound is stepped
        # away from instead; with both infinite there is nothing to place it against.
        lower, upper = self.lower_bound, self.upper_bound
        finite = jnp.logical_and(jnp.isfinite(lower), jnp.isfinite(upper))
        inside = jnp.where(
            finite,
            0.5 * (lower + upper),
            _finite_or_zero(jnp.where(jnp.isfinite(lower), lower + 1.0, upper - 1.0)),
        )
        return jnp.broadcast_to(inside, jnp.shape(prototype))

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__.lstrip('_')}(lower_bound={self.lower_bound},"
            f" upper_bound={self.upper_bound})"
        )


class _OpenInterval(_Interval):
    def __call__(self, value: ArrayLike) -> Array:
        return jnp.logical_and(
            jnp.greater(value, self.lower_bound), jnp.less(value, self.upper_bound)
        )


class _IntegerInterval(_Interval):
    is_discrete: ClassVar[bool] = True

    def __call__(self, value: ArrayLike) -> Array:
        value = jnp.asarray(value)
        return jnp.logical_and(super().__call__(value), jnp.equal(jnp.mod(value, 1), 0))

    def feasible_like(self, prototype: ArrayLike) -> Array:
        # The lower bound and not the midpoint, which need not be an integer.
        return jnp.broadcast_to(self.lower_bound, jnp.shape(prototype))


class _IndependentConstraint(Constraint):
    r"""``base_constraint`` reinterpreted as a constraint on a whole event.

    The mask is reduced over the ``reinterpreted_batch_ndims`` trailing axes, so a value
    satisfies this exactly when every one of its components satisfies the base. That is
    the only thing that turns a per-component constraint into an event-level one, and it
    is how ``real_vector`` is built out of ``real``.
    """

    base_constraint: Constraint
    reinterpreted_batch_ndims: int = eqx.field(static=True)

    def __check_init__(self) -> None:
        if self.reinterpreted_batch_ndims < 0:
            raise ValueError(
                "reinterpreted_batch_ndims must be non-negative, got"
                f" {self.reinterpreted_batch_ndims}"
            )

    @property
    def is_discrete(self) -> bool:  # pyright: ignore[reportIncompatibleVariableOverride]
        return self.base_constraint.is_discrete

    @property
    def event_dim(self) -> int:  # pyright: ignore[reportIncompatibleVariableOverride]
        return self.base_constraint.event_dim + self.reinterpreted_batch_ndims

    def __call__(self, value: ArrayLike) -> Array:
        mask = self.base_constraint(value)
        if self.reinterpreted_batch_ndims == 0:
            return mask
        if jnp.ndim(mask) < self.reinterpreted_batch_ndims:
            raise ValueError(
                f"cannot reduce over {self.reinterpreted_batch_ndims} axes of a mask of"
                f" shape {jnp.shape(mask)}"
            )
        return jnp.all(mask, axis=tuple(range(-self.reinterpreted_batch_ndims, 0)))

    def feasible_like(self, prototype: ArrayLike) -> Array:
        # Reinterpreting axes says nothing about the values on them, so a value the
        # base is satisfied with everywhere satisfies this everywhere too.
        return self.base_constraint.feasible_like(prototype)

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__.lstrip('_')}({self.base_constraint!r},"
            f" {self.reinterpreted_batch_ndims})"
        )


class _Blockwise(Constraint):
    r"""Several constraints, one on each contiguous slice of the last axis.

    A value satisfies this exactly when every block of it satisfies the constraint that
    block was given, so the mask is the conjunction of theirs. That is what the support
    of a distribution written blockwise is: its components are cut up in one place, and
    the constraint has to be cut up in the same place rather than weakened to something
    every block happens to satisfy.

    ``sizes`` says where the cuts are and is static, since it is a statement about the
    shape rather than anything a density is differentiated with respect to. A member
    defined on a scalar is reduced over its own block, so a constraint on components and
    a constraint on a whole event may be mixed here and each still contributes one
    number per value.
    """

    constraints: tuple[Constraint, ...] = eqx.field(converter=tuple)
    sizes: tuple[int, ...] = eqx.field(converter=tuple, static=True)

    event_dim: ClassVar[int] = 1

    def __check_init__(self) -> None:
        if not self.constraints:
            raise ValueError("at least one constraint is required")
        if len(self.constraints) != len(self.sizes):
            raise ValueError(
                f"there are {len(self.constraints)} constraints and"
                f" {len(self.sizes)} sizes, so it is not said how wide each block is"
            )
        for i, (constraint, size) in enumerate(zip(self.constraints, self.sizes)):
            if not isinstance(constraint, Constraint):
                raise ValueError(
                    f"constraints[{i}] must be a Constraint, got"
                    f" {type(constraint).__name__}"
                )
            if constraint.event_dim > 1:
                raise ValueError(
                    f"constraints[{i}] is defined on {constraint.event_dim} axes, and a"
                    " block is a contiguous run of one"
                )
            if size < 1:
                raise ValueError(f"sizes[{i}] is {size}, which is not a width")

    @property
    def is_discrete(self) -> bool:  # pyright: ignore[reportIncompatibleVariableOverride]
        # Every block, rather than any: a value with one continuous block among discrete
        # ones is still one a density can be differentiated with respect to.
        return all(constraint.is_discrete for constraint in self.constraints)

    def __call__(self, value: ArrayLike) -> Array:
        value = jnp.asarray(value)
        width = sum(self.sizes)
        if jnp.ndim(value) < 1 or jnp.shape(value)[-1] != width:
            raise ValueError(
                f"a value of shape {jnp.shape(value)} does not end in the {width}"
                f" components the blocks {self.sizes} are cut from"
            )
        mask = jnp.asarray(True)
        offset = 0
        for constraint, size in zip(self.constraints, self.sizes):
            block_mask = constraint(value[..., offset : offset + size])
            # A member defined on components has one entry per component of its block,
            # and the block is one part of one value: the whole of it has to hold.
            if constraint.event_dim == 0:
                block_mask = jnp.all(block_mask, axis=-1)
            mask = jnp.logical_and(mask, block_mask)
            offset += size
        return mask

    def feasible_like(self, prototype: ArrayLike) -> Array:
        shape = jnp.shape(prototype)
        width = sum(self.sizes)
        if not shape or shape[-1] != width:
            raise ValueError(
                f"a prototype of shape {shape} does not end in the {width} components"
                f" the blocks {self.sizes} are cut from"
            )
        # Each block is asked for a value of its own width, which is the only shape its
        # constraint knows anything about; the blocks are then laid back out in order.
        return jnp.concatenate(
            [
                constraint.feasible_like(jnp.zeros(shape[:-1] + (size,)))
                for constraint, size in zip(self.constraints, self.sizes)
            ],
            axis=-1,
        )

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__.lstrip('_')}({self.constraints!r}, {self.sizes!r})"
        )


class _OrderedVector(Constraint):
    event_dim: ClassVar[int] = 1

    def __call__(self, value: ArrayLike) -> Array:
        return jnp.all(jnp.greater(jnp.diff(jnp.asarray(value), axis=-1), 0), axis=-1)

    def feasible_like(self, prototype: ArrayLike) -> Array:
        shape = jnp.shape(prototype)
        if not shape:
            raise ValueError("a vector constraint needs a prototype with a last axis")
        return jnp.broadcast_to(jnp.arange(shape[-1], dtype=float), shape)


class _Simplex(Constraint):
    event_dim: ClassVar[int] = 1

    def __call__(self, value: ArrayLike) -> Array:
        value = jnp.asarray(value)
        value_sum = value.sum(axis=-1)
        return (
            jnp.all(jnp.greater_equal(value, 0), axis=-1)
            & jnp.less(value_sum, 1 + 1e-6)
            & jnp.greater(value_sum, 1 - 1e-6)
        )

    def feasible_like(self, prototype: ArrayLike) -> Array:
        shape = jnp.shape(prototype)
        if not shape:
            raise ValueError("a vector constraint needs a prototype with a last axis")
        return jnp.full(shape, 1.0 / shape[-1])


class _PositiveDefinite(Constraint):
    event_dim: ClassVar[int] = 2

    def __call__(self, value: ArrayLike) -> Array:
        value = jnp.asarray(value)
        symmetric = jnp.all(
            jnp.isclose(value, jnp.swapaxes(value, -2, -1)), axis=(-2, -1)
        )
        positive = jnp.greater(jnp.linalg.eigh(value)[0][..., 0], 0)
        return jnp.logical_and(symmetric, positive)

    def feasible_like(self, prototype: ArrayLike) -> Array:
        return _identity_like(prototype)


class _LowerCholesky(Constraint):
    r"""A lower-triangular Cholesky factor: triangular with a positive diagonal.

    This is not :data:`positive_definite`. A factor ``L`` is triangular and so is
    symmetric only when it is diagonal, while the matrix it factors, ``L @ L.T``, is the
    symmetric positive-definite one; the two constraints are on different matrices.

    The upper triangle is compared to zero exactly rather than within a tolerance,
    because the triangular solves that consume such a factor read only the lower
    triangle: anything left above it is silently discarded rather than accounted for.
    """

    event_dim: ClassVar[int] = 2

    def __call__(self, value: ArrayLike) -> Array:
        value = jnp.asarray(value)
        lower = jnp.all(jnp.equal(value, jnp.tril(value)), axis=(-2, -1))
        positive_diagonal = jnp.all(
            jnp.greater(jnp.diagonal(value, axis1=-2, axis2=-1), 0), axis=-1
        )
        return jnp.logical_and(lower, positive_diagonal)

    def feasible_like(self, prototype: ArrayLike) -> Array:
        # The identity, which is the one matrix that is both a Cholesky factor and the
        # positive-definite matrix it factors.
        return _identity_like(prototype)


# ---------------------------------------------------------------------------
# The public names: the parameterised constraints are their class, and the rest are
# singletons of theirs, so that `interval(0.0, 1.0)` and `unit_interval` read the
# same way at a use site.
# ---------------------------------------------------------------------------

blockwise = _Blockwise
boolean = _Boolean()
greater_than = _GreaterThan
greater_than_eq = _GreaterThanEq
independent = _IndependentConstraint


integer_interval = _IntegerInterval
interval = _Interval
less_than = _LessThan
less_than_eq = _LessThanEq
lower_cholesky = _LowerCholesky()
negative = _LessThan(0.0)
nonnegative = _GreaterThanEq(0.0)
nonpositive = _LessThanEq(0.0)
nonzero = _Nonzero()
open_interval = _OpenInterval
ordered_vector = _OrderedVector()
positive = _GreaterThan(0.0)
positive_definite = _PositiveDefinite()
real = _Real()
simplex = _Simplex()
unit_interval = _Interval(0.0, 1.0)
# Out of alphabetical order: these are built from `real` above.
real_vector = _IndependentConstraint(real, 1)
real_matrix = _IndependentConstraint(real, 2)


# ---------------------------------------------------------------------------
# Checking
# ---------------------------------------------------------------------------


def strict_check(
    constraint: Constraint, value: ArrayLike, name: str | None = None
) -> None:
    r"""Raises ``ValueError`` unless ``value`` satisfies ``constraint``.

    A traced ``value`` is not checked: its entries are unknown until the compiled
    function runs, by which time raising is no longer an option.

    Parameters
    ----------
    constraint : Constraint
        The constraint to check against.
    value : ArrayLike
        The value to check.
    name : str | None
        What ``value`` is, used in the error message.

    Raises
    ------
    ValueError
        If ``value`` does not satisfy ``constraint``.
    """
    mask = constraint(value)
    if not_jax_tracer(mask) and not jnp.all(mask):
        raise ValueError(
            f"{name if name else 'value'} does not satisfy {constraint!r}: got {value}"
        )


def non_strict_check(
    constraint: Constraint, value: ArrayLike, name: str | None = None
) -> None:
    r"""Warns unless ``value`` satisfies ``constraint``; see :func:`strict_check`."""
    mask = constraint(value)
    if not_jax_tracer(mask) and not jnp.all(mask):
        warnings.warn(
            f"{name if name else 'value'} does not satisfy {constraint!r}: got {value}"
        )


# ---------------------------------------------------------------------------
# Bounds
# ---------------------------------------------------------------------------


def bounds(constraint: Constraint) -> tuple[Array, Array]:
    r"""The box a constraint lies inside: a lower and an upper bound per component.

    A constraint is a predicate, and everything in the package reads it as one --
    ``constraint(value)`` and ``feasible_like`` -- because a predicate is what a
    likelihood needs. A quadrature over the region needs one more thing, its extent, and
    that is what this reads off: the interval of an :class:`interval` or
    :class:`open_interval`, the base's through an :class:`independent`, each block's at
    its own width through a :class:`blockwise`, and the rectangle any other constraint
    with a ``lower_bound`` and an ``upper_bound`` is cut out of -- the box and not the
    region, since the region is what the predicate says and this is what it says it
    inside. A constraint with a ``base_constraint`` is read through to it. A constraint with an infinite side, or one that is not an interval at all,
    has no box and is refused.

    Parameters
    ----------
    constraint : Constraint
        The constraint to read the box off.

    Returns
    -------
    tuple[Array, Array]
        The lower and the upper bounds, each broadcastable to one value of the
        constraint's event -- a scalar for a component constraint, a vector for one
        over a vector.

    Raises
    ------
    ValueError
        If ``constraint`` is not bounded on every side.
    """
    # By what it holds and not by its class, so that a constraint of another package's
    # -- a region cut out of a box, a wrapper over one -- is read as these are.
    if hasattr(constraint, "base_constraint"):
        return bounds(constraint.base_constraint)
    if isinstance(constraint, _Blockwise):
        lows, highs = [], []
        for member, size in zip(constraint.constraints, constraint.sizes):
            low, high = bounds(member)
            lows.append(jnp.broadcast_to(low, (size,)))
            highs.append(jnp.broadcast_to(high, (size,)))
        return jnp.concatenate(lows), jnp.concatenate(highs)
    if hasattr(constraint, "lower_bound") and hasattr(constraint, "upper_bound"):
        low, high = constraint.lower_bound, constraint.upper_bound
        finite = jnp.logical_and(
            jnp.all(jnp.isfinite(low)), jnp.all(jnp.isfinite(high))
        )
        if not_jax_tracer(finite) and not finite:
            raise ValueError(
                f"{constraint!r} is open on one side, so there is no box it lies inside"
            )
        return low, high
    raise ValueError(
        f"{constraint!r} is not an interval or a box of them, so there is no box it"
        " lies inside"
    )
