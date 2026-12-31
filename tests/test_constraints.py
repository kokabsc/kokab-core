# Copyright 2026 The Kokab-Core Authors
# SPDX-License-Identifier: Apache-2.0


import chex
import jax
import numpy as np
import pytest
from absl.testing import parameterized
from jax import numpy as jnp
from jaxtyping import Array
from numpy.testing import assert_allclose

from kokab_core import constraints
from kokab_core.constraints import Constraint, non_strict_check, strict_check


_a = jnp.array

# ---------------------------------------------------------------------------
# Matrices
#
# `L` is a Cholesky factor and `L @ L.T` is the symmetric positive-definite matrix
# it factors. They are different matrices satisfying different constraints, and the
# pair is reused below to keep that distinction under test rather than restating it.
# ---------------------------------------------------------------------------

CHOLESKY_FACTOR = _a([[1.0, 0.0], [0.5, 2.0]])
COVARIANCE = CHOLESKY_FACTOR @ CHOLESKY_FACTOR.T

POSITIVE_MATRIX = _a([
    [0.1, 0.2, 0.3, 0.4],
    [1.1, 1.2, 1.3, 1.4],
    [2.1, 2.2, 2.3, 2.4],
    [3.1, 3.2, 3.3, 3.4],
])

CONSTRAINTS_TRUE: list[tuple[Constraint, Array]] = [
    (constraints.real, _a([1.0, 2.0, 3.0])),
    (constraints.real, _a(2.1)),
    (constraints.positive, _a(1.0)),
    (constraints.negative, _a(-1.0)),
    (constraints.nonzero, _a(-1.0)),
    (constraints.nonzero, jnp.ones(10)),
    (constraints.nonnegative, _a(1.0)),
    (constraints.nonnegative, jnp.zeros(10)),
    (constraints.nonpositive, _a(-1.0)),
    (constraints.nonpositive, jnp.zeros(10)),
    (constraints.open_interval(0.0, 2.0), _a(1.0)),
    (constraints.open_interval(0.0, jnp.inf), _a(1.0)),
    (constraints.open_interval(-jnp.inf, 2.0), _a(1.0)),
    (constraints.interval(0.0, 2.0), _a(1.0)),
    # Inclusive at both ends, unlike `open_interval`.
    (constraints.interval(0.0, 2.0), _a(0.0)),
    (constraints.interval(0.0, 2.0), _a(2.0)),
    (constraints.interval(-jnp.inf, 2.0), _a(1.0)),
    (constraints.interval(0.0, jnp.inf), _a(1.0)),
    (constraints.unit_interval, _a([0.0, 0.5, 1.0])),
    (constraints.integer_interval(0, 3), _a([0, 1, 3])),
    (constraints.boolean, _a(True)),
    (constraints.boolean, _a(False)),
    (constraints.boolean, jnp.ones(10, dtype=bool)),
    (constraints.boolean, jnp.zeros(10, dtype=bool)),
    (constraints.greater_than(0.0), _a(1.0)),
    (constraints.greater_than(0.0), _a([1.0, jnp.inf])),
    (constraints.less_than(1.0), _a(0.0)),
    (constraints.less_than(1.0), _a([0.0, -jnp.inf])),
    (constraints.greater_than_eq(0.0), _a(1.0)),
    (constraints.greater_than_eq(0.0), _a(0.0)),
    (constraints.less_than_eq(1.0), _a(0.0)),
    (constraints.less_than_eq(1.0), _a(1.0)),
    (constraints.simplex, _a([0.1, 0.2, 0.3, 0.4])),
    (constraints.ordered_vector, _a([-1.0, 0.0, 2.5])),
    (constraints.independent(constraints.positive, 1), POSITIVE_MATRIX),
    (constraints.independent(constraints.positive, 0), POSITIVE_MATRIX),
    (constraints.positive_definite, COVARIANCE),
    (constraints.positive_definite, jnp.eye(3)),
    # A 1x1 matrix is positive definite exactly when its single entry is.
    (constraints.positive_definite, _a([[3.0]])),
    # Batched, so that the reduction is over the matrix axes and not over everything.
    (
        constraints.positive_definite,
        jnp.stack([jnp.eye(2), COVARIANCE, 4.0 * jnp.eye(2)]),
    ),
    (constraints.lower_cholesky, CHOLESKY_FACTOR),
    (constraints.lower_cholesky, jnp.eye(3)),
    (constraints.lower_cholesky, _a([[3.0]])),
    (constraints.lower_cholesky, jnp.stack([jnp.eye(2), CHOLESKY_FACTOR])),
    (constraints.real_vector, _a([1.0, 2.0, 3.0])),
    (constraints.real_vector, jnp.zeros((4, 3))),
    (constraints.real_matrix, jnp.zeros((4, 3))),
    # Each block satisfied by its own constraint, the last of them on a whole
    # event rather than on components.
    (
        constraints.blockwise((constraints.real, constraints.simplex), (2, 3)),
        _a([1.0, -2.0, 0.2, 0.3, 0.5]),
    ),
    (
        constraints.blockwise((constraints.positive, constraints.negative), (2, 2)),
        jnp.stack([_a([1.0, 2.0, -1.0, -2.0])] * 3),
    ),
    # A secondary of 4.5 over a floor of 2, the primary as the mass and as its log.
]

CONSTRAINTS_FALSE: list[tuple[Constraint, Array]] = [
    (constraints.real, _a([jnp.inf, jnp.nan, -jnp.inf])),
    (constraints.real, _a([0.0, 1.0, -jnp.inf])),
    (constraints.real, _a([1 + 2j, 3 + 4j, 1j])),
    (constraints.real, _a([1 + 2j, 4, 1])),
    (constraints.positive, jnp.zeros(10)),
    (constraints.positive, _a(-1.0)),
    (constraints.positive, _a(0.0)),
    (constraints.negative, _a(1.0)),
    (constraints.negative, _a(0.0)),
    (constraints.nonzero, _a(0.0)),
    (constraints.nonzero, jnp.zeros(10)),
    (constraints.nonzero, _a(jnp.nan)),
    (constraints.nonnegative, _a(-1.0)),
    (constraints.nonpositive, _a(1.0)),
    (constraints.open_interval(0.0, 2.0), _a(0.0)),
    (constraints.open_interval(0.0, 2.0), _a(2.0)),
    (constraints.interval(0.0, 2.0), _a(3.0)),
    (constraints.interval(0.0, 2.0), _a(-1.0)),
    (constraints.unit_interval, _a(1.5)),
    (constraints.integer_interval(0, 3), _a(4)),
    # In the interval, but not an integer.
    (constraints.integer_interval(0, 3), _a(1.5)),
    (constraints.boolean, jnp.ones(10, dtype=float) + 1.0),
    (constraints.greater_than(0.0), _a(0.0)),
    (constraints.greater_than(1.0), _a(0.0)),
    (constraints.less_than(1.0), _a(1.0)),
    (constraints.less_than(0.0), _a(1.0)),
    (constraints.greater_than_eq(1.0), _a(0.0)),
    (constraints.less_than_eq(0.0), _a(1.0)),
    (constraints.simplex, _a([1.1, 0.9, 0.2])),
    (constraints.simplex, _a([0.5, 0.7, 0.2])),
    (constraints.ordered_vector, _a([0.0, 0.0, 2.5])),
    (constraints.ordered_vector, _a([2.5, 0.0])),
    (constraints.independent(constraints.negative, 1), POSITIVE_MATRIX),
    (constraints.independent(constraints.negative, 0), POSITIVE_MATRIX),
    # Symmetric but with a negative eigenvalue.
    (constraints.positive_definite, _a([[1.0, 2.0], [2.0, 1.0]])),
    (constraints.positive_definite, -jnp.eye(2)),
    # Positive *semi*-definite: singular, so the smallest eigenvalue is 0, not > 0.
    (constraints.positive_definite, _a([[1.0, 1.0], [1.0, 1.0]])),
    # Eigenvalues both positive, but the matrix is not symmetric. `eigh` reads only
    # one triangle, so without the symmetry half of the check this would pass.
    (constraints.positive_definite, _a([[2.0, 1.0], [0.0, 2.0]])),
    # A Cholesky factor is triangular, hence not symmetric, hence not what this
    # constraint accepts -- the matrix it factors is.
    (constraints.positive_definite, CHOLESKY_FACTOR),
    # One bad member of a batch must sink the whole batch entry.
    (constraints.positive_definite, jnp.stack([jnp.eye(2), -jnp.eye(2)])),
    # Conversely, a symmetric positive-definite matrix is not a Cholesky factor.
    (constraints.lower_cholesky, COVARIANCE),
    (constraints.lower_cholesky, _a([[1.0, 0.0], [0.5, -2.0]])),  # negative diagonal
    (constraints.lower_cholesky, _a([[1.0, 0.0], [0.5, 0.0]])),  # singular
    (constraints.lower_cholesky, _a([[1.0, 0.5], [0.0, 2.0]])),  # upper triangular
    (constraints.lower_cholesky, jnp.stack([jnp.eye(2), -jnp.eye(2)])),
    (constraints.real_vector, _a([1 + 2j, 3.0])),
    (constraints.real_vector, _a([[1 + 1j, 2.0], [3.0, 4.0]])),
    (constraints.real_vector, _a([jnp.inf, jnp.nan])),
    # A block satisfied elsewhere in the value does not save the one that is not:
    # the first two components here are fine and the simplex they are followed by
    # sums to more than one.
    (
        constraints.blockwise((constraints.real, constraints.simplex), (2, 3)),
        _a([1.0, -2.0, 0.5, 0.7, 0.2]),
    ),
    (
        constraints.blockwise((constraints.positive, constraints.negative), (2, 2)),
        _a([1.0, 2.0, -1.0, 2.0]),
    ),
    # In the box, and a secondary of 1.5 under a floor of 2, either way the primary is
    # read; and a mass of 5 handed to the box over its logarithm is past the box.
]


class TestVariants(parameterized.TestCase):
    @chex.variants(
        with_device=True,
        with_jit=True,
        with_pmap=True,
        without_device=True,
        without_jit=True,
    )
    @parameterized.named_parameters([
        (str(i), constraint, value)
        for i, (constraint, value) in enumerate(CONSTRAINTS_TRUE)
    ])
    def test_checks_with_success(self, constraint: Constraint, value: Array):
        @self.variant  # type: ignore
        def non_strict_check_constraint(v):
            non_strict_check(constraint, v)

        @self.variant  # type: ignore
        def strict_check_constraint(v):
            strict_check(constraint, v)

        non_strict_check_constraint(value)
        strict_check_constraint(value)

    @chex.variants(
        with_device=True,
        with_jit=False,  # can not raise error/warnings with jit
        with_pmap=False,  # can not raise error/warnings with jit
        without_device=True,
        without_jit=True,
    )
    @parameterized.named_parameters([
        (str(i), constraint, value)
        for i, (constraint, value) in enumerate(CONSTRAINTS_FALSE)
    ])
    def test_checks_with_failure(self, constraint: Constraint, value: Array):
        @self.variant  # type: ignore
        def non_strict_check_constraint(v):
            non_strict_check(constraint, v)

        @self.variant  # type: ignore
        def strict_check_constraint(v):
            strict_check(constraint, v)

        with pytest.raises(Warning):
            non_strict_check_constraint(value)

        with pytest.raises(ValueError):
            strict_check_constraint(value)


def test_strict_check_names_what_failed():
    """The message has to say which parameter, and against what."""
    with pytest.raises(ValueError, match="scale does not satisfy GreaterThan"):
        strict_check(constraints.positive, jnp.array(-1.0), "scale")


def test_a_traced_value_is_not_checked():
    """Under a trace the entries are unknown, and raising is no longer an option.

    The check is therefore skipped rather than firing on a tracer, which is what lets
    ``__check_init__`` run inside ``jit`` at all.
    """
    jax.jit(lambda x: strict_check(constraints.positive, x) or x)(jnp.array(-1.0))


# ---------------------------------------------------------------------------
# Event dimensions
#
# `event_dim` is the one number every batch/event split in the package is read off:
# a distribution's `support` gives its `event_shape`'s length, and a bijection's
# `domain` gives the shape of the log-determinant it returns.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("constraint", "event_dim"),
    [
        (constraints.real, 0),
        (constraints.positive, 0),
        (constraints.boolean, 0),
        (constraints.interval(0.0, 1.0), 0),
        (constraints.integer_interval(0, 3), 0),
        (constraints.simplex, 1),
        (constraints.ordered_vector, 1),
        (constraints.real_vector, 1),
        (constraints.real_matrix, 2),
        (constraints.lower_cholesky, 2),
        (constraints.positive_definite, 2),
        (constraints.independent(constraints.real, 3), 3),
        (constraints.independent(constraints.simplex, 2), 3),
        (constraints.blockwise((constraints.real, constraints.simplex), (2, 3)), 1),
    ],
)
def test_event_dim(constraint: Constraint, event_dim: int):
    assert constraint.event_dim == event_dim


@pytest.mark.parametrize("batch", [(), (3,), (2, 3)])
@pytest.mark.parametrize(
    ("constraint", "event_shape", "matrix"),
    [
        (constraints.real, (), False),
        (constraints.real_vector, (4,), False),
        (constraints.real_matrix, (4, 2), False),
        (constraints.simplex, (4,), False),
        (constraints.lower_cholesky, (2, 2), True),
        (constraints.positive_definite, (2, 2), True),
    ],
)
def test_the_mask_drops_exactly_the_event_axes(
    constraint: Constraint,
    event_shape: tuple[int, ...],
    matrix: bool,
    batch: tuple[int, ...],
):
    """One entry per event, whatever is in front of it."""
    value = (
        jnp.broadcast_to(jnp.eye(2), (*batch, *event_shape))
        if matrix
        else jnp.full((*batch, *event_shape), 0.25)
    )

    mask = constraint(value)

    assert jnp.shape(mask) == batch
    assert jnp.all(mask)


def test_independent_reduces_over_the_trailing_axes():
    """A single bad component sinks its own event and no other."""
    value = jnp.ones((3, 4)).at[1, 2].set(-1.0)

    mask = constraints.independent(constraints.positive, 1)(value)

    assert jnp.shape(mask) == (3,)
    assert bool(mask[0]) and not bool(mask[1]) and bool(mask[2])


def test_independent_of_nothing_is_the_base_constraint():
    """``reinterpreted_batch_ndims == 0`` leaves the mask elementwise."""
    value = jnp.ones((3, 4)).at[1, 2].set(-1.0)

    mask = constraints.independent(constraints.positive, 0)(value)

    assert jnp.shape(mask) == (3, 4)


def test_independent_stacks_on_an_event_constraint():
    """The base's own event axes are kept and the reinterpreted ones added to them."""
    constraint = constraints.independent(constraints.lower_cholesky, 1)

    assert constraint.event_dim == 3
    assert jnp.shape(constraint(jnp.broadcast_to(jnp.eye(2), (5, 3, 2, 2)))) == (5,)


def test_independent_rejects_a_negative_number_of_axes():
    with pytest.raises(ValueError, match="non-negative"):
        constraints.independent(constraints.real, -1)


def test_independent_rejects_a_value_with_too_few_axes():
    with pytest.raises(ValueError, match="cannot reduce"):
        constraints.real_vector(jnp.array(1.0))


# ---------------------------------------------------------------------------
# Blockwise
#
# The one constraint that cuts a value up rather than reducing it whole: each block is
# held to its own constraint, and the mask is the conjunction. What is worth pinning is
# where the cuts fall, since a constraint applied to the wrong block is a support that
# accepts the wrong values rather than an error.
# ---------------------------------------------------------------------------


def test_blockwise_holds_each_block_to_its_own_constraint():
    """One bad block sinks its own value and no other."""
    constraint = constraints.blockwise(
        (constraints.positive, constraints.negative), (1, 2)
    )
    value = _a([[1.0, -1.0, -2.0], [1.0, -1.0, 2.0], [-1.0, -1.0, -2.0]])

    mask = constraint(value)

    assert jnp.shape(mask) == (3,)
    assert bool(mask[0]) and not bool(mask[1]) and not bool(mask[2])


def test_blockwise_reduces_a_component_constraint_over_its_own_block():
    """A member on components contributes one number, like one on an event does."""
    constraint = constraints.blockwise(
        (constraints.positive, constraints.simplex), (2, 3)
    )

    mask = constraint(jnp.zeros((4, 5)).at[..., :2].set(1.0).at[..., 2:].set(1 / 3))

    assert jnp.shape(mask) == (4,)
    assert jnp.all(mask)


def test_blockwise_rejects_a_value_of_the_wrong_width():
    constraint = constraints.blockwise((constraints.real, constraints.real), (2, 3))

    with pytest.raises(ValueError, match="does not end in the 5 components"):
        constraint(jnp.zeros((4, 6)))


def test_blockwise_needs_a_size_for_every_constraint():
    with pytest.raises(ValueError, match="how wide each block is"):
        constraints.blockwise((constraints.real, constraints.real), (2,))


def test_blockwise_rejects_a_matrix_constraint():
    """A block is a contiguous run of one axis, which a matrix is not."""
    with pytest.raises(ValueError, match="contiguous run of one"):
        constraints.blockwise((constraints.lower_cholesky,), (2,))


def test_blockwise_feasible_like_is_each_block_at_its_own_width():
    constraint = constraints.blockwise(
        (constraints.greater_than(2.0), constraints.simplex), (2, 3)
    )

    feasible = constraint.feasible_like(jnp.zeros(5))

    assert_allclose(
        np.asarray(feasible), np.array([3.0, 3.0, 1 / 3, 1 / 3, 1 / 3]), rtol=1e-6
    )


# ---------------------------------------------------------------------------
# Matrix constraints
#
# `positive_definite` and `lower_cholesky` are easy to confuse: both take a matrix,
# and the two matrices they accept are related by `S == L @ L.T`. Confusing them is
# silent -- a triangular solve happily consumes a symmetric matrix and returns a number
# -- so the tests below pin the distinction rather than only checking each constraint in
# isolation.
# ---------------------------------------------------------------------------


def test_positive_definite_and_lower_cholesky_accept_different_matrices():
    """``S`` and its factor ``L`` each satisfy exactly one of the two constraints."""
    factor = CHOLESKY_FACTOR
    covariance = factor @ factor.T

    assert constraints.lower_cholesky(factor)
    assert not constraints.positive_definite(factor)

    assert constraints.positive_definite(covariance)
    assert not constraints.lower_cholesky(covariance)


def test_positive_definite_accepts_what_cholesky_decomposes():
    """Agreement with ``jnp.linalg.cholesky``, which is the operational definition."""
    covariance = COVARIANCE

    assert constraints.positive_definite(covariance)
    assert constraints.lower_cholesky(jnp.linalg.cholesky(covariance))


def test_lower_cholesky_rejects_a_near_zero_upper_triangle():
    """The upper triangle must be zero exactly, not nearly.

    A triangular solve reads only the lower triangle, so whatever sits in the upper one
    is discarded rather than approximated. A tolerance here would admit matrices this
    package then silently misreads.
    """
    almost = CHOLESKY_FACTOR.at[0, 1].set(1e-30)

    assert not constraints.lower_cholesky(almost)


def test_positive_definite_tolerates_a_near_symmetric_matrix():
    """Symmetry, unlike triangularity, is checked within a tolerance.

    ``L @ L.T`` is symmetric in exact arithmetic but only nearly so in floating point,
    so an exact comparison would reject matrices that are positive definite.
    """
    covariance = COVARIANCE
    perturbed = covariance.at[0, 1].add(jnp.finfo(covariance.dtype).eps)

    assert not jnp.array_equal(perturbed, perturbed.T)
    assert constraints.positive_definite(perturbed)


def test_real_vector_reduces_over_the_last_axis():
    """One entry per vector, and a single complex component sinks its own vector."""
    value = jnp.array([[1 + 1j, 2.0], [3.0, 4.0], [5.0, 6.0]])

    mask = constraints.real_vector(value)

    assert jnp.shape(mask) == (3,)
    assert not mask[0]
    assert bool(mask[1]) and bool(mask[2])


def test_real_rejects_the_non_finite_as_well_as_the_complex():
    """Both halves are needed: neither a NaN nor a complex number is a density's
    argument.
    """
    assert not constraints.real(jnp.nan)
    assert not constraints.real(jnp.inf)
    assert not constraints.real(1 + 2j)
    assert constraints.real(jnp.array(1.0))


@pytest.mark.parametrize(
    "constraint", [constraints.positive_definite, constraints.lower_cholesky]
)
@pytest.mark.parametrize("value", [jnp.array(1.0), jnp.ones(2)])
def test_matrix_constraints_need_two_axes(constraint: Constraint, value: Array):
    """Anything of rank below two is not a matrix, and is refused rather than read as a
    degenerate one.
    """
    with pytest.raises((IndexError, ValueError, TypeError)):
        constraint(value)


@pytest.mark.parametrize(
    "constraint",
    [
        constraints.positive_definite,
        constraints.lower_cholesky,
        constraints.real_vector,
        constraints.interval(0.0, 1.0),
    ],
)
def test_constraints_survive_transformations(constraint: Constraint):
    """These are used inside ``__check_init__`` and ``support``, so they are traced."""
    matrix = constraint.event_dim == 2
    value = jnp.stack([jnp.eye(2)] * 3) if matrix else jnp.full((3, 2), 0.5)

    assert jnp.all(jax.jit(lambda v: constraint(v))(value))
    assert jnp.all(jax.vmap(lambda v: constraint(v))(value))


def test_a_constraint_is_a_pytree_of_its_bounds():
    """The bounds are leaves, so a constraint built from traced parameters -- as
    ``Uniform.support`` is -- crosses a ``jit`` boundary intact.
    """
    constraint = constraints.interval(jnp.zeros(3), jnp.ones(3))

    leaves = jax.tree_util.tree_leaves(constraint)

    assert len(leaves) == 2
    assert jnp.all(jax.jit(lambda c: c(jnp.full(3, 0.5)))(constraint))


@pytest.mark.parametrize(
    ("constraint", "expected"),
    [
        (constraints.real, "Real()"),
        (constraints.positive, "GreaterThan(lower_bound=0.0)"),
        (constraints.less_than(1.0), "LessThan(upper_bound=1.0)"),
        (constraints.unit_interval, "Interval(lower_bound=0.0, upper_bound=1.0)"),
        (
            constraints.integer_interval(0, 3),
            "IntegerInterval(lower_bound=0, upper_bound=3)",
        ),
        (constraints.real_vector, "IndependentConstraint(Real(), 1)"),
        (
            constraints.blockwise((constraints.real, constraints.positive), (2, 1)),
            "Blockwise((Real(), GreaterThan(lower_bound=0.0)), (2, 1))",
        ),
    ],
)
def test_repr(constraint: Constraint, expected: str):
    """The message ``strict_check`` raises is this, so it has to name the bounds."""
    assert repr(constraint) == expected


def test_check_is_call():
    assert bool(constraints.positive.check(jnp.array(1.0)))
    assert not bool(constraints.positive.check(jnp.array(-1.0)))


@pytest.mark.parametrize(
    ("constraint", "is_discrete"),
    [
        (constraints.boolean, True),
        (constraints.integer_interval(0, 3), True),
        (constraints.real, False),
    ],
)
def test_is_discrete(constraint: Constraint, is_discrete: bool):
    assert constraint.is_discrete is is_discrete


# ---------------------------------------------------------------------------
# Feasible values
#
# `feasible_like` is somewhere to start from: an initialisation for a parameter the
# constraint describes. What it promises is exactly two things -- the shape of the
# prototype, and that the constraint accepts what comes back -- so that is what is
# checked here for every constraint rather than the particular value each one picks.
# ---------------------------------------------------------------------------

FEASIBLE_CASES: list[tuple[Constraint, Array]] = [
    (constraints.real, jnp.zeros((2, 3))),
    (constraints.boolean, jnp.zeros(4)),
    (constraints.nonzero, jnp.zeros(3)),
    (constraints.positive, jnp.zeros(3)),
    (constraints.negative, jnp.zeros(3)),
    (constraints.nonnegative, jnp.zeros(3)),
    (constraints.nonpositive, jnp.zeros(3)),
    (constraints.greater_than(2.0), jnp.zeros(3)),
    (constraints.greater_than_eq(2.0), jnp.zeros(3)),
    (constraints.less_than(-3.0), jnp.zeros(3)),
    (constraints.less_than_eq(-3.0), jnp.zeros(3)),
    (constraints.interval(0.0, 1.0), jnp.zeros(3)),
    (constraints.open_interval(0.0, 2.0), jnp.zeros(3)),
    (constraints.unit_interval, jnp.zeros((2, 3))),
    (constraints.integer_interval(2, 5), jnp.zeros(3)),
    # Array-valued bounds, i.e. a different feasible value per component -- which is
    # what a `Uniform`'s support is.
    (
        constraints.interval(_a([0.0, 10.0]), _a([1.0, 20.0])),
        jnp.zeros(2),
    ),
    # An infinite bound says nothing about where to put the value, so it is the one
    # case that cannot be placed relative to the bound.
    (constraints.greater_than(-jnp.inf), jnp.zeros(3)),
    (constraints.less_than(jnp.inf), jnp.zeros(3)),
    (constraints.interval(-jnp.inf, 2.0), jnp.zeros(3)),
    (constraints.interval(0.0, jnp.inf), jnp.zeros(3)),
    (constraints.interval(-jnp.inf, jnp.inf), jnp.zeros(3)),
    (constraints.simplex, jnp.zeros((5, 4))),
    (constraints.ordered_vector, jnp.zeros((5, 4))),
    (constraints.real_vector, jnp.zeros((5, 4))),
    (constraints.real_matrix, jnp.zeros((5, 4, 3))),
    (constraints.lower_cholesky, jnp.zeros((3, 2, 2))),
    (constraints.positive_definite, jnp.zeros((3, 2, 2))),
    (constraints.independent(constraints.positive, 2), jnp.zeros((3, 2, 2))),
    (
        constraints.blockwise(
            (constraints.positive, constraints.unit_interval, constraints.simplex),
            (2, 1, 3),
        ),
        jnp.zeros((5, 6)),
    ),
]


@pytest.mark.parametrize(
    ("constraint", "prototype"),
    FEASIBLE_CASES,
    ids=[repr(constraint) for constraint, _ in FEASIBLE_CASES],
)
def test_feasible_like_is_feasible(constraint: Constraint, prototype: Array):
    feasible = constraint.feasible_like(prototype)

    assert jnp.shape(feasible) == jnp.shape(prototype)
    assert jnp.all(constraint(feasible))


@pytest.mark.parametrize(
    ("constraint", "prototype"),
    FEASIBLE_CASES,
    ids=[repr(constraint) for constraint, _ in FEASIBLE_CASES],
)
def test_feasible_like_survives_jit(constraint: Constraint, prototype: Array):
    """Initialising a parameter happens inside traced code as often as not."""
    feasible = jax.jit(lambda p: constraint.feasible_like(p))(prototype)

    assert jnp.shape(feasible) == jnp.shape(prototype)
    assert jnp.all(constraint(feasible))


@pytest.mark.parametrize(
    ("constraint", "expected"),
    [
        (constraints.real, jnp.zeros(3)),
        (constraints.positive, jnp.ones(3)),
        (constraints.nonnegative, jnp.zeros(3)),
        (constraints.negative, -jnp.ones(3)),
        (constraints.unit_interval, jnp.full(3, 0.5)),
        (constraints.simplex, jnp.full(3, 1.0 / 3.0)),
        (constraints.ordered_vector, _a([0.0, 1.0, 2.0])),
    ],
)
def test_feasible_like_values(constraint: Constraint, expected: Array):
    """The values themselves, for the constraints whose choice is worth pinning."""
    assert_allclose(np.asarray(constraint.feasible_like(jnp.zeros(3))), expected)


def test_feasible_like_of_a_matrix_constraint_is_the_identity():
    """The one matrix that is both a Cholesky factor and the matrix it factors."""
    prototype = jnp.zeros((3, 2, 2))

    for constraint in (constraints.lower_cholesky, constraints.positive_definite):
        assert_allclose(
            np.asarray(constraint.feasible_like(prototype)),
            np.broadcast_to(np.eye(2), (3, 2, 2)),
        )


def test_feasible_like_of_an_infinite_bound_falls_back_to_zero():
    """There is nowhere to put a value relative to a bound that is not there."""
    assert_allclose(
        np.asarray(constraints.greater_than(-jnp.inf).feasible_like(0.0)), 0.0
    )
    assert_allclose(
        np.asarray(constraints.interval(-jnp.inf, 4.0).feasible_like(0.0)), 3.0
    )
    assert_allclose(
        np.asarray(constraints.interval(4.0, jnp.inf).feasible_like(0.0)), 5.0
    )


def test_feasible_like_takes_only_the_shape_from_the_prototype():
    """It is a prototype, not a starting point: nothing of its values survives."""
    constraint = constraints.positive

    assert_allclose(
        np.asarray(constraint.feasible_like(jnp.full((2, 3), -7.0))),
        np.ones((2, 3)),
    )


def test_feasible_like_of_independent_is_the_base_constraints():
    """Reinterpreting axes says nothing about the values on them."""
    prototype = jnp.zeros((5, 4))

    assert_allclose(
        np.asarray(
            constraints.independent(constraints.positive, 1).feasible_like(prototype)
        ),
        np.asarray(constraints.positive.feasible_like(prototype)),
    )


@pytest.mark.parametrize(
    "constraint", [constraints.simplex, constraints.ordered_vector]
)
def test_feasible_like_of_a_vector_constraint_needs_an_axis(constraint: Constraint):
    with pytest.raises(ValueError, match="last axis"):
        constraint.feasible_like(jnp.array(0.0))


@pytest.mark.parametrize(
    "constraint", [constraints.lower_cholesky, constraints.positive_definite]
)
@pytest.mark.parametrize("prototype", [jnp.zeros(2), jnp.zeros((3, 2))])
def test_feasible_like_of_a_matrix_constraint_needs_a_square(
    constraint: Constraint, prototype: Array
):
    with pytest.raises(ValueError, match="square on its last two axes"):
        constraint.feasible_like(prototype)


def test_feasible_like_is_not_implemented_on_the_base_class():
    class _Bare(Constraint):
        def __call__(self, value):
            return jnp.asarray(True)

    with pytest.raises(NotImplementedError):
        _Bare().feasible_like(jnp.zeros(3))


# ---------------------------------------------------------------------------
# bounds
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("constraint", "low", "high"),
    [
        (constraints.unit_interval, 0.0, 1.0),
        (constraints.open_interval(-1.0, 2.0), -1.0, 2.0),
        (constraints.interval(_a([0.0, 1.0]), _a([1.0, 3.0])), [0.0, 1.0], [1.0, 3.0]),
        (constraints.independent(constraints.open_interval(0.0, 2.0), 1), 0.0, 2.0),
        (
            constraints.independent(
                constraints.independent(constraints.interval(0.0, 2.0), 1), 1
            ),
            0.0,
            2.0,
        ),
        (
            constraints.blockwise(
                (
                    constraints.independent(
                        constraints.open_interval(_a([1.0, 0.0]), _a([300.0, 1.0])), 1
                    ),
                    constraints.open_interval(0.0, 2.3),
                    constraints.unit_interval,
                ),
                (2, 1, 2),
            ),
            [1.0, 0.0, 0.0, 0.0, 0.0],
            [300.0, 1.0, 2.3, 1.0, 1.0],
        ),
    ],
    ids=[
        "interval",
        "open_interval",
        "vector interval",
        "independent",
        "independent twice",
        "blockwise",
    ],
)
def test_bounds_is_the_box_a_constraint_lies_inside(constraint, low, high):
    got_low, got_high = constraints.bounds(constraint)

    assert_allclose(np.asarray(got_low), np.asarray(low))
    assert_allclose(np.asarray(got_high), np.asarray(high))


def test_bounds_survives_jit():
    constraint = constraints.interval(jnp.zeros(3), jnp.ones(3))

    low, high = jax.jit(lambda c: constraints.bounds(c))(constraint)

    assert_allclose(np.asarray(low), 0.0)
    assert_allclose(np.asarray(high), 1.0)


@pytest.mark.parametrize(
    "constraint",
    [
        constraints.real,
        constraints.real_vector,
        constraints.positive,
        constraints.interval(0.0, jnp.inf),
        constraints.open_interval(-jnp.inf, 1.0),
        constraints.simplex,
        constraints.blockwise((constraints.unit_interval, constraints.real), (2, 1)),
    ],
    ids=repr,
)
def test_bounds_refuses_what_has_no_box(constraint):
    with pytest.raises(ValueError, match="no box"):
        constraints.bounds(constraint)
