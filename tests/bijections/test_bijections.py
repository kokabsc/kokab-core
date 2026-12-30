# Copyright 2026 The Kokab-Core Authors
# SPDX-License-Identifier: Apache-2.0


import inspect
from collections.abc import Callable

import chex
import equinox as eqx
import jax
import numpy as np
import pytest
from absl.testing import parameterized
from conftest import (
    bijection_ids,
    BijectionCase,
    BIJECTIONS,
    ChainCase,
    INVALID_BIJECTIONS,
    INVALID_CHAINS,
)
from jax import numpy as jnp, random as jrd
from jaxtyping import Array
from numpy.testing import assert_allclose

from kokab_core import constraints
from kokab_core.bijections import (
    Bijection,
    Box,
    Chain,
    Exp,
    Inverse,
    Power,
    ScalarAffine,
    ScalarLoc,
    ScalarScale,
    Sigmoid,
    Softplus,
    Tanh,
)
from kokab_core.constraints import Constraint


# `float32` is the default, and several of these maps are ill conditioned near the
# edge of their domain, so the comparisons are deliberately loose.
RTOL = 1e-4
ATOL = 1e-5
# The two log-Jacobians are computed by different formulas rather than by negating one
# another, so their cancellation is only as good as the worse conditioned of the two.
CANCEL_ATOL = 1e-4

_CASE_IDS = bijection_ids(BIJECTIONS)
_NAMED_CASES = list(zip(_CASE_IDS, BIJECTIONS, strict=True))
_NAMED_INVALID = [
    (f"{i}_{cls.__name__}", cls, params)
    for i, (cls, params) in enumerate(INVALID_BIJECTIONS)
]


def forward_value(b: Bijection) -> Callable[[Array], Array]:
    """``forward`` with the log-Jacobian dropped, i.e. the map on its own."""
    return lambda value: b.forward(value)[0]


def inverse_value(b: Bijection) -> Callable[[Array], Array]:
    """``inverse`` with the log-Jacobian dropped."""
    return lambda value: b.inverse(value)[0]


def elementwise_derivative(fn: Callable[[Array], Array], x: Array) -> Array:
    """``d fn(x)_i / d x_i`` for a map that acts elementwise on ``x``.

    Every bijection here is a diagonal map, so the full Jacobian is diagonal and its
    diagonal is what the returned log-Jacobian must be the log absolute value of. Going
    through ``jacfwd`` rather than through a per-element ``grad`` keeps this valid for
    array-valued parameters, where ``forward`` is not a scalar function of a scalar.
    """
    flat_x = x.reshape(-1)

    def flat_fn(v: Array) -> Array:
        return fn(v.reshape(x.shape)).reshape(-1)

    return jnp.diagonal(jax.jacfwd(flat_fn)(flat_x)).reshape(x.shape)


# ---------------------------------------------------------------------------
# Behaviour under every JAX transformation
#
# `chex.variants` runs each of these under `jit`, eagerly, on and off device, and
# under `pmap`. The bijections are used inside a jitted training loop, so an
# implementation that only happens to work eagerly is not good enough.
# ---------------------------------------------------------------------------


class TestVariants(parameterized.TestCase):
    @chex.variants(  # pyright: ignore
        with_jit=True,
        without_jit=True,
        with_device=True,
        without_device=True,
        with_pmap=True,
    )
    @parameterized.named_parameters(_NAMED_CASES)
    def test_forward_inverse_roundtrip(self, case: BijectionCase):
        """``inverse`` must undo ``forward`` on the whole domain, log-Jacobian included.

        The two log-Jacobians are the ones an invertible flow adds to a density in
        opposite directions, so a round trip has to leave the correction at zero.
        """
        b = case.build()
        x = case.sample(jrd.PRNGKey(0), (16,))

        @self.variant  # pyright: ignore
        def roundtrip(value: Array) -> tuple[Array, Array]:
            y, ldj = b.forward(value)
            recovered, inverse_ldj = b.inverse(y)
            return recovered, ldj + inverse_ldj

        recovered, total_ldj = roundtrip(x)

        chex.assert_trees_all_close(recovered, x, rtol=RTOL, atol=ATOL)
        chex.assert_trees_all_close(total_ldj, jnp.zeros_like(x), atol=CANCEL_ATOL)

    @chex.variants(  # pyright: ignore
        with_jit=True,
        without_jit=True,
        with_device=True,
        without_device=True,
        with_pmap=True,
    )
    @parameterized.named_parameters(_NAMED_CASES)
    def test_inverse_forward_roundtrip(self, case: BijectionCase):
        """``forward`` must undo ``inverse`` on the whole codomain.

        This is not the same test as the one above: it starts from a point of the
        codomain, so it catches an ``inverse`` that is a left inverse only.
        """
        b = case.build()
        y = b.forward(case.sample(jrd.PRNGKey(1), (16,)))[0]

        @self.variant  # pyright: ignore
        def roundtrip(value: Array) -> tuple[Array, Array]:
            x, inverse_ldj = b.inverse(value)
            recovered, ldj = b.forward(x)
            return recovered, inverse_ldj + ldj

        recovered, total_ldj = roundtrip(y)

        chex.assert_trees_all_close(recovered, y, rtol=RTOL, atol=ATOL)
        chex.assert_trees_all_close(total_ldj, jnp.zeros_like(y), atol=CANCEL_ATOL)

    @chex.variants(  # pyright: ignore
        with_jit=True,
        without_jit=True,
        with_device=True,
        without_device=True,
        with_pmap=True,
    )
    @parameterized.named_parameters(_NAMED_CASES)
    def test_forward_log_jacobian_matches_autodiff(self, case: BijectionCase):
        """The analytic log-Jacobian must equal the one autodiff computes.

        This is the test that actually pins the density correction down; the hand
        written formulas exist purely for numerical stability, and autodiff of
        ``forward`` is the independent reference for them.
        """
        b = case.build()
        x = case.sample(jrd.PRNGKey(2), (16,))

        @self.variant  # pyright: ignore
        def ldj(value: Array) -> Array:
            return b.forward(value)[1]

        expected = jnp.log(jnp.abs(elementwise_derivative(forward_value(b), x)))
        chex.assert_trees_all_close(ldj(x), expected, rtol=RTOL, atol=ATOL)

    @chex.variants(  # pyright: ignore
        with_jit=True,
        without_jit=True,
        with_device=True,
        without_device=True,
        with_pmap=True,
    )
    @parameterized.named_parameters(_NAMED_CASES)
    def test_inverse_log_jacobian_matches_autodiff(self, case: BijectionCase):
        """``inverse`` reports ``log|d inverse/dy|``, not the forward log-Jacobian.

        The sign is the whole point: a normalising flow evaluates a density in one
        direction and samples in the other, and the inverse function theorem is what
        keeps the two consistent.
        """
        b = case.build()
        y = b.forward(case.sample(jrd.PRNGKey(3), (16,)))[0]

        @self.variant  # pyright: ignore
        def inverse_ldj(value: Array) -> Array:
            return b.inverse(value)[1]

        expected = jnp.log(jnp.abs(elementwise_derivative(inverse_value(b), y)))
        chex.assert_trees_all_close(inverse_ldj(y), expected, rtol=RTOL, atol=ATOL)

    @chex.variants(  # pyright: ignore
        with_jit=True,
        without_jit=True,
        with_device=True,
        without_device=True,
        with_pmap=True,
    )
    @parameterized.named_parameters(_NAMED_CASES)
    def test_outputs_are_finite_and_float(self, case: BijectionCase):
        """No transformation may introduce a ``nan``/``inf`` or change the dtype."""
        b = case.build()
        x = case.sample(jrd.PRNGKey(4), (16,))

        @self.variant  # pyright: ignore
        def all_outputs(value: Array) -> tuple[Array, Array, Array, Array]:
            y, ldj = b.forward(value)
            recovered, inverse_ldj = b.inverse(y)
            return y, ldj, recovered, inverse_ldj

        outputs = all_outputs(x)

        chex.assert_tree_all_finite(outputs)
        chex.assert_trees_all_equal_shapes(outputs, (x, x, x, x))
        for output in outputs:
            chex.assert_type(output, jnp.float32)

    @chex.variants(  # pyright: ignore
        with_device=True,
        with_jit=False,  # can not raise error/warnings with jit
        with_pmap=False,  # can not raise error/warnings with jit
        without_device=True,
        without_jit=True,
    )
    @parameterized.named_parameters(_NAMED_INVALID)
    def test_invalid_construction(self, bijection: type[Bijection], params: dict):
        @self.variant  # pyright: ignore
        def make_bijection(**p) -> Bijection:
            return bijection(**p)  # pyright: ignore

        with pytest.raises(ValueError):
            make_bijection(**params)


# ---------------------------------------------------------------------------
# Shapes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("prepend_shape", [(), (2,), (2, 3)])
def test_shapes_are_preserved(
    bijection_case: BijectionCase, prepend_shape: tuple[int, ...]
):
    """Both methods map ``prepend_shape + param_shape`` onto itself, in both slots."""
    b = bijection_case.build()
    x = bijection_case.sample(jrd.PRNGKey(0), prepend_shape)
    expected = prepend_shape + bijection_case.param_shape

    y, ldj = b.forward(x)
    recovered, inverse_ldj = b.inverse(y)

    for output in (y, ldj, recovered, inverse_ldj):
        assert jnp.shape(output) == expected


def test_forward_broadcasts_a_scalar_against_parameters(bijection_case: BijectionCase):
    """A scalar input is lifted up to the parameter shape, log-Jacobian included.

    A per-element parameter gives a per-element Jacobian, so an implementation that let
    the log-Jacobian collapse to a single value here would silently under-count the
    density correction for every component but one.
    """
    if bijection_case.param_shape == ():
        pytest.skip("no batch of parameters to broadcast against")
    b = bijection_case.build()
    low, high = bijection_case.domain
    x = jnp.asarray(0.5 * (low + high))

    y, ldj = b.forward(x)
    recovered, inverse_ldj = b.inverse(y)

    for output in (y, ldj, recovered, inverse_ldj):
        assert jnp.shape(output) == bijection_case.param_shape


def test_log_jacobian_covers_the_broadcast_output(bijection_case: BijectionCase):
    """Once broadcast up, every component of the log-Jacobian must be its own value."""
    if bijection_case.param_shape == ():
        pytest.skip("no batch of parameters to broadcast against")
    b = bijection_case.build()
    low, high = bijection_case.domain
    x = jnp.broadcast_to(jnp.asarray(0.5 * (low + high)), bijection_case.param_shape)

    ldj = b.forward(x)[1]

    assert jnp.shape(ldj) == bijection_case.param_shape
    assert_allclose(
        ldj,
        jnp.log(jnp.abs(elementwise_derivative(forward_value(b), x))),
        rtol=RTOL,
        atol=ATOL,
    )


@pytest.mark.parametrize("prepend_shape", [(), (2,), (2, 3)])
def test_shape_methods_predict_the_maps(
    bijection_case: BijectionCase, prepend_shape: tuple[int, ...]
):
    """``forward_shape``/``inverse_shape`` answer what the maps actually return.

    They exist so that a caller can size itself against a bijection without building an
    input for it, which is only worth anything if the two never disagree.
    """
    b = bijection_case.build()
    x = bijection_case.sample(jrd.PRNGKey(0), prepend_shape)

    y = b.forward(x)[0]
    recovered = b.inverse(y)[0]

    assert b.forward_shape(jnp.shape(x)) == jnp.shape(y)
    assert b.inverse_shape(jnp.shape(y)) == jnp.shape(recovered)


def test_shape_methods_report_what_the_parameters_impose(
    bijection_case: BijectionCase,
):
    """The shape the parameters impose, whatever the input's own is."""
    b = bijection_case.build()

    assert b.forward_shape(()) == bijection_case.param_shape
    assert b.inverse_shape(()) == bijection_case.param_shape


def test_shape_methods_refuse_a_shape_the_map_is_not_defined_on(
    bijection_case: BijectionCase,
):
    """A shape that cannot broadcast against the parameters is an error, not a guess."""
    if bijection_case.param_shape == ():
        pytest.skip("a parameterless map is defined on every shape")
    b = bijection_case.build()
    incompatible = (bijection_case.param_shape[-1] + 1,)

    with pytest.raises(ValueError):
        b.forward_shape(incompatible)
    with pytest.raises(ValueError):
        b.inverse_shape(incompatible)


def test_shape_methods_take_no_arrays(bijection_case: BijectionCase):
    r"""Shapes are compile-time metadata, so the answer must be plain ``int``\ s.

    A tracer or a JAX scalar leaking out here would end up in a distribution's static
    fields, where it retraces on every call at best and is unhashable at worst.
    """
    b = bijection_case.build()
    x_shape = (2,) + bijection_case.param_shape

    for shape in (b.forward_shape(x_shape), b.inverse_shape(x_shape)):
        assert isinstance(shape, tuple)
        assert all(type(dim) is int for dim in shape)


# ---------------------------------------------------------------------------
# Closed forms
#
# The variant tests above check the log-Jacobians against autodiff of `forward` and
# `inverse`, which would happily agree with themselves if the maps were wrong. These
# check all four outputs against an independent NumPy reference.
# ---------------------------------------------------------------------------


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


@pytest.mark.parametrize(("loc", "scale"), [(0.0, 1.0), (1.0, 2.0), (2.5, -3.0)])
def test_scalar_affine_closed_form(loc: float, scale: float):
    x = np.linspace(-5.0, 5.0, 33)
    b = ScalarAffine(loc, scale)

    y, ldj = b.forward(jnp.asarray(x))
    inverse, inverse_ldj = b.inverse(jnp.asarray(x))

    assert_allclose(y, loc + scale * x, rtol=RTOL, atol=ATOL)
    assert_allclose(ldj, np.full_like(x, np.log(np.abs(scale))), rtol=RTOL, atol=ATOL)
    assert_allclose(inverse, (x - loc) / scale, rtol=RTOL, atol=ATOL)
    assert_allclose(
        inverse_ldj, np.full_like(x, -np.log(np.abs(scale))), rtol=RTOL, atol=ATOL
    )


@pytest.mark.parametrize("loc", [0.0, 3.0, -1e4])
def test_scalar_loc_closed_form(loc: float):
    x = np.linspace(-5.0, 5.0, 33)
    b = ScalarLoc(loc)

    y, ldj = b.forward(jnp.asarray(x))
    inverse, inverse_ldj = b.inverse(jnp.asarray(x))

    assert_allclose(y, loc + x, rtol=RTOL, atol=ATOL)
    assert_allclose(ldj, np.zeros_like(x), atol=0.0)
    assert_allclose(inverse, x - loc, rtol=RTOL, atol=ATOL)
    assert_allclose(inverse_ldj, np.zeros_like(x), atol=0.0)


@pytest.mark.parametrize("scale", [1.0, 2.0, -2.0, 1e-3])
def test_scalar_scale_closed_form(scale: float):
    x = np.linspace(-5.0, 5.0, 33)
    b = ScalarScale(scale)

    y, ldj = b.forward(jnp.asarray(x))
    inverse, inverse_ldj = b.inverse(jnp.asarray(x))

    assert_allclose(y, scale * x, rtol=RTOL, atol=ATOL)
    assert_allclose(ldj, np.full_like(x, np.log(np.abs(scale))), rtol=RTOL, atol=ATOL)
    assert_allclose(inverse, x / scale, rtol=RTOL, atol=ATOL)
    assert_allclose(
        inverse_ldj, np.full_like(x, -np.log(np.abs(scale))), rtol=RTOL, atol=ATOL
    )


def test_exp_closed_form():
    x = np.linspace(-10.0, 10.0, 33)
    b = Exp()

    y, ldj = b.forward(jnp.asarray(x))
    inverse, inverse_ldj = b.inverse(jnp.asarray(np.exp(x)))

    assert_allclose(y, np.exp(x), rtol=RTOL, atol=ATOL)
    assert_allclose(ldj, x, rtol=RTOL, atol=ATOL)
    assert_allclose(inverse, x, rtol=RTOL, atol=1e-4)
    assert_allclose(inverse_ldj, -x, rtol=RTOL, atol=1e-4)


def test_tanh_closed_form():
    x = np.linspace(-2.5, 2.5, 33)
    b = Tanh()

    y, ldj = b.forward(jnp.asarray(x))
    inverse, inverse_ldj = b.inverse(jnp.asarray(np.tanh(x)))

    assert_allclose(y, np.tanh(x), rtol=RTOL, atol=ATOL)
    assert_allclose(ldj, np.log1p(-(np.tanh(x) ** 2)), rtol=RTOL, atol=ATOL)
    assert_allclose(inverse, x, rtol=RTOL, atol=1e-4)
    assert_allclose(inverse_ldj, -np.log1p(-(np.tanh(x) ** 2)), rtol=RTOL, atol=1e-4)


def test_sigmoid_closed_form():
    x = np.linspace(-5.0, 5.0, 33)
    b = Sigmoid()
    s = _sigmoid(x)

    y, ldj = b.forward(jnp.asarray(x))
    inverse, inverse_ldj = b.inverse(jnp.asarray(s))

    assert_allclose(y, s, rtol=RTOL, atol=ATOL)
    assert_allclose(ldj, np.log(s * (1.0 - s)), rtol=RTOL, atol=ATOL)
    assert_allclose(inverse, x, rtol=RTOL, atol=1e-4)
    assert_allclose(inverse_ldj, -np.log(s * (1.0 - s)), rtol=RTOL, atol=1e-4)


def test_softplus_closed_form():
    x = np.linspace(-3.0, 5.0, 33)
    b = Softplus()
    y_ref = np.log1p(np.exp(x))

    y, ldj = b.forward(jnp.asarray(x))
    inverse, inverse_ldj = b.inverse(jnp.asarray(y_ref))

    assert_allclose(y, y_ref, rtol=RTOL, atol=ATOL)
    assert_allclose(ldj, np.log(_sigmoid(x)), rtol=RTOL, atol=ATOL)
    assert_allclose(inverse, x, rtol=RTOL, atol=1e-4)
    assert_allclose(inverse_ldj, -np.log(_sigmoid(x)), rtol=RTOL, atol=1e-4)


@pytest.mark.parametrize("exponent", [2.0, 3.0, 0.5, 1.0, -1.0, -2.5])
def test_power_closed_form(exponent: float):
    x = np.linspace(0.5, 3.0, 33)
    b = Power(exponent)
    ldj_ref = np.log(np.abs(exponent)) + (exponent - 1.0) * np.log(x)

    y, ldj = b.forward(jnp.asarray(x))
    inverse, inverse_ldj = b.inverse(jnp.asarray(x**exponent))

    assert_allclose(y, x**exponent, rtol=RTOL, atol=ATOL)
    assert_allclose(ldj, ldj_ref, rtol=RTOL, atol=ATOL)
    assert_allclose(inverse, x, rtol=RTOL, atol=1e-4)
    assert_allclose(inverse_ldj, -ldj_ref, rtol=RTOL, atol=1e-4)


@pytest.mark.parametrize(
    ("bijection", "domain"),
    [
        (ScalarAffine(), (-5.0, 5.0)),
        (ScalarLoc(), (-5.0, 5.0)),
        (ScalarScale(), (-5.0, 5.0)),
        # `Power(1.)`'s log-Jacobian is written as `log|n y / x|`, which is
        # `0 / 0` at the origin, so it is only the identity on its actual domain.
        (Power(1.0), (0.5, 3.0)),
    ],
)
def test_identity_like_bijections_are_identities(
    bijection: Bijection, domain: tuple[float, float]
):
    """The default constructions that are mathematically the identity really are."""
    x = jnp.linspace(*domain, 33)

    y, ldj = bijection.forward(x)
    inverse, inverse_ldj = bijection.inverse(x)

    assert_allclose(y, x, rtol=RTOL, atol=ATOL)
    assert_allclose(ldj, jnp.zeros_like(x), atol=1e-6)
    assert_allclose(inverse, x, rtol=RTOL, atol=ATOL)
    assert_allclose(inverse_ldj, jnp.zeros_like(x), atol=1e-6)


# ---------------------------------------------------------------------------
# Monotonicity
#
# A diagonal map is a bijection on an interval exactly when it is strictly monotone
# there, so this is the defining property rather than a nicety.
# ---------------------------------------------------------------------------


def test_forward_is_strictly_monotone(bijection_case: BijectionCase):
    low, high = bijection_case.domain
    x = jnp.linspace(low, high, 257)
    if bijection_case.param_shape:
        x = jnp.expand_dims(x, tuple(range(1, len(bijection_case.param_shape) + 1)))

    y = bijection_case.build().forward(x)[0]
    steps = jnp.diff(y, axis=0)

    # Per batch element: parameters such as `scale=[1., 2., -3.]` make the map
    # increasing in some components and decreasing in others, which is still a
    # bijection. What is forbidden is a component that turns around.
    increasing = jnp.all(steps > 0.0, axis=0)
    decreasing = jnp.all(steps < 0.0, axis=0)

    assert jnp.all(increasing | decreasing), (
        "forward is not strictly monotone on its stated domain"
    )


def test_inverse_is_strictly_monotone(bijection_case: BijectionCase):
    b = bijection_case.build()
    low, high = bijection_case.domain
    x = jnp.linspace(low, high, 257)
    if bijection_case.param_shape:
        x = jnp.expand_dims(x, tuple(range(1, len(bijection_case.param_shape) + 1)))

    steps = jnp.diff(inverse_value(b)(forward_value(b)(x)), axis=0)

    assert jnp.all(steps > 0.0)


# ---------------------------------------------------------------------------
# Numerical stability
#
# The stable formulas are the whole reason these classes do not simply differentiate
# `forward`; the naive expressions underflow to `-inf` in the tails.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bijection", [Tanh(), Sigmoid(), Softplus(), Exp()])
def test_log_jacobian_is_finite_in_the_tails(bijection: Bijection):
    x = jnp.asarray([-60.0, -30.0, -10.0, 0.0, 10.0, 30.0, 60.0])

    ldj = bijection.forward(x)[1]

    assert jnp.all(jnp.isfinite(ldj))


@pytest.mark.parametrize("bijection", [Tanh(), Sigmoid(), Softplus()])
def test_log_jacobian_gradient_is_finite_in_the_tails(bijection: Bijection):
    """A saturated bijection must not hand back a ``nan`` gradient.

    ``tanh``/``sigmoid`` saturate to within ``float32`` resolution of their asymptote
    well before ``x == 60``, at which point a formula written in terms of ``y`` rather
    than ``x`` produces ``log(0)`` and then a ``nan`` gradient.
    """

    def total(x: Array) -> Array:
        return jnp.sum(bijection.forward(x)[1])

    grad = jax.grad(total)(jnp.asarray([-60.0, -30.0, 0.0, 30.0, 60.0]))

    assert jnp.all(jnp.isfinite(grad))


def test_forward_gradient_is_finite(bijection_case: BijectionCase):
    b = bijection_case.build()
    x = bijection_case.sample(jrd.PRNGKey(5), (8,))

    grad = jax.grad(lambda v: jnp.sum(forward_value(b)(v)))(x)

    assert jnp.all(jnp.isfinite(grad))


def test_gradient_flows_to_parameters(bijection_case: BijectionCase):
    """The parameters must be differentiable, otherwise the bijection cannot train."""
    if not bijection_case.params:
        pytest.skip("no parameters to differentiate")
    x = bijection_case.sample(jrd.PRNGKey(6), (8,))

    def total(params: dict) -> Array:
        b = bijection_case.bijection(**params, **bijection_case.static)  # pyright: ignore
        y, ldj = b.forward(x)
        return jnp.sum(y + ldj)

    params = {k: jnp.asarray(v) for k, v in bijection_case.params.items()}
    grads = jax.grad(total)(params)

    for name, grad in grads.items():
        assert jnp.shape(grad) == jnp.shape(params[name])
        assert jnp.all(jnp.isfinite(grad)), f"non-finite gradient for {name!r}"


def test_parameter_gradient_matches_finite_differences(bijection_case: BijectionCase):
    if not bijection_case.params:
        pytest.skip("no parameters to differentiate")
    x = bijection_case.sample(jrd.PRNGKey(7), (8,))

    def total(*args) -> Array:
        b = bijection_case.bijection(*args, **bijection_case.static)  # pyright: ignore
        return jnp.sum(b.forward(x)[0])

    values = [jnp.asarray(v) for v in bijection_case.params.values()]
    eps = 1e-3
    for i, name in enumerate(bijection_case.params):
        scale = float(jnp.max(jnp.abs(values[i]))) or 1.0
        step = eps * scale
        actual = jnp.sum(jax.grad(total, i)(*values))
        lhs = [v if j != i else v - step for j, v in enumerate(values)]
        rhs = [v if j != i else v + step for j, v in enumerate(values)]
        expected = (total(*rhs) - total(*lhs)) / (2.0 * step)

        assert_allclose(
            actual, expected, rtol=1e-2, atol=1e-2 * max(scale, 1.0), err_msg=name
        )


# ---------------------------------------------------------------------------
# Pytree integrity
#
# A bijection is an `eqx.Module`, i.e. a pytree. Anything JAX cannot treat as a leaf
# makes the module unusable as a `jit` argument/result or as a control-flow operand.
# ---------------------------------------------------------------------------


def test_pytree_leaves_are_jax_types(bijection_case: BijectionCase):
    b = bijection_case.build()

    for leaf in jax.tree_util.tree_leaves(b):
        assert eqx.is_array(leaf), (
            f"{type(leaf).__name__} is not a valid pytree leaf for JAX"
        )


def test_parameterless_bijections_have_no_leaves():
    """``Exp``/``Tanh``/``Sigmoid``/``Softplus`` carry no state, so they flatten empty.

    A stray leaf here would silently make them retraced per instance.
    """
    for b in (Exp(), Tanh(), Sigmoid(), Softplus()):
        assert jax.tree_util.tree_leaves(b) == []


def test_survives_jit_boundary(bijection_case: BijectionCase):
    b = bijection_case.build()
    x = bijection_case.sample(jrd.PRNGKey(0), (4,))

    out = jax.jit(lambda m: m)(b)

    assert type(out) is type(b)
    chex.assert_trees_all_close(out.forward(x), b.forward(x), rtol=RTOL, atol=ATOL)


def test_flatten_unflatten_roundtrip(bijection_case: BijectionCase):
    b = bijection_case.build()
    x = bijection_case.sample(jrd.PRNGKey(0), (4,))

    leaves, treedef = jax.tree_util.tree_flatten(b)
    rebuilt = jax.tree_util.tree_unflatten(treedef, leaves)

    assert type(rebuilt) is type(b)
    chex.assert_trees_all_close(rebuilt.forward(x), b.forward(x), rtol=RTOL, atol=ATOL)


def test_usable_as_cond_operand(bijection_case: BijectionCase):
    b = bijection_case.build()
    x = bijection_case.sample(jrd.PRNGKey(0), (4,))

    taken = jax.lax.cond(True, lambda m: m.forward(x), lambda m: m.forward(x), b)

    chex.assert_trees_all_close(taken, b.forward(x), rtol=RTOL, atol=ATOL)


def test_usable_as_scan_carry(bijection_case: BijectionCase):
    """The bijection crosses the trace boundary twice as a ``scan`` carry.

    The stacked output doubles as a check that the returned pair is itself a pytree,
    since ``scan`` has to stack it.
    """
    b = bijection_case.build()
    xs = bijection_case.sample(jrd.PRNGKey(0), (4,))

    _, ys = jax.lax.scan(lambda carry, x: (carry, carry.forward(x)), b, xs)

    chex.assert_trees_all_close(ys, b.forward(xs), rtol=RTOL, atol=ATOL)


# ---------------------------------------------------------------------------
# Consistency across transformations
# ---------------------------------------------------------------------------


def test_jit_matches_eager(bijection_case: BijectionCase):
    b = bijection_case.build()
    x = bijection_case.sample(jrd.PRNGKey(0), (16,))

    chex.assert_trees_all_close(
        jax.jit(lambda v: b.forward(v))(x), b.forward(x), rtol=RTOL
    )
    chex.assert_trees_all_close(
        jax.jit(lambda v: b.inverse(v))(x), b.inverse(x), rtol=RTOL
    )


def test_supported_jit_entry_points_agree(bijection_case: BijectionCase):
    """The three ways to jit a bijection method must agree.

    ``jax.jit(b.forward)`` is deliberately absent: jitting a *bound* method makes JAX
    hash it, which hashes the module and therefore its array fields. Close over the
    bijection, use ``eqx.filter_jit``, or pass it as an explicit argument instead.
    """
    b = bijection_case.build()
    x = bijection_case.sample(jrd.PRNGKey(0), (8,))
    expected = b.forward(x)

    chex.assert_trees_all_close(jax.jit(lambda v: b.forward(v))(x), expected, rtol=RTOL)
    chex.assert_trees_all_close(eqx.filter_jit(b.forward)(x), expected, rtol=RTOL)
    chex.assert_trees_all_close(jax.jit(type(b).forward)(b, x), expected, rtol=RTOL)


def test_vmap_matches_loop(bijection_case: BijectionCase):
    b = bijection_case.build()
    xs = bijection_case.sample(jrd.PRNGKey(0), (8,))

    batched = jax.vmap(b.forward)(xs)
    looped = [b.forward(x) for x in xs]

    chex.assert_trees_all_close(
        batched,
        (jnp.stack([y for y, _ in looped]), jnp.stack([ldj for _, ldj in looped])),
        rtol=RTOL,
        atol=ATOL,
    )


def test_vmap_over_parameters(bijection_case: BijectionCase):
    """Mapping over a batch of parameters must agree with a Python loop.

    This is how an ensemble of flows is evaluated, and it is the one place where the
    module itself, rather than the data, is the mapped axis.
    """
    if not bijection_case.params:
        pytest.skip("no parameters to map over")
    x = bijection_case.sample(jrd.PRNGKey(0))
    stacked = {
        k: jnp.stack([jnp.asarray(v) * s for s in (1.0, 2.0)])
        for k, v in bijection_case.params.items()
    }

    def forward(params: dict) -> tuple[Array, Array]:
        b = bijection_case.bijection(**params, **bijection_case.static)  # pyright: ignore
        return b.forward(x)

    batched = jax.vmap(forward)(stacked)
    looped = [forward({k: v[i] for k, v in stacked.items()}) for i in range(2)]

    chex.assert_trees_all_close(
        batched,
        (jnp.stack([y for y, _ in looped]), jnp.stack([ldj for _, ldj in looped])),
        rtol=RTOL,
        atol=ATOL,
    )


def test_grad_matches_jit_of_grad(bijection_case: BijectionCase):
    b = bijection_case.build()
    x = bijection_case.sample(jrd.PRNGKey(0), (8,))

    def total(v: Array) -> Array:
        y, ldj = b.forward(v)
        return jnp.sum(y + ldj)

    assert_allclose(
        jax.jit(jax.grad(total))(x), jax.grad(total)(x), rtol=RTOL, atol=ATOL
    )


# ---------------------------------------------------------------------------
# Tracer leaks
# ---------------------------------------------------------------------------


def test_tracer_leak_checker_is_armed():
    """Positive control for the leak tests below.

    ``jax.check_tracer_leaks`` is a no-op unless it is actually able to observe an
    escaping tracer. Without this test the leak tests would keep passing even if the
    checker silently stopped detecting anything.
    """
    escaped = []

    with pytest.raises(Exception, match="Leaked trace"):  # noqa: B017
        with jax.check_tracer_leaks():
            jax.jit(lambda x: (escaped.append(x), x)[1])(jnp.array(1.0))


def test_no_tracer_leak_when_constructed_under_jit(bijection_case: BijectionCase):
    """``__check_init__`` inspects the parameters, so it is a plausible place to strand
    a tracer when the bijection is built from traced values.
    """
    if not bijection_case.params:
        pytest.skip("nothing to trace through the constructor")
    params = {k: jnp.asarray(v) for k, v in bijection_case.params.items()}

    with jax.check_tracer_leaks():
        jax.jit(
            lambda p: bijection_case.bijection(**p, **bijection_case.static)  # pyright: ignore
        )(params)


def test_no_tracer_leak_forward(bijection_case: BijectionCase):
    b = bijection_case.build()
    x = bijection_case.sample(jrd.PRNGKey(0), (4,))

    with jax.check_tracer_leaks():
        jax.jit(lambda v: b.forward(v))(x)


def test_no_tracer_leak_inverse(bijection_case: BijectionCase):
    b = bijection_case.build()
    y = forward_value(b)(bijection_case.sample(jrd.PRNGKey(0), (4,)))

    with jax.check_tracer_leaks():
        jax.jit(lambda v: b.inverse(v))(y)


def test_no_tracer_leak_under_vmap(bijection_case: BijectionCase):
    b = bijection_case.build()
    xs = bijection_case.sample(jrd.PRNGKey(0), (4,))

    with jax.check_tracer_leaks():
        jax.vmap(b.forward)(xs)


def test_no_tracer_leak_under_grad(bijection_case: BijectionCase):
    b = bijection_case.build()
    x = bijection_case.sample(jrd.PRNGKey(0), (4,))

    with jax.check_tracer_leaks():
        jax.grad(lambda v: jnp.sum(forward_value(b)(v)))(x)


def test_no_tracer_leak_under_scan(bijection_case: BijectionCase):
    b = bijection_case.build()
    xs = bijection_case.sample(jrd.PRNGKey(0), (4,))

    with jax.check_tracer_leaks():
        jax.lax.scan(lambda carry, x: (carry, carry.forward(x)), b, xs)


# ---------------------------------------------------------------------------
# Composition
#
# Bijections exist to be stacked, so the identities a stack relies on are worth
# pinning down directly.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("outer", "inner", "domain"),
    [
        (Exp(), ScalarAffine(1.0, 2.0), (-3.0, 3.0)),
        (Sigmoid(), ScalarAffine(-0.5, 3.0), (-3.0, 3.0)),
        (ScalarAffine(2.0, -1.5), Tanh(), (-2.0, 2.0)),
        (Power(2.0), Softplus(), (-2.0, 3.0)),
        (Tanh(), ScalarScale(0.5), (-4.0, 4.0)),
    ],
)
def test_composition_roundtrips_and_adds_log_jacobians(
    outer: Bijection, inner: Bijection, domain: tuple[float, float]
):
    x = jnp.linspace(*domain, 65)
    mid, inner_ldj = inner.forward(x)
    y, outer_ldj = outer.forward(mid)

    mid_back, outer_inverse_ldj = outer.inverse(y)
    x_back, inner_inverse_ldj = inner.inverse(mid_back)

    assert_allclose(x_back, x, rtol=1e-3, atol=1e-4)

    composed = lambda v: forward_value(outer)(forward_value(inner)(v))
    total = inner_ldj + outer_ldj
    expected = jnp.log(jnp.abs(elementwise_derivative(composed, x)))

    assert_allclose(total, expected, rtol=1e-3, atol=1e-4)
    # Unstacking the composition subtracts exactly what stacking it added.
    assert_allclose(outer_inverse_ldj + inner_inverse_ldj, -total, rtol=1e-3, atol=1e-4)


def test_affine_agrees_with_loc_then_scale():
    """``ScalarAffine`` must be exactly ``ScalarLoc`` after ``ScalarScale``."""
    x = jnp.linspace(-5.0, 5.0, 65)
    loc, scale = -1.25, 2.5
    affine = ScalarAffine(loc, scale)
    scale_only, loc_only = ScalarScale(scale), ScalarLoc(loc)

    y, ldj = affine.forward(x)
    scaled, scaled_ldj = scale_only.forward(x)
    shifted, shifted_ldj = loc_only.forward(scaled)

    assert_allclose(y, shifted, rtol=RTOL, atol=ATOL)
    assert_allclose(ldj, scaled_ldj + shifted_ldj, rtol=RTOL, atol=ATOL)
    assert_allclose(
        affine.inverse(x)[0],
        scale_only.inverse(loc_only.inverse(x)[0])[0],
        rtol=RTOL,
        atol=ATOL,
    )


def test_sigmoid_is_shifted_scaled_tanh():
    """``sigmoid(x) == (tanh(x / 2) + 1) / 2``, an identity a bad ``Sigmoid`` breaks."""
    x = jnp.linspace(-5.0, 5.0, 65)

    assert_allclose(
        Sigmoid().forward(x)[0],
        0.5 * (Tanh().forward(0.5 * x)[0] + 1.0),
        rtol=RTOL,
        atol=ATOL,
    )


def test_power_one_over_exponent_is_the_inverse():
    """``Power(n).forward`` and ``Power(1 / n).forward`` must be mutual inverses."""
    x = jnp.linspace(0.5, 3.0, 65)

    assert_allclose(
        Power(0.5).forward(Power(2.0).forward(x)[0])[0], x, rtol=RTOL, atol=1e-4
    )


# ---------------------------------------------------------------------------
# Chain
#
# `Chain` is the composition above made into a bijection of its own, so the reference
# for almost everything here is the hand written composition: whatever a loop over the
# members produces is by definition what the chain has to produce.
# ---------------------------------------------------------------------------


def compose_forward(
    bijections: tuple[Bijection, ...], value: Array
) -> tuple[Array, Array]:
    """The chain done by hand, left to right, as the reference for ``Chain.forward``."""
    total = None
    for b in bijections:
        value, ldj = b.forward(value)
        total = ldj if total is None else total + ldj
    assert total is not None
    return value, total


def compose_inverse(
    bijections: tuple[Bijection, ...], value: Array
) -> tuple[Array, Array]:
    """The same, right to left, as the reference for ``Chain.inverse``."""
    total = None
    for b in reversed(bijections):
        value, ldj = b.inverse(value)
        total = ldj if total is None else total + ldj
    assert total is not None
    return value, total


def test_chain_forward_matches_manual_composition(chain_case: ChainCase):
    x = chain_case.sample(jrd.PRNGKey(0), (16,))

    chex.assert_trees_all_close(
        chain_case.build().forward(x),
        compose_forward(chain_case.bijections, x),
        rtol=RTOL,
        atol=ATOL,
    )


def test_chain_inverse_matches_manual_composition(chain_case: ChainCase):
    c = chain_case.build()
    y = c.forward(chain_case.sample(jrd.PRNGKey(1), (16,)))[0]

    chex.assert_trees_all_close(
        c.inverse(y), compose_inverse(chain_case.bijections, y), rtol=RTOL, atol=ATOL
    )


def test_chain_applies_its_members_in_order():
    """``Chain((f, g)).forward`` is ``g(f(x))``, not ``f(g(x))``.

    The two orders agree on far more inputs than one would like -- they agree exactly
    whenever the members commute -- so the order is pinned down here with a pair that
    does not commute, and against a hand computed number rather than against another
    composition that could share the mistake.
    """
    shift_then_scale = Chain((ScalarLoc(1.0), ScalarScale(2.0)))
    scale_then_shift = Chain((ScalarScale(2.0), ScalarLoc(1.0)))
    x = jnp.asarray(3.0)

    # 2 * (3 + 1) == 8, as against 2 * 3 + 1 == 7.
    assert_allclose(shift_then_scale.forward(x)[0], 8.0, rtol=RTOL, atol=ATOL)
    assert_allclose(scale_then_shift.forward(x)[0], 7.0, rtol=RTOL, atol=ATOL)
    # `inverse` has to undo the members in the opposite order, or it inverts a
    # different map: (8 / 2) - 1 == 3.
    assert_allclose(shift_then_scale.inverse(jnp.asarray(8.0))[0], 3.0, atol=ATOL)
    assert_allclose(scale_then_shift.inverse(jnp.asarray(7.0))[0], 3.0, atol=ATOL)


def test_chain_roundtrips(chain_case: ChainCase):
    """``inverse`` undoes ``forward``, log-Jacobian included."""
    c = chain_case.build()
    x = chain_case.sample(jrd.PRNGKey(2), (16,))

    y, ldj = c.forward(x)
    recovered, inverse_ldj = c.inverse(y)

    chex.assert_trees_all_close(recovered, x, rtol=RTOL, atol=ATOL)
    chex.assert_trees_all_close(ldj + inverse_ldj, jnp.zeros_like(x), atol=CANCEL_ATOL)


def test_chain_inverse_forward_roundtrip(chain_case: ChainCase):
    """Starting from the codomain catches an ``inverse`` that is a left inverse only."""
    c = chain_case.build()
    y = c.forward(chain_case.sample(jrd.PRNGKey(3), (16,)))[0]

    x, inverse_ldj = c.inverse(y)
    recovered, ldj = c.forward(x)

    chex.assert_trees_all_close(recovered, y, rtol=RTOL, atol=ATOL)
    chex.assert_trees_all_close(inverse_ldj + ldj, jnp.zeros_like(y), atol=CANCEL_ATOL)


def test_chain_log_jacobian_matches_autodiff(chain_case: ChainCase):
    """The summed log-Jacobian must equal the one autodiff computes for the whole map.

    This is the chain rule itself under test: summing the members' log-determinants is
    only the composition's log-determinant because the members are diagonal maps.
    """
    c = chain_case.build()
    x = chain_case.sample(jrd.PRNGKey(4), (16,))

    expected = jnp.log(jnp.abs(elementwise_derivative(forward_value(c), x)))
    assert_allclose(c.forward(x)[1], expected, rtol=RTOL, atol=ATOL)


def test_chain_inverse_log_jacobian_matches_autodiff(chain_case: ChainCase):
    c = chain_case.build()
    y = c.forward(chain_case.sample(jrd.PRNGKey(5), (16,)))[0]

    expected = jnp.log(jnp.abs(elementwise_derivative(inverse_value(c), y)))
    assert_allclose(c.inverse(y)[1], expected, rtol=RTOL, atol=1e-4)


def test_chain_of_one_is_its_member(chain_case: ChainCase):
    """Wrapping a single bijection must change nothing at all."""
    member = chain_case.bijections[0]
    x = chain_case.sample(jrd.PRNGKey(6), (8,))

    chex.assert_trees_all_close(
        Chain((member,)).forward(x), member.forward(x), rtol=RTOL, atol=ATOL
    )


def test_chain_applies_every_member(chain_case: ChainCase):
    """The number of applications is the number of *members*.

    A chain that stepped over its array leaves rather than over its members would apply
    the wrong number of maps -- none at all when no member has a parameter -- which the
    reference composition below counts exactly.
    """
    n = len(chain_case.bijections)
    step = ScalarLoc(0.25)
    x = jnp.linspace(-1.0, 1.0, 17)

    y, ldj = Chain((step,) * n).forward(x)

    assert_allclose(y, x + 0.25 * n, rtol=RTOL, atol=ATOL)
    assert_allclose(ldj, jnp.zeros_like(x), atol=0.0)


def test_chain_of_parameterless_members_is_not_the_identity():
    """A chain whose members carry no array leaf at all must still apply them.

    ``Tanh``/``Sigmoid`` flatten to no leaves, so this is the case where an
    implementation driven by the chain's leaves has nothing to iterate over and silently
    returns its input.
    """
    c = Chain((Tanh(), Sigmoid()))
    x = jnp.linspace(-2.0, 2.0, 33)

    y, ldj = c.forward(x)

    assert_allclose(y, _sigmoid(np.tanh(x)), rtol=RTOL, atol=ATOL)
    assert not jnp.allclose(y, x)
    assert not jnp.allclose(ldj, jnp.zeros_like(x))


def test_chain_is_associative():
    """Nesting must not change the map: the composition it denotes is the same one."""
    members = (ScalarScale(1.5), Tanh(), ScalarLoc(-0.5), Sigmoid())
    x = jnp.linspace(-2.0, 2.0, 33)

    flat = Chain(members)
    left = Chain((Chain(members[:2]), members[2], members[3]))
    right = Chain((members[0], Chain(members[1:])))
    nested = Chain((Chain(members[:2]), Chain(members[2:])))

    for other in (left, right, nested):
        chex.assert_trees_all_close(other.forward(x), flat.forward(x), rtol=RTOL)
        chex.assert_trees_all_close(other.inverse(x), flat.inverse(x), rtol=RTOL)


@pytest.mark.parametrize("prepend_shape", [(), (2,), (2, 3)])
def test_chain_preserves_shapes(chain_case: ChainCase, prepend_shape: tuple[int, ...]):
    c = chain_case.build()
    x = chain_case.sample(jrd.PRNGKey(0), prepend_shape)
    expected = prepend_shape + chain_case.param_shape

    y, ldj = c.forward(x)
    recovered, inverse_ldj = c.inverse(y)

    for output in (y, ldj, recovered, inverse_ldj):
        assert jnp.shape(output) == expected


@pytest.mark.parametrize("prepend_shape", [(), (2,), (2, 3)])
def test_chain_shape_methods_predict_the_composition(
    chain_case: ChainCase, prepend_shape: tuple[int, ...]
):
    """The shape is threaded through the members the way the value is."""
    c = chain_case.build()
    x = chain_case.sample(jrd.PRNGKey(0), prepend_shape)

    y = c.forward(x)[0]

    assert c.forward_shape(()) == chain_case.param_shape
    assert c.forward_shape(jnp.shape(x)) == jnp.shape(y)
    assert c.inverse_shape(jnp.shape(y)) == jnp.shape(c.inverse(y)[0])


def test_chain_shape_methods_propagate_a_members_refusal():
    """A chain is defined only where every one of its members is."""
    c = Chain((ScalarAffine(np.zeros(3), 1.0), Exp()))

    with pytest.raises(ValueError):
        c.forward_shape((4,))
    with pytest.raises(ValueError):
        c.inverse_shape((4,))


def test_chain_outputs_are_finite(chain_case: ChainCase):
    c = chain_case.build()
    x = chain_case.sample(jrd.PRNGKey(7), (16,))

    y, ldj = c.forward(x)
    recovered, inverse_ldj = c.inverse(y)

    chex.assert_tree_all_finite((y, ldj, recovered, inverse_ldj))


# ------------------------------- construction -------------------------------


@pytest.mark.parametrize(
    "bijections", INVALID_CHAINS, ids=[str(i) for i in range(len(INVALID_CHAINS))]
)
def test_chain_rejects_invalid_members(bijections: tuple):
    with pytest.raises(ValueError):
        Chain(bijections)


def test_chain_normalises_its_members_to_a_tuple():
    """A list and a tuple of the same members must be the same pytree.

    ``jit`` keys on the treedef, so a chain built from a list would be a different
    structure from an identical one built from a tuple and would retrace.
    """
    members = [ScalarScale(1.5), Tanh()]

    from_list = Chain(members)
    from_tuple = Chain(tuple(members))

    assert isinstance(from_list.bijections, tuple)
    assert jax.tree_util.tree_structure(from_list) == jax.tree_util.tree_structure(
        from_tuple
    )


def test_chain_subclasses_the_base_and_keeps_its_signatures():
    assert issubclass(Chain, Bijection)
    for name in ("forward", "inverse", "forward_shape", "inverse_shape"):
        assert inspect.signature(getattr(Chain, name)) == inspect.signature(
            getattr(Bijection, name)
        )


# ------------------------------ transformations -----------------------------


def test_chain_pytree_leaves_are_jax_types(chain_case: ChainCase):
    for leaf in jax.tree_util.tree_leaves(chain_case.build()):
        assert eqx.is_array(leaf)


def test_chain_survives_jit_boundary(chain_case: ChainCase):
    c = chain_case.build()
    x = chain_case.sample(jrd.PRNGKey(0), (4,))

    out = jax.jit(lambda m: m)(c)

    assert type(out) is Chain
    chex.assert_trees_all_close(out.forward(x), c.forward(x), rtol=RTOL, atol=ATOL)


def test_chain_jit_matches_eager(chain_case: ChainCase):
    c = chain_case.build()
    x = chain_case.sample(jrd.PRNGKey(0), (16,))

    chex.assert_trees_all_close(
        jax.jit(lambda v: c.forward(v))(x), c.forward(x), rtol=RTOL
    )
    chex.assert_trees_all_close(
        jax.jit(lambda v: c.inverse(v))(x), c.inverse(x), rtol=RTOL
    )


def test_chain_vmap_matches_loop(chain_case: ChainCase):
    c = chain_case.build()
    xs = chain_case.sample(jrd.PRNGKey(0), (8,))

    batched = jax.vmap(c.forward)(xs)
    looped = [c.forward(x) for x in xs]

    chex.assert_trees_all_close(
        batched,
        (jnp.stack([y for y, _ in looped]), jnp.stack([ldj for _, ldj in looped])),
        rtol=RTOL,
        atol=ATOL,
    )


def test_chain_usable_as_scan_carry(chain_case: ChainCase):
    c = chain_case.build()
    xs = chain_case.sample(jrd.PRNGKey(0), (4,))

    _, ys = jax.lax.scan(lambda carry, x: (carry, carry.forward(x)), c, xs)

    chex.assert_trees_all_close(ys, jax.vmap(c.forward)(xs), rtol=RTOL, atol=ATOL)


def test_chain_gradient_reaches_every_member():
    """Every member's parameters must receive a gradient.

    A chain that dropped a member would still round trip if the dropped one happened to
    be near the identity, but its parameters would have no gradient at all -- so this is
    what catches a member being skipped rather than mis-ordered.
    """
    c = Chain((ScalarAffine(0.5, 1.2), Tanh(), ScalarScale(0.8), ScalarLoc(0.1)))
    x = jnp.linspace(-1.0, 1.0, 17)

    def total(m: Chain) -> Array:
        y, ldj = m.forward(x)
        return jnp.sum(y + ldj)

    grads = eqx.filter_grad(total)(c)

    leaves = jax.tree_util.tree_leaves(eqx.filter(grads, eqx.is_array))
    assert len(leaves) == 4, "one gradient per parameter of the four members"
    for leaf in leaves:
        assert jnp.all(jnp.isfinite(leaf))
        assert jnp.any(leaf != 0.0), "a member received no gradient"


def test_chain_grad_matches_jit_of_grad(chain_case: ChainCase):
    c = chain_case.build()
    x = chain_case.sample(jrd.PRNGKey(0), (8,))

    def total(v: Array) -> Array:
        y, ldj = c.forward(v)
        return jnp.sum(y + ldj)

    assert_allclose(
        jax.jit(jax.grad(total))(x), jax.grad(total)(x), rtol=RTOL, atol=ATOL
    )


def test_chain_no_tracer_leak(chain_case: ChainCase):
    c = chain_case.build()
    x = chain_case.sample(jrd.PRNGKey(0), (4,))

    with jax.check_tracer_leaks():
        jax.jit(lambda v: c.forward(v))(x)
        jax.jit(lambda v: c.inverse(v))(c.forward(x)[0])
        jax.grad(lambda v: jnp.sum(forward_value(c)(v)))(x)


# ---------------------------------------------------------------------------
# Codomains
#
# `forward` feeding a constrained parameter is the entire point of `Exp`,
# `Sigmoid` and `Softplus`; a violated codomain corrupts whatever consumes it.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("bijection", "low", "high", "limit"),
    [
        (Exp(), 0.0, jnp.inf, 20.0),
        (Softplus(), 0.0, jnp.inf, 20.0),
        # `sigmoid`/`tanh` reach their upper asymptote *exactly* in `float32`,
        # at roughly `x == 17` and `x == 7`; the interval is chosen to stay inside
        # the range where the codomain is still representable as an open one.
        (Sigmoid(), 0.0, 1.0, 15.0),
        (Tanh(), -1.0, 1.0, 6.0),
    ],
)
def test_codomain_is_respected(
    bijection: Bijection, low: float, high: float, limit: float
):
    x = jnp.linspace(-limit, limit, 401)

    y = bijection.forward(x)[0]

    assert jnp.all(y > low), "forward left its codomain from below"
    assert jnp.all(y < high), "forward left its codomain from above"


@pytest.mark.parametrize(
    ("bijection", "value"), [(Sigmoid(), 40.0), (Tanh(), 40.0), (Tanh(), -40.0)]
)
def test_saturation_makes_the_inverse_infinite(bijection: Bijection, value: float):
    """Where ``forward`` hits the asymptote exactly, ``inverse`` of it is infinite.

    This is the edge of the usable domain, and pinning it down is what stops a caller
    assuming ``inverse(forward(x)) == x`` holds unconditionally. Note the asymmetry:
    ``sigmoid(-40)`` is a perfectly good subnormal-free ``float32``, so only the upper
    tail saturates, while ``tanh`` saturates at both ends.
    """
    y = bijection.forward(jnp.asarray(value))[0]

    assert jnp.isinf(bijection.inverse(y)[0])


# ---------------------------------------------------------------------------
# Abstract contract
# ---------------------------------------------------------------------------


def test_base_class_raises_not_implemented():
    b = Bijection()
    value = jnp.asarray(0.5)

    with pytest.raises(NotImplementedError):
        b.forward(value)
    with pytest.raises(NotImplementedError):
        b.inverse(value)


def test_every_bijection_subclasses_the_base(bijection_case: BijectionCase):
    assert issubclass(bijection_case.bijection, Bijection)
    assert isinstance(bijection_case.build(), eqx.Module)


def test_methods_return_a_value_and_a_log_jacobian(bijection_case: BijectionCase):
    """Both directions hand back exactly the pair ``(value, log-Jacobian)``."""
    b = bijection_case.build()
    x = bijection_case.sample(jrd.PRNGKey(0), (4,))

    for out in (b.forward(x), b.inverse(forward_value(b)(x))):
        assert isinstance(out, tuple)
        assert len(out) == 2


def test_subclasses_keep_the_base_signatures(bijection_case: BijectionCase):
    """A subclass that renames or reorders arguments breaks every generic caller."""
    cls = bijection_case.bijection

    for name in ("forward", "inverse"):
        assert inspect.signature(getattr(cls, name)) == inspect.signature(
            getattr(Bijection, name)
        ), f"{cls.__name__}.{name} does not match the base signature"


# ---------------------------------------------------------------------------
# Domain and codomain
#
# The two constraints say where a bijection is a bijection, and their `event_dim`
# says how much of an argument is one point of it -- which is what the shape of the
# log-determinant is read off, here and in everything downstream.
# ---------------------------------------------------------------------------


def test_domain_and_codomain_are_constraints(bijection_case: BijectionCase):
    b = bijection_case.build()

    assert isinstance(b.domain, Constraint)
    assert isinstance(b.codomain, Constraint)


def test_the_map_takes_its_domain_into_its_codomain(bijection_case: BijectionCase):
    """The constraints have to describe the map that is actually implemented."""
    b = bijection_case.build()
    x = bijection_case.sample(jrd.PRNGKey(0), (16,))

    y = b.forward(x)[0]
    recovered = b.inverse(y)[0]

    assert jnp.all(b.domain(x))
    assert jnp.all(b.codomain(y))
    assert jnp.all(b.domain(recovered))


def test_an_elementwise_map_has_no_event(bijection_case: BijectionCase):
    """These are all elementwise, so the log-determinant has the argument's own shape.

    A non-zero ``event_dim`` here would tell every caller to reduce over axes that this
    map returns one number per component of.
    """
    b = bijection_case.build()
    x = bijection_case.sample(jrd.PRNGKey(1), (4,))

    assert b.domain.event_dim == 0
    assert b.codomain.event_dim == 0
    assert jnp.shape(b.forward(x)[1]) == jnp.shape(x)


@pytest.mark.parametrize(
    ("bijection", "domain", "codomain"),
    [
        (ScalarAffine(1.0, 2.0), constraints.real, constraints.real),
        (ScalarLoc(1.0), constraints.real, constraints.real),
        (ScalarScale(2.0), constraints.real, constraints.real),
        (Exp(), constraints.real, constraints.positive),
        (Softplus(), constraints.real, constraints.positive),
        (Sigmoid(), constraints.real, constraints.unit_interval),
        (Power(2.0), constraints.positive, constraints.positive),
    ],
)
def test_domain_and_codomain_are_what_the_map_is(
    bijection: Bijection, domain: Constraint | None, codomain: Constraint | None
):
    if domain is not None:
        assert bijection.domain is domain
    if codomain is not None:
        assert bijection.codomain is codomain


def test_tanh_codomain_is_the_open_unit_interval():
    """Built from its bounds rather than being a singleton, so it is checked by
    value.
    """
    b = Tanh()

    assert jnp.all(b.codomain(jnp.array([-0.9, 0.0, 0.9])))
    assert not jnp.any(b.codomain(jnp.array([-1.5, 1.5])))


# ---------------------------------------------------------------------------
# Box
#
# The map is `Sigmoid` followed by the affine map onto the box, and the round trips
# and log-determinants above already hold it to that. What is pinned here is what the
# class is *for*: the box is the codomain without any claim having to be made, and the
# bounds are configuration rather than leaves.
# ---------------------------------------------------------------------------


def test_box_codomain_is_the_open_box():
    """Open at both ends: the sigmoid never reaches either, so a value on an end has no
    preimage and must not be admitted to the density.
    """
    b = Box(np.array([-1.0, 2.0]), np.array([1.0, 5.0]))

    assert isinstance(b.codomain, constraints.open_interval)
    assert b.domain is constraints.real
    assert jnp.all(b.codomain(jnp.array([[-0.9, 2.1], [0.0, 4.9]])))
    # Elementwise, so one component out is one `False` in the row and the point is
    # out of the box.
    outside = b.codomain(jnp.array([[-1.0, 3.0], [0.0, 5.0], [1.5, 3.0]]))
    assert not jnp.any(jnp.all(outside, axis=-1))


def test_box_is_sigmoid_then_the_claimed_affine():
    """The chain a box stands in for, with the claim it makes so easy to forget."""
    low, high = np.array([-1.0, 2.0]), np.array([1.0, 5.0])
    b = Box(low, high)
    chain = Chain((
        Sigmoid(),
        ScalarAffine(low, high - low, domain=constraints.open_interval(0.0, 1.0)),
    ))
    x = jrd.normal(jrd.PRNGKey(0), (16, 2)) * 3.0

    y, ldj = b.forward(x)
    expected_y, expected_ldj = chain.forward(x)
    assert_allclose(y, expected_y, rtol=RTOL, atol=ATOL)
    assert_allclose(ldj, expected_ldj, rtol=RTOL, atol=ATOL)

    x_back, inverse_ldj = b.inverse(y)
    expected_x, expected_inverse_ldj = chain.inverse(y)
    assert_allclose(x_back, expected_x, rtol=RTOL, atol=ATOL)
    assert_allclose(inverse_ldj, expected_inverse_ldj, rtol=RTOL, atol=ATOL)
    assert eqx.tree_equal(b.codomain, chain.codomain)


def test_box_holds_its_bounds_statically():
    """No leaf at all: nothing for a fit, a prior or an optimiser's decay to move.

    And since the bounds are in the treedef, two boxes on the same bounds are one
    compilation and a box on other bounds is another.
    """
    b = Box(np.array([-1.0, 2.0]), np.array([1.0, 5.0]))
    x = jrd.normal(jrd.PRNGKey(1), (8, 2))
    traces = 0

    assert jax.tree.leaves(b) == []
    assert eqx.tree_equal(b, Box([-1.0, 2.0], [1.0, 5.0]))
    assert hash(b) == hash(Box([-1.0, 2.0], [1.0, 5.0]))

    @eqx.filter_jit
    def evaluate(bb: Box, xx: Array) -> Array:
        nonlocal traces
        traces += 1
        return bb.forward(xx)[0]

    evaluate(b, x)
    evaluate(Box([-1.0, 2.0], [1.0, 5.0]), x)
    assert traces == 1
    evaluate(Box([-1.0, 2.0], [1.0, 6.0]), x)
    assert traces == 2


def test_box_refuses_traced_bounds():
    """A bound has to be a number at construction, since a static field holds no
    tracer.
    """
    with pytest.raises(ValueError, match="configuration"):
        jax.jit(lambda low: Box(low, 1.0).forward(0.0)[0])(0.0)


def test_box_bounds_broadcast_against_the_argument():
    """A scalar pair is one interval for every component; a pair per component is one
    box.
    """
    scalar = Box(-1.0, 1.0)
    per_component = Box(np.array([-1.0, -1.0, -1.0]), np.array([1.0, 1.0, 1.0]))
    x = jrd.normal(jrd.PRNGKey(2), (4, 3))

    assert scalar.forward_shape((4, 3)) == (4, 3)
    assert per_component.forward_shape((3,)) == (3,)
    assert per_component.forward_shape((4, 3)) == (4, 3)
    assert_allclose(
        scalar.forward(x)[0], per_component.forward(x)[0], rtol=0.0, atol=0.0
    )
    with pytest.raises(ValueError):
        per_component.forward_shape((4, 2))


def test_box_inverse_is_finite_one_ulp_inside_the_ends():
    """A value the open box accepts has a finite preimage, however close to an end.

    In float32 ``(0.99999994 + 1) / 2`` is exactly one, so the logit of that quotient is
    infinite and the log-determinant NaN at a value one ulp inside the top of ``(-1,
    1)`` -- the NaN that killed the ``gwtc_5_icar`` fit of 2026-09-23, through a drawn
    neighbour on a tilt cosine. The logit is read off the two distances to the ends
    instead, each a difference of two floats the codomain orders strictly.
    """
    low, high = np.array([-1.0, 2.0], np.float32), np.array([1.0, 5.0], np.float32)
    b = Box(low, high)
    rows = []
    under, over = high, low
    for _ in range(2):
        under, over = np.nextafter(under, low), np.nextafter(over, high)
        rows += [under, over]
    y = jnp.asarray(np.stack(rows))

    assert y.dtype == jnp.float32
    assert bool(jnp.all(b.codomain(y)))
    x, inverse_ldj = b.inverse(y)
    assert bool(jnp.all(jnp.isfinite(x)))
    assert bool(jnp.all(jnp.isfinite(inverse_ldj)))
    # The sigmoid saturates on the way back, so the value is checked to within the ulp
    # and the log-determinants, which are finite on both sides, against each other.
    y_back, forward_ldj = b.forward(x)
    assert_allclose(y_back, y, rtol=0.0, atol=1e-6)
    assert_allclose(forward_ldj, -inverse_ldj, rtol=RTOL, atol=ATOL)


# ---------------------------------------------------------------------------
# Inverse
# ---------------------------------------------------------------------------


def test_inv_swaps_the_two_directions(bijection_case: BijectionCase):
    b = bijection_case.build()
    x = bijection_case.sample(jrd.PRNGKey(2), (8,))
    y = b.forward(x)[0]

    chex.assert_trees_all_close(b.inv.forward(y), b.inverse(y), rtol=RTOL, atol=ATOL)
    chex.assert_trees_all_close(b.inv.inverse(x), b.forward(x), rtol=RTOL, atol=ATOL)


def test_inv_swaps_the_domain_and_the_codomain(bijection_case: BijectionCase):
    """By value rather than by identity: a map that claims a bounded domain rebuilds its
    two ends from the claim each time they are asked for.
    """
    b = bijection_case.build()

    assert eqx.tree_equal(b.inv.domain, b.codomain)
    assert eqx.tree_equal(b.inv.codomain, b.domain)


def test_inv_swaps_the_shape_methods(bijection_case: BijectionCase):
    b = bijection_case.build()
    shape = (2,) + bijection_case.param_shape

    assert b.inv.forward_shape(shape) == b.inverse_shape(shape)
    assert b.inv.inverse_shape(shape) == b.forward_shape(shape)


def test_inv_of_inv_is_the_bijection_itself(bijection_case: BijectionCase):
    """Inverting twice gives the original back rather than another wrapper."""
    b = bijection_case.build()

    assert b.inv.inv is b


def test_inv_is_a_bijection(bijection_case: BijectionCase):
    b = bijection_case.build()

    assert isinstance(b.inv, Bijection)
    assert isinstance(b.inv, Inverse)


def test_inverse_rejects_a_non_bijection():
    with pytest.raises(ValueError, match="must be a Bijection"):
        Inverse(jnp.zeros(3))  # pyright: ignore


def test_inv_round_trips_through_jit(bijection_case: BijectionCase):
    """The wrapper is a pytree of the bijection it wraps, so it crosses a boundary."""
    b = bijection_case.build()
    y = b.forward(bijection_case.sample(jrd.PRNGKey(3), (4,)))[0]

    chex.assert_trees_all_close(
        jax.jit(lambda i, v: i.forward(v))(b.inv, y),
        b.inv.forward(y),
        rtol=RTOL,
        atol=ATOL,
    )


# ---------------------------------------------------------------------------
# A claimed domain
#
# An affine map is defined on the whole line, so what it is claimed to be defined on
# is the caller's, and the codomain is the image of the claim.
# ---------------------------------------------------------------------------


def assert_same_constraint(got: Constraint, expected: Constraint) -> None:
    assert type(got) is type(expected), (got, expected)
    for bound in ("lower_bound", "upper_bound"):
        if hasattr(expected, bound):
            assert_allclose(
                np.asarray(getattr(got, bound)), np.asarray(getattr(expected, bound))
            )


@pytest.mark.parametrize(
    ("domain", "loc", "scale", "expected"),
    [
        (constraints.real, 1.0, 2.0, constraints.real),
        (constraints.real, 1.0, -2.0, constraints.real),
        (
            constraints.open_interval(0.0, 1.0),
            3.0,
            297.0,
            constraints.open_interval(3.0, 300.0),
        ),
        (constraints.interval(0.0, 1.0), 1.0, -2.0, constraints.interval(-1.0, 1.0)),
        (constraints.unit_interval, 0.0, 1.0, constraints.interval(0.0, 1.0)),
        (
            constraints.open_interval(0.0, 1.0),
            np.array([3.0, -1.0]),
            np.array([297.0, -2.0]),
            constraints.open_interval(np.array([3.0, -3.0]), np.array([300.0, -1.0])),
        ),
        (constraints.positive, 1.0, 2.0, constraints.greater_than(1.0)),
        (constraints.positive, 1.0, -2.0, constraints.less_than(1.0)),
        (constraints.nonnegative, 0.0, -1.0, constraints.less_than_eq(0.0)),
        (constraints.negative, 0.0, -1.0, constraints.greater_than(0.0)),
        (constraints.nonpositive, 2.0, 3.0, constraints.less_than_eq(2.0)),
        (
            constraints.greater_than(2.0),
            np.array([1.0, 0.0]),
            np.array([1.0, 2.0]),
            constraints.greater_than(np.array([3.0, 4.0])),
        ),
    ],
)
def test_scalar_affine_codomain_is_the_image_of_its_domain(
    domain, loc, scale, expected
):
    """A half-line or an interval to one of the same kind, open or closed as it came,
    the ends swapped by a negative scale -- per component, for an interval -- and the
    real line to itself.
    """
    b = ScalarAffine(loc, scale, domain=domain)

    assert_same_constraint(b.domain, domain)
    assert_same_constraint(b.codomain, expected)
    # And the claim is true of what `forward` produces on the claimed domain.
    x = domain.feasible_like(jnp.zeros(np.shape(loc)))
    assert bool(jnp.all(b.codomain(b.forward(x)[0])))


def test_a_claimed_domain_does_not_change_the_map():
    x = jnp.linspace(0.05, 0.95, 7)
    plain = ScalarAffine(3.0, 297.0)
    claimed = ScalarAffine(3.0, 297.0, domain=constraints.open_interval(0.0, 1.0))

    for direction in ("forward", "inverse"):
        for e, g in zip(getattr(plain, direction)(x), getattr(claimed, direction)(x)):
            assert_allclose(np.asarray(g), np.asarray(e))


def test_the_inverse_of_a_bounded_affine_swaps_its_ends():
    b = ScalarAffine(3.0, 297.0, domain=constraints.open_interval(0.0, 1.0))

    assert_same_constraint(b.inv.domain, constraints.open_interval(3.0, 300.0))
    assert_same_constraint(b.inv.codomain, b.domain)


def test_a_chain_ending_in_a_bounded_affine_has_the_box_for_its_codomain():
    """What a flow squashed onto a box ends in, and the reason the claim exists: the
    chain's codomain is its last member's, and without the claim it is the real line
    however the sigmoid before it bounded things.
    """
    low, high = jnp.array([3.0, -1.0]), jnp.array([300.0, 1.0])
    claimed = Chain([
        Sigmoid(),
        ScalarAffine(low, high - low, domain=constraints.open_interval(0.0, 1.0)),
    ])
    unclaimed = Chain([Sigmoid(), ScalarAffine(low, high - low)])

    assert_same_constraint(claimed.codomain, constraints.open_interval(low, high))
    assert unclaimed.codomain is constraints.real
    inside, outside = jnp.array([30.0, 0.2]), jnp.array([400.0, 0.2])
    assert bool(jnp.all(claimed.codomain(inside)))
    assert not bool(jnp.all(claimed.codomain(outside)))
    assert bool(jnp.all(unclaimed.codomain(outside)))


def test_a_domain_the_map_cannot_carry_is_refused():
    with pytest.raises(ValueError, match="real line, a half-line or an interval"):
        ScalarAffine(0.0, 1.0, domain=constraints.simplex)
    with pytest.raises(ValueError, match="real line, a half-line or an interval"):
        ScalarAffine(0.0, 1.0, domain=constraints.real_vector)
    # A half-line under a scale of both signs is two half-lines facing opposite ways,
    # which no one constraint names; an interval is sorted per component instead.
    with pytest.raises(ValueError, match="scale of both signs"):
        ScalarAffine(0.0, jnp.array([1.0, -1.0]), domain=constraints.positive)
    ScalarAffine(0.0, jnp.array([1.0, -1.0]), domain=constraints.unit_interval)


def test_a_claimed_domain_is_configuration_rather_than_a_parameter():
    """Static: its bounds are not leaves a fit could move or a prior be asked about, and
    two maps claiming the same box are one treedef, so the second does not retrace the
    first's compilation.
    """
    low, high = jnp.array([3.0, -1.0]), jnp.array([300.0, 1.0])

    def bounded() -> ScalarAffine:
        return ScalarAffine(low, high - low, domain=constraints.open_interval(0.0, 1.0))

    assert len(jax.tree_util.tree_leaves(bounded())) == len(
        jax.tree_util.tree_leaves(ScalarAffine(low, high - low))
    )
    assert jax.tree_util.tree_structure(bounded()) == jax.tree_util.tree_structure(
        bounded()
    )

    traces = []

    @eqx.filter_jit
    def forward(b: ScalarAffine, x: Array) -> Array:
        traces.append(1)
        return b.forward(x)[0]

    x = jnp.array([0.5, 0.5])
    forward(bounded(), x)
    forward(bounded(), x)
    assert len(traces) == 1
