# Copyright 2026 The Kokab-Core Authors
# SPDX-License-Identifier: Apache-2.0


import warnings

import chex
import equinox as eqx
import jax
import numpy as np
import pytest
import scipy.stats
from absl.testing import parameterized
from conftest import (
    INVALID_DISTRIBUTIONS,
    MVN_FACTOR_2D,
    MVN_FACTOR_3D,
    MVN_FACTOR_ILL,
    VALID_DISTRIBUTIONS,
)
from jax import numpy as jnp, random as jrd
from numpy.testing import assert_allclose

from kokab_core import constraints
from kokab_core.constraints import Constraint
from kokab_core.distributions import (
    Distribution,
    Gamma,
    InverseGamma,
    Logistic,
    LogNormal,
    MultivariateNormal,
    Normal,
    StudentT,
    TruncatedNormal,
    Uniform,
)


class TestVariants(parameterized.TestCase):
    @chex.variants(  # pyright: ignore
        with_jit=True,
        without_jit=True,
        with_device=True,
        without_device=True,
        with_pmap=True,
    )
    @parameterized.named_parameters([
        (str(i), dist, params) for i, (dist, params) in enumerate(VALID_DISTRIBUTIONS)
    ])
    def test_log_prob(self, dist: type[Distribution], params: dict):
        d: Distribution = dist(**params)  # pyright: ignore

        @self.variant  # pyright: ignore
        def log_prob_fn(x):
            return d.log_prob(x)

        try:
            n = 200000
            samples = d.sample(jrd.PRNGKey(37), sample_shape=(n,))
        except NotImplementedError:
            pytest.skip(f"sample not implemented for {dist}")
        prob = jnp.exp(log_prob_fn(samples))
        assert jnp.all(prob >= 0.0)

    @chex.variants(  # pyright: ignore
        with_device=True,
        with_jit=False,  # can not raise error/warnings with jit
        with_pmap=False,  # can not raise error/warnings with jit
        without_device=True,
        without_jit=True,
    )
    @parameterized.named_parameters([
        (str(i), dist, params) for i, (dist, params) in enumerate(INVALID_DISTRIBUTIONS)
    ])
    def test_invalid_construction(self, dist: type[Distribution], params: dict):
        @self.variant  # pyright: ignore
        def make_dist(**p) -> Distribution:
            return dist(**p)  # pyright: ignore

        with pytest.raises(ValueError):
            make_dist(**params)


@pytest.mark.parametrize("prepend_shape", [(), (2,), (2, 3)])
def test_dist_shape(
    dist_and_params: tuple[type[Distribution], dict], prepend_shape: tuple[int, ...]
):
    dist, params = dist_and_params
    d = dist(**params)  # pyright: ignore
    rng_key = jrd.PRNGKey(0)
    expected_shape = prepend_shape + d.batch_shape + d.event_shape
    samples = d.sample(key=rng_key, sample_shape=prepend_shape)
    assert jnp.shape(samples) == expected_shape


class _EventNormal(Normal):
    event_shape_: tuple[int, ...] = eqx.field(static=True, default=(3,))

    def __post_init__(self) -> None:
        super().__post_init__()
        self.event_shape = self.event_shape_


class _EventUniform(Uniform):
    event_shape_: tuple[int, ...] = eqx.field(static=True, default=(3,))

    def __post_init__(self) -> None:
        super().__post_init__()
        self.event_shape = self.event_shape_


@pytest.mark.parametrize("dist", [_EventNormal, _EventUniform])
@pytest.mark.parametrize("prepend_shape", [(), (2,), (2, 3)])
def test_sample_honours_event_shape(
    dist: type[Distribution], prepend_shape: tuple[int, ...]
):
    """``sample`` must append ``event_shape``, not just ``batch_shape``.

    Every distribution in ``VALID_DISTRIBUTIONS`` is univariate, so ``test_dist_shape``
    passes even if an implementation drops ``event_shape`` entirely.
    """
    d = dist()  # pyright: ignore

    samples = d.sample(key=jrd.PRNGKey(0), sample_shape=prepend_shape)

    assert d.event_shape == (3,)
    assert jnp.shape(samples) == d.shape(prepend_shape)
    assert jnp.shape(samples) == prepend_shape + d.batch_shape + d.event_shape


def test_jit_log_likelihood(dist_and_params: tuple[type[Distribution], dict]):
    dist, params = dist_and_params
    rng_key = jrd.PRNGKey(0)
    samples = dist(**params).sample(key=rng_key, sample_shape=(2, 3))  # pyright: ignore

    def log_likelihood(**params):
        return dist(**params).log_prob(samples)  # pyright: ignore

    expected = log_likelihood(**params)
    actual = eqx.filter_jit(log_likelihood)(**params)
    assert_allclose(actual, expected, atol=2e-5, rtol=2e-5)


def test_log_prob_gradient(dist_and_params: tuple[type[Distribution], dict]):
    dist, params = dist_and_params
    rng_key = jrd.PRNGKey(73)
    value = dist(**params).sample(rng_key)  # pyright: ignore

    def fn(*args):
        return jnp.sum(dist(*args).log_prob(value))  # pyright: ignore

    eps = 1e-3
    for i, k in enumerate(params.keys()):
        # A wrapper's base is a parameter the constructor takes and not a number it is
        # differentiated in; the numbers it holds are covered as its own case.
        if isinstance(params[k], Distribution):
            continue
        if params[k] is None or jnp.result_type(params[k]) in (jnp.int32, jnp.int64):
            continue
        actual_grad = jax.grad(fn, i)(*params.values())
        args_lhs = [p if j != i else p - eps for j, p in enumerate(params.values())]
        args_rhs = [p if j != i else p + eps for j, p in enumerate(params.values())]
        try:
            fn_lhs = fn(*args_lhs)
            fn_rhs = fn(*args_rhs)
        except ValueError:
            # Shifting *every* entry of a parameter by the same amount is a step along
            # the all-ones direction, which for a parameter constrained to more than a
            # box leaves the set the constructor accepts: a Cholesky factor plus a
            # constant is no longer triangular. Such a parameter has no valid all-ones
            # tangent, so no central difference along one exists to compare against
            # here; it is covered by a test that perturbs within the constraint.
            continue
        # finite diff approximation
        expected_grad = (fn_rhs - fn_lhs) / (2.0 * eps)
        assert jnp.shape(actual_grad) == jnp.shape(params[k])
        assert_allclose(jnp.sum(actual_grad), expected_grad, rtol=0.01, atol=0.01)


# ---------------------------------------------------------------------------
# Density correctness
#
# `log_prob` is the only density entry point the flow training uses, so it is
# checked against an independent closed form and for normalisation.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("loc", "scale"), [(0.0, 1.0), (-1.0, 10.0), (2.5, 0.5)])
def test_normal_log_prob_matches_closed_form(loc: float, scale: float):
    value = np.linspace(loc - 4.0 * scale, loc + 4.0 * scale, 33)
    expected = -0.5 * ((value - loc) / scale) ** 2 - np.log(
        scale * np.sqrt(2.0 * np.pi)
    )

    assert_allclose(
        Normal(loc, scale).log_prob(jnp.asarray(value)), expected, rtol=1e-5
    )


@pytest.mark.parametrize(("low", "high"), [(0.0, 1.0), (-1.0, 10.0), (-200.0, -1.0)])
def test_uniform_log_prob_matches_closed_form(low: float, high: float):
    value = np.linspace(low, high, 33)
    expected = np.full_like(value, -np.log(high - low))

    assert_allclose(
        Uniform(low, high).log_prob(jnp.asarray(value)), expected, rtol=1e-5
    )


@pytest.mark.parametrize(("loc", "scale"), [(0.0, 1.0), (-1.0, 10.0), (2.5, 0.5)])
def test_logistic_log_prob_matches_closed_form(loc: float, scale: float):
    value = np.linspace(loc - 8.0 * scale, loc + 8.0 * scale, 33)
    expected = jax.scipy.stats.logistic.logpdf(value, loc, scale)

    assert_allclose(
        Logistic(loc, scale).log_prob(jnp.asarray(value)), expected, rtol=1e-5
    )


@pytest.mark.parametrize(
    ("df", "loc", "scale"), [(1.0, 0.0, 1.0), (3.0, -1.0, 10.0), (30.0, 2.5, 0.5)]
)
def test_student_t_log_prob_matches_closed_form(df: float, loc: float, scale: float):
    value = np.linspace(loc - 8.0 * scale, loc + 8.0 * scale, 33)
    expected = scipy.stats.t.logpdf(value, df, loc, scale)

    assert_allclose(
        StudentT(df, loc, scale).log_prob(jnp.asarray(value)), expected, rtol=1e-5
    )


@pytest.mark.parametrize(
    ("concentration", "rate"), [(1.0, 1.0), (2.5, 1.5), (0.5, 3.0)]
)
def test_gamma_log_prob_matches_closed_form(concentration: float, rate: float):
    value = np.linspace(0.05, 8.0 / rate, 33)
    expected = scipy.stats.gamma.logpdf(value, concentration, scale=1.0 / rate)

    assert_allclose(
        Gamma(concentration, rate).log_prob(jnp.asarray(value)), expected, rtol=1e-5
    )


@pytest.mark.parametrize(
    ("concentration", "rate"), [(1.0, 1.0), (3.0, 2.0), (0.5, 0.5)]
)
def test_inverse_gamma_log_prob_matches_closed_form(concentration: float, rate: float):
    value = np.linspace(0.05, 6.0, 33)
    expected = scipy.stats.invgamma.logpdf(value, concentration, scale=rate)

    assert_allclose(
        InverseGamma(concentration, rate).log_prob(jnp.asarray(value)),
        expected,
        rtol=1e-5,
    )


@pytest.mark.parametrize(
    ("loc", "scale", "low", "high"),
    [
        (0.0, 1.0, -1.0, 1.0),
        (0.5, 0.2, -1.0, 1.0),
        (3.0, 1.0, -1.0, 1.0),  # the interval in the lower tail of the normal
        (-3.0, 1.0, -1.0, 1.0),  # and in the upper
        (0.0, 1.0, 2.0, 3.0),
        (0.0, 1.0, -3.0, -2.0),
        (0.0, 2.0, -np.inf, 1.0),  # one-sided
        (0.0, 2.0, -1.0, np.inf),
    ],
)
def test_truncated_normal_log_prob_matches_closed_form(
    loc: float, scale: float, low: float, high: float
):
    value = np.linspace(max(low, -6.0), min(high, 6.0), 33)
    a, b = (low - loc) / scale, (high - loc) / scale
    expected = scipy.stats.truncnorm.logpdf(value, a, b, loc=loc, scale=scale)

    assert_allclose(
        TruncatedNormal(loc, scale, low, high).log_prob(jnp.asarray(value)),
        expected,
        rtol=1e-5,
    )


def test_a_truncated_normal_far_into_a_tail_stays_finite():
    """The mass is read in the lower tail through ``log_ndtr`` whichever side of ``loc``
    the interval is on, so where two CDFs near one would round to the same number the
    density is still the closed form.
    """
    value = np.linspace(-1.0, 1.0, 9)
    for loc in (12.0, -12.0):
        a, b = (-1.0 - loc) / 0.5, (1.0 - loc) / 0.5
        expected = scipy.stats.truncnorm.logpdf(value, a, b, loc=loc, scale=0.5)
        actual = TruncatedNormal(loc, 0.5, -1.0, 1.0).log_prob(jnp.asarray(value))
        assert np.all(np.isfinite(actual))
        assert_allclose(actual, expected, rtol=1e-4)


@pytest.mark.parametrize(
    ("loc", "scale", "low", "high"),
    [(0.0, 1.0, -1.0, 1.0), (3.0, 1.0, -1.0, 1.0), (0.5, 0.1, -1.0, 1.0)],
)
def test_truncated_normal_density_integrates_to_one(
    loc: float, scale: float, low: float, high: float
):
    span = high - low
    grid = jnp.linspace(low - span, high + span, 200001)

    with pytest.warns(UserWarning, match="Out-of-support"):
        density = jnp.exp(TruncatedNormal(loc, scale, low, high).log_prob(grid))
    integral = jnp.trapezoid(density, grid)

    assert_allclose(integral, 1.0, rtol=1e-4)


@pytest.mark.parametrize(
    ("loc", "scale", "low", "high"),
    [(0.0, 1.0, -1.0, 1.0), (3.0, 1.0, -1.0, 1.0), (-3.0, 1.0, -1.0, 1.0)],
)
def test_truncated_normal_draws_match_the_closed_form_moments(
    loc: float, scale: float, low: float, high: float
):
    a, b = (low - loc) / scale, (high - loc) / scale
    draws = TruncatedNormal(loc, scale, low, high).sample(jrd.PRNGKey(5), (200000,))

    assert float(jnp.min(draws)) >= low
    assert float(jnp.max(draws)) <= high
    assert_allclose(
        jnp.mean(draws),
        scipy.stats.truncnorm.mean(a, b, loc=loc, scale=scale),
        atol=5e-3,
    )
    assert_allclose(
        jnp.std(draws), scipy.stats.truncnorm.std(a, b, loc=loc, scale=scale), rtol=2e-2
    )


def test_a_truncated_normal_underflown_in_a_tail_draws_at_the_near_bound():
    """Fourteen standard deviations out in ``float32`` there is no CDF left to place a
    draw between, and the draw is then the bound the mass is against and not the one
    ``ndtri(0)`` would send it to.
    """
    for loc, bound in ((-8.0, -1.0), (8.0, 1.0)):
        draws = TruncatedNormal(loc, 0.5, -1.0, 1.0).sample(jrd.PRNGKey(0), (64,))
        assert_allclose(draws, bound)


def test_an_inverse_gamma_is_a_gamma_on_the_reciprocal():
    r"""The change of variables by hand: :math:`p(x) = p_\Gamma(1 / x) / x^2`."""
    value = np.linspace(0.1, 5.0, 25)

    assert_allclose(
        InverseGamma(3.0, 2.0).log_prob(jnp.asarray(value)),
        Gamma(3.0, 2.0).log_prob(jnp.asarray(1.0 / value)) - 2.0 * np.log(value),
        rtol=1e-5,
    )


@pytest.mark.parametrize(("loc", "scale"), [(0.0, 1.0), (0.3, 0.7), (-1.0, 2.0)])
def test_log_normal_log_prob_matches_closed_form(loc: float, scale: float):
    value = np.exp(np.linspace(loc - 4.0 * scale, loc + 4.0 * scale, 33))
    expected = scipy.stats.lognorm.logpdf(value, scale, scale=np.exp(loc))

    assert_allclose(
        LogNormal(loc, scale).log_prob(jnp.asarray(value)), expected, rtol=1e-5
    )


def test_the_positive_laws_have_the_positive_support():
    for law in (Gamma(2.0), InverseGamma(2.0), LogNormal()):
        assert law.support is constraints.positive, type(law).__name__
        with pytest.warns(UserWarning, match="Out-of-support"):
            assert float(law.log_prob(jnp.asarray(-1.0))) == -np.inf


def test_a_student_t_is_a_gaussian_with_its_precision_integrated_out():
    r"""With :math:`\nu = 2a` and :math:`s^2 = b / a`, the density is :math:`\int N(x;
    0, 1/\lambda)\,\mathrm{Gamma}(\lambda; a, b)\,d\lambda`, here by quadrature over
    :math:`\lambda`.
    """
    a, b = 1.5, 2.0
    value = np.linspace(-6.0, 6.0, 25)
    lam = np.linspace(1e-6, 60.0, 200001)
    weight = scipy.stats.gamma.pdf(lam, a, scale=1.0 / b)
    integrand = scipy.stats.norm.pdf(value[:, None], 0.0, lam[None, :] ** -0.5)
    expected = np.log(np.trapezoid(integrand * weight[None, :], lam, axis=1))

    assert_allclose(
        StudentT(2.0 * a, 0.0, np.sqrt(b / a)).log_prob(jnp.asarray(value)),
        expected,
        rtol=1e-4,
    )


def test_logistic_far_tails_stay_finite():
    """The density is written in ``softplus`` so that ``(1 + e^-z)^2`` is never
    formed.
    """
    value = jnp.asarray([-200.0, 200.0])

    log_prob = Logistic().log_prob(value)

    assert np.all(np.isfinite(np.asarray(log_prob)))
    assert_allclose(log_prob, -200.0, rtol=1e-6)


def test_a_standard_logistic_through_a_sigmoid_is_uniform():
    """The sigmoid is the logistic's CDF, which is the fact a logistic through a ``Box``
    is flat on.
    """
    from kokab_core.bijections import Sigmoid

    x = jnp.linspace(-6.0, 6.0, 25)
    y, ldj = Sigmoid().forward(x)

    on_the_unit_interval = Logistic().log_prob(x) - ldj
    assert_allclose(on_the_unit_interval, np.zeros_like(x), atol=1e-6)
    assert_allclose(y, jax.nn.sigmoid(x))


@pytest.mark.parametrize(("loc", "scale"), [(0.0, 1.0), (1.0, 2.0), (-3.0, 0.5)])
def test_normal_density_integrates_to_one(loc: float, scale: float):
    grid = jnp.linspace(loc - 40.0 * scale, loc + 40.0 * scale, 200001)

    integral = jnp.trapezoid(jnp.exp(Normal(loc, scale).log_prob(grid)), grid)

    assert_allclose(integral, 1.0, rtol=1e-4)


@pytest.mark.parametrize(("loc", "scale"), [(0.0, 1.0), (1.0, 2.0), (-3.0, 0.5)])
def test_logistic_density_integrates_to_one(loc: float, scale: float):
    grid = jnp.linspace(loc - 60.0 * scale, loc + 60.0 * scale, 200001)

    integral = jnp.trapezoid(jnp.exp(Logistic(loc, scale).log_prob(grid)), grid)

    assert_allclose(integral, 1.0, rtol=1e-4)


@pytest.mark.parametrize(("low", "high"), [(0.0, 1.0), (-1.0, 2.0)])
def test_uniform_density_integrates_to_one(low: float, high: float):
    span = high - low
    grid = jnp.linspace(low - span, high + span, 200001)

    with pytest.warns(UserWarning, match="Out-of-support"):
        density = jnp.exp(Uniform(low, high).log_prob(grid))
    integral = jnp.trapezoid(density, grid)

    assert_allclose(integral, 1.0, rtol=1e-4)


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


def test_no_tracer_leak_when_constructed_under_jit(
    dist_and_params: tuple[type[Distribution], dict],
):
    """Constructing a distribution from traced parameters must not retain a tracer.

    ``__check_init__`` and ``__post_init__`` both inspect the parameters, so a
    distribution built inside a trace is a plausible place to strand one.
    """
    dist, params = dist_and_params

    with jax.check_tracer_leaks():
        jax.jit(lambda p: dist(**p))(params)  # pyright: ignore


def test_no_tracer_leak_log_prob(dist_and_params: tuple[type[Distribution], dict]):
    dist, params = dist_and_params
    value = dist(**params).sample(jrd.PRNGKey(0), (4,))  # pyright: ignore

    with jax.check_tracer_leaks():
        jax.jit(lambda p, x: dist(**p).log_prob(x))(params, value)  # pyright: ignore


def test_no_tracer_leak_sample(dist_and_params: tuple[type[Distribution], dict]):
    dist, params = dist_and_params

    with jax.check_tracer_leaks():
        jax.jit(lambda p, k: dist(**p).sample(k, (4,)))(  # pyright: ignore
            params, jrd.PRNGKey(0)
        )


def test_no_tracer_leak_under_vmap(dist_and_params: tuple[type[Distribution], dict]):
    dist, params = dist_and_params
    values = dist(**params).sample(jrd.PRNGKey(0), (4,))  # pyright: ignore

    with jax.check_tracer_leaks():
        jax.vmap(lambda x: dist(**params).log_prob(x))(values)  # pyright: ignore


def test_no_tracer_leak_under_grad(dist_and_params: tuple[type[Distribution], dict]):
    dist, params = dist_and_params
    value = dist(**params).sample(jrd.PRNGKey(0))  # pyright: ignore

    with jax.check_tracer_leaks():
        jax.grad(lambda p: jnp.sum(dist(**p).log_prob(value)))(params)  # pyright: ignore


def test_no_tracer_leak_under_scan(dist_and_params: tuple[type[Distribution], dict]):
    """The distribution is the scan carry, so it crosses the trace boundary twice."""
    dist, params = dist_and_params
    values = dist(**params).sample(jrd.PRNGKey(0), (4,))  # pyright: ignore

    with jax.check_tracer_leaks():
        jax.lax.scan(
            lambda carry, x: (carry, carry.log_prob(x)),
            dist(**params),  # pyright: ignore
            values,
        )


# ---------------------------------------------------------------------------
# Pytree integrity
#
# A distribution is an `eqx.Module`, i.e. a pytree. Any non-static field holding
# something JAX cannot treat as a leaf (a callable, a `functools.partial`, ...)
# makes the whole module unusable as a `jit` argument/result or as a control-flow
# operand. These tests pin that down.
# ---------------------------------------------------------------------------


def test_pytree_leaves_are_jax_types(dist_and_params: tuple[type[Distribution], dict]):
    dist, params = dist_and_params
    d = dist(**params)  # pyright: ignore

    leaves = jax.tree_util.tree_leaves(d)
    assert leaves, "expected at least one array leaf"
    for leaf in leaves:
        assert isinstance(
            leaf, jax.Array | np.ndarray | int | float | complex | bool
        ), f"{type(leaf).__name__} is not a valid pytree leaf for JAX"


def test_shape_metadata_is_static(dist_and_params: tuple[type[Distribution], dict]):
    """``batch_shape`` and ``event_shape`` must live in the treedef, not the leaves.

    A plain tuple field is a pytree *container*, so its integers become leaves and get
    traced as soon as the distribution crosses a ``jit``/``scan``/``cond`` boundary, at
    which point any use of them as a shape raises. Empty shapes hide this, because
    ``()`` contributes no leaves.
    """
    dist, params = dist_and_params
    d = dist(**params)  # pyright: ignore

    for leaf in jax.tree_util.tree_leaves(d):
        assert eqx.is_array(leaf), (
            f"{leaf!r} is a pytree leaf; shape metadata must be a static field"
        )

    treedef = jax.tree_util.tree_structure(d)
    assert str(d.batch_shape) in str(treedef)


def test_survives_jit_boundary(dist_and_params: tuple[type[Distribution], dict]):
    """A distribution must be usable as both a ``jax.jit`` argument and result."""
    dist, params = dist_and_params
    d = dist(**params)  # pyright: ignore

    out = jax.jit(lambda x: x)(d)

    assert type(out) is type(d)
    assert out.batch_shape == d.batch_shape
    assert out.event_shape == d.event_shape


def test_usable_as_cond_operand(dist_and_params: tuple[type[Distribution], dict]):
    dist, params = dist_and_params
    d = dist(**params)  # pyright: ignore
    value = d.sample(jrd.PRNGKey(0))

    taken = jax.lax.cond(
        True, lambda x: x.log_prob(value), lambda x: x.log_prob(value), d
    )

    assert_allclose(taken, d.log_prob(value), rtol=1e-6)


def test_flatten_unflatten_roundtrip(dist_and_params: tuple[type[Distribution], dict]):
    dist, params = dist_and_params
    d = dist(**params)  # pyright: ignore
    value = d.sample(jrd.PRNGKey(0), (4,))

    leaves, treedef = jax.tree_util.tree_flatten(d)
    rebuilt = jax.tree_util.tree_unflatten(treedef, leaves)

    assert type(rebuilt) is type(d)
    assert_allclose(rebuilt.log_prob(value), d.log_prob(value), rtol=1e-6)


# ---------------------------------------------------------------------------
# Consistency across transformations
# ---------------------------------------------------------------------------


def test_jit_matches_eager(dist_and_params: tuple[type[Distribution], dict]):
    dist, params = dist_and_params
    d = dist(**params)  # pyright: ignore
    values = d.sample(jrd.PRNGKey(0), (16,))

    assert_allclose(
        jax.jit(lambda x: d.log_prob(x))(values), d.log_prob(values), rtol=1e-6
    )


def test_supported_jit_entry_points_agree(
    dist_and_params: tuple[type[Distribution], dict],
):
    """The three ways to jit a distribution method must agree.

    ``jax.jit(d.log_prob)`` is deliberately absent: jitting a *bound* method makes JAX
    hash it, which hashes the module and therefore its array fields. Close over the
    distribution, use ``eqx.filter_jit``, or pass it as an explicit argument instead.
    """
    dist, params = dist_and_params
    d = dist(**params)  # pyright: ignore
    values = d.sample(jrd.PRNGKey(0), (8,))
    expected = d.log_prob(values)

    assert_allclose(jax.jit(lambda x: d.log_prob(x))(values), expected, rtol=1e-6)
    assert_allclose(eqx.filter_jit(d.log_prob)(values), expected, rtol=1e-6)
    assert_allclose(jax.jit(type(d).log_prob)(d, values), expected, rtol=1e-6)


def test_vmap_matches_loop(dist_and_params: tuple[type[Distribution], dict]):
    dist, params = dist_and_params
    d = dist(**params)  # pyright: ignore
    values = d.sample(jrd.PRNGKey(0), (8,))

    batched = jax.vmap(d.log_prob)(values)
    looped = jnp.stack([d.log_prob(v) for v in values])

    assert_allclose(batched, looped, rtol=1e-6)


# ---------------------------------------------------------------------------
# Support handling
# ---------------------------------------------------------------------------


def test_out_of_support_is_neg_inf():
    d = Uniform(0.0, 1.0)

    with pytest.warns(UserWarning, match="Out-of-support"):
        log_prob = d.log_prob(jnp.array([-1.0, 0.5, 2.0]))

    assert jnp.isneginf(log_prob[0])
    assert jnp.isfinite(log_prob[1])
    assert jnp.isneginf(log_prob[2])


def test_in_support_does_not_warn():
    d = Uniform(0.0, 1.0)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        log_prob = d.log_prob(jnp.array([0.25, 0.75]))

    assert jnp.all(jnp.isfinite(log_prob))


def test_out_of_support_does_not_warn_under_jit():
    """Under a trace the support mask is a tracer, so the check must be skipped.

    Warning from inside a trace would fire once at trace time and then never again,
    which is worse than staying quiet.
    """
    d = Uniform(0.0, 1.0)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        log_prob = jax.jit(lambda x: d.log_prob(x))(jnp.array(5.0))

    assert jnp.isneginf(log_prob)


def test_support_masking_does_not_break_gradients():
    """``jnp.where`` masking must not let a ``-inf`` branch poison the gradient."""
    grad = jax.grad(lambda loc: Normal(loc, 1.0).log_prob(jnp.array(0.3)))(0.5)

    assert jnp.isfinite(grad)


# ---------------------------------------------------------------------------
# Abstract contract
# ---------------------------------------------------------------------------


class _Bare(Distribution):
    """A distribution that implements nothing, to exercise the base class."""

    def __post_init__(self) -> None:
        self.batch_shape = ()


def test_base_class_raises_not_implemented():
    d = _Bare()

    with pytest.raises(NotImplementedError):
        d.sample(jrd.PRNGKey(0))
    with pytest.raises(NotImplementedError):
        d.log_prob(jnp.array(0.5))
    with pytest.raises(NotImplementedError):
        d.support  # noqa: B018


# ---------------------------------------------------------------------------
# MultivariateNormal
#
# The only multivariate distribution in the package, so it is the only one whose
# `event_shape` is non-empty and the only one whose density is not a product over
# components. Both are easy to get wrong in ways the generic tests above cannot see:
# they are written against distributions whose events are scalars, so an implementation
# that drops the event axis entirely still satisfies them.
# ---------------------------------------------------------------------------


def _mvn_log_prob(value: np.ndarray, loc: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """The density, written from the definition in terms of the *covariance*.

    Deliberately independent of the implementation: it inverts the covariance rather
    than solving with its factor, and takes the log-determinant of the covariance
    rather than summing the log-diagonal of the factor. An error shared with the
    implementation would have to survive both changes of route.
    """
    delta = np.atleast_2d(value) - loc
    _, log_det = np.linalg.slogdet(cov)
    quadratic = np.einsum("...i,ij,...j->...", delta, np.linalg.inv(cov), delta)
    return -0.5 * (quadratic + len(loc) * np.log(2.0 * np.pi) + log_det)


MVN_CASES = [
    (np.zeros(2), np.eye(2)),
    (np.array([0.5, -1.0]), MVN_FACTOR_2D),
    (np.array([1.0, -2.0, 0.5]), MVN_FACTOR_3D),
    (np.zeros(2), MVN_FACTOR_ILL),
]


@pytest.mark.parametrize(("loc", "factor"), MVN_CASES)
def test_mvn_log_prob_matches_closed_form(loc: np.ndarray, factor: np.ndarray):
    value = np.asarray(jrd.normal(jrd.PRNGKey(4), (16, len(loc))), dtype=np.float64)

    actual = MultivariateNormal(loc=loc, cholesky=factor).log_prob(jnp.asarray(value))

    assert_allclose(actual, _mvn_log_prob(value, loc, factor @ factor.T), rtol=1e-4)


@pytest.mark.parametrize(("loc", "factor"), MVN_CASES)
def test_mvn_log_prob_is_not_the_density_of_the_transposed_factor(
    loc: np.ndarray, factor: np.ndarray
):
    """Passing ``L.T`` where ``L`` belongs must not go unnoticed.

    ``L`` and ``L.T`` have the same diagonal and so the same log-determinant, which
    means the normalising constant alone cannot tell them apart; only the quadratic form
    can. A factor with no off-diagonal mass is symmetric and is therefore excluded
    rather than asserted about.
    """
    if np.allclose(factor, np.diag(np.diag(factor))):
        pytest.skip("a diagonal factor is its own transpose")
    value = jnp.asarray(np.full((1, len(loc)), 0.7))

    correct = MultivariateNormal(loc=loc, cholesky=factor).log_prob(value)
    # `L.T` is upper triangular, so it is refused up front rather than misread.
    with pytest.raises(ValueError):
        MultivariateNormal(loc=loc, cholesky=factor.T)

    transposed_covariance = _mvn_log_prob(np.asarray(value), loc, factor.T @ factor)
    assert not np.allclose(np.asarray(correct), transposed_covariance, rtol=1e-3)


@pytest.mark.parametrize(("loc", "factor"), MVN_CASES)
def test_mvn_sample_moments_match_the_parameters(loc: np.ndarray, factor: np.ndarray):
    """``sample`` must reproduce the covariance the factor stands for, not the factor.

    This is what separates ``loc + L @ eps`` from the plausible-looking alternatives: an
    implementation using ``L.T``, or treating ``L`` as the covariance, produces samples
    with the wrong correlation but the right mean and the right marginal scale-order.
    """
    d = MultivariateNormal(loc=loc, cholesky=factor)

    samples = np.asarray(d.sample(jrd.PRNGKey(17), (200_000,)))

    scale = float(np.sqrt(np.diag(factor @ factor.T)).max())
    assert_allclose(samples.mean(0), loc, atol=0.02 * scale)
    assert_allclose(np.cov(samples.T), factor @ factor.T, atol=0.05, rtol=0.05)


def test_mvn_density_integrates_to_one():
    """A 2-D quadrature over the whole plane, which pins the normalising constant.

    A missing or doubled factor of ``|L|`` leaves the density proportional to the right
    one, so every test that compares shapes or ratios still passes; only the total mass
    moves.
    """
    d = MultivariateNormal(loc=jnp.array([0.5, -1.0]), cholesky=MVN_FACTOR_2D)
    axis = jnp.linspace(-12.0, 12.0, 1201)
    grid = jnp.stack(jnp.meshgrid(axis, axis, indexing="ij"), axis=-1)

    density = jnp.exp(d.log_prob(grid))
    integral = jnp.trapezoid(jnp.trapezoid(density, axis, axis=1), axis, axis=0)

    assert_allclose(integral, 1.0, rtol=1e-4)


def test_mvn_with_diagonal_factor_is_a_product_of_independent_normals():
    """The one case with an independent reference already in the package."""
    scale = np.array([0.5, 2.0, 3.0])
    value = jnp.asarray(jrd.normal(jrd.PRNGKey(5), (16, 3)))
    loc = np.array([1.0, -1.0, 0.0])

    joint = MultivariateNormal(loc=loc, cholesky=np.diag(scale)).log_prob(value)
    factorised = jnp.sum(Normal(loc, scale).log_prob(value), axis=-1)

    assert_allclose(joint, factorised, rtol=1e-5)


@pytest.mark.parametrize(
    ("loc_shape", "factor_shape", "batch_shape"),
    [
        ((2,), (2, 2), ()),
        ((3, 2), (3, 2, 2), (3,)),
        ((3, 2), (2, 2), (3,)),  # batch from `loc` alone
        ((2,), (3, 2, 2), (3,)),  # batch from `cholesky` alone
        ((4, 3, 2), (2, 2), (4, 3)),
        ((2,), (4, 3, 2, 2), (4, 3)),
        ((3, 2), (4, 1, 2, 2), (4, 3)),  # broadcast against each other
    ],
)
@pytest.mark.parametrize("sample_shape", [(), (5,), (5, 7)])
def test_mvn_shapes(
    loc_shape: tuple[int, ...],
    factor_shape: tuple[int, ...],
    batch_shape: tuple[int, ...],
    sample_shape: tuple[int, ...],
):
    """``loc`` and ``cholesky`` drop a different number of trailing axes.

    ``loc`` is ``batch + (n,)`` and ``cholesky`` is ``batch + (n, n)``, so an
    implementation that strips the same number from both is right exactly when the batch
    shape is empty -- which is the case every other distribution here is in.
    """
    event_shape = (loc_shape[-1],)
    d = MultivariateNormal(
        loc=jnp.zeros(loc_shape),
        cholesky=jnp.broadcast_to(jnp.eye(event_shape[0]), factor_shape),
    )

    assert d.batch_shape == batch_shape
    assert d.event_shape == event_shape
    assert d.event_dim == 1

    samples = d.sample(jrd.PRNGKey(0), sample_shape)
    assert jnp.shape(samples) == sample_shape + batch_shape + event_shape
    # The event axis is consumed by the density, the batch axes are not.
    assert jnp.shape(d.log_prob(samples)) == sample_shape + batch_shape


def test_mvn_accepts_a_factor_and_refuses_the_covariance_it_factors():
    """The regression this class is most exposed to.

    ``L`` and ``L @ L.T`` are both matrices of the right shape and both describe the
    same distribution, so a constructor that takes the wrong one raises nothing and
    returns a usable object with a quietly wrong density.
    """
    factor = MVN_FACTOR_2D
    covariance = factor @ factor.T

    MultivariateNormal(loc=np.zeros(2), cholesky=factor)

    with pytest.raises(ValueError, match="cholesky does not satisfy LowerCholesky"):
        MultivariateNormal(loc=np.zeros(2), cholesky=covariance)


def test_mvn_support_is_per_event():
    """The mask has one entry per vector, so it lines up with the density it masks."""
    d = MultivariateNormal(loc=jnp.zeros(2), cholesky=jnp.eye(2))
    value = jnp.zeros((5, 2))

    assert jnp.shape(d.support(value)) == (5,)
    assert jnp.all(d.support(value))


def test_mvn_log_prob_gradient_within_the_constraint():
    """Finite differences along a direction that keeps the factor a factor.

    The generic gradient test steps along the all-ones direction, which takes a
    triangular matrix out of the set the constructor accepts; a single lower-triangular
    entry is a direction that stays inside it.
    """
    loc = jnp.array([0.5, -1.0])
    factor = jnp.asarray(MVN_FACTOR_2D)
    value = jnp.array([0.3, 0.8])
    eps = 1e-3

    def fn(f):
        return MultivariateNormal(loc=loc, cholesky=f).log_prob(value)

    grad = jax.grad(fn)(factor)

    assert jnp.shape(grad) == jnp.shape(factor)
    for index in [(0, 0), (1, 0), (1, 1)]:
        expected = (fn(factor.at[index].add(eps)) - fn(factor.at[index].add(-eps))) / (
            2.0 * eps
        )
        assert_allclose(grad[index], expected, rtol=1e-2, atol=1e-3)

    # `loc` is unconstrained, so the whole gradient can be checked at once.
    loc_grad = jax.grad(
        lambda m: MultivariateNormal(loc=m, cholesky=factor).log_prob(value)
    )(loc)
    covariance_inverse = jnp.linalg.inv(factor @ factor.T)
    assert_allclose(loc_grad, covariance_inverse @ (value - loc), rtol=1e-4)


# ---------------------------------------------------------------------------
# Supports
#
# `support` is a constraint rather than a mask, so what a distribution says about its
# own values and what a bijection says about the ones it accepts are the same kind of
# statement, and `event_dim` is the one number both are read through.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("dist", "support", "event_dim"),
    [
        (Normal(), constraints.real, 0),
        (Normal(jnp.zeros(3), 1.0), constraints.real, 0),
        (MultivariateNormal(loc=jnp.zeros(2), cholesky=jnp.eye(2)), None, 1),
        (Uniform(0.0, 1.0), None, 0),
    ],
)
def test_support_is_a_constraint(
    dist: Distribution, support: Constraint | None, event_dim: int
):
    assert isinstance(dist.support, Constraint)
    assert dist.support.event_dim == event_dim == dist.event_dim
    if support is not None:
        assert dist.support is support


def test_uniform_support_carries_its_own_bounds():
    """The bounds are the distribution's, so the constraint has to be built from them
    rather than being a fixed singleton.
    """
    d = Uniform(jnp.array([-1.0, 0.0]), jnp.array([1.0, 4.0]))

    mask = d.support(jnp.array([0.5, 5.0]))

    assert_allclose(np.asarray(mask), np.array([True, False]))


# ---------------------------------------------------------------------------
# Independent
#
# `to_event` moves trailing batch axes into the event shape. Nothing about the draws
# changes; what changes is how many numbers a density is.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("reinterpreted_batch_ndims", "batch_shape", "event_shape"),
    [(0, (2, 3), ()), (1, (2,), (3,)), (2, (), (2, 3)), (None, (), (2, 3))],
)
def test_to_event_moves_the_split(
    reinterpreted_batch_ndims: int | None,
    batch_shape: tuple[int, ...],
    event_shape: tuple[int, ...],
):
    d = Normal(jnp.zeros((2, 3)), 1.0).to_event(reinterpreted_batch_ndims)

    assert d.batch_shape == batch_shape
    assert d.event_shape == event_shape
    assert d.shape((5,)) == (5, 2, 3)


def test_to_event_sums_the_density():
    """The components are independent, so the event's density is the sum of theirs."""
    base = Normal(jnp.zeros(3), jnp.array([1.0, 2.0, 3.0]))
    d = base.to_event(1)
    value = jnp.array([0.5, -1.0, 2.0])

    assert_allclose(d.log_prob(value), jnp.sum(base.log_prob(value)), rtol=1e-6)
    assert jnp.shape(d.log_prob(jnp.zeros((4, 3)))) == (4,)


def test_to_event_leaves_the_draws_alone():
    base = Normal(jnp.zeros(3), 1.0)
    key = jrd.PRNGKey(41)

    assert_allclose(base.to_event(1).sample(key, (5,)), base.sample(key, (5,)))


def test_to_event_of_nothing_is_the_distribution_itself():
    base = Normal(jnp.zeros(3), 1.0)

    assert base.to_event(0) is base


def test_to_event_support_is_independent():
    d = Normal(jnp.zeros(3), 1.0).to_event(1)

    assert d.support.event_dim == 1
    assert jnp.shape(d.support(jnp.zeros((4, 3)))) == (4,)


def test_to_event_rejects_more_axes_than_the_batch_has():
    with pytest.raises(ValueError, match="reinterpreted_batch_ndims must lie in"):
        Normal(jnp.zeros(3), 1.0).to_event(2)


def test_to_event_of_an_out_of_support_component_sinks_the_event():
    """A ``-inf`` component makes the whole event's density ``-inf``, which is what
    saves ``Independent`` from having to check the support again itself.
    """
    d = Uniform(jnp.zeros(2), 1.0).to_event(1)

    with pytest.warns(UserWarning, match="Out-of-support"):
        log_prob = d.log_prob(jnp.array([0.5, 2.0]))

    assert jnp.isneginf(log_prob)


# ---------------------------------------------------------------------------
# Expand
#
# `expand` widens the batch shape, and the added axes are independent draws rather
# than copies of one. That is the whole difference between it and a `broadcast_to`,
# and it is what a transformed distribution needs of a base whose bijection carries
# array-valued parameters.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("base", "batch_shape", "expanded"),
    [
        (Normal(), (3,), (3,)),
        (Normal(), (2, 3), (2, 3)),
        (Normal(jnp.zeros(3), 1.0), (2, 3), (2, 3)),
        (Normal(jnp.zeros((1, 3)), 1.0), (2, 3), (2, 3)),
        (MultivariateNormal(loc=jnp.zeros(2), cholesky=jnp.eye(2)), (4,), (4,)),
    ],
)
def test_expand_widens_the_batch_shape(
    base: Distribution, batch_shape: tuple[int, ...], expanded: tuple[int, ...]
):
    d = base.expand(batch_shape)

    assert d.batch_shape == expanded
    assert d.event_shape == base.event_shape
    assert jnp.shape(d.sample(jrd.PRNGKey(42))) == expanded + base.event_shape
    assert jnp.shape(d.sample(jrd.PRNGKey(42), (5,))) == (
        5,
        *expanded,
        *base.event_shape,
    )


@pytest.mark.parametrize(
    "base", [Normal(), Normal(jnp.zeros((1, 3)), 1.0), Normal(jnp.zeros(3), 1.0)]
)
def test_expand_draws_independently(base: Distribution):
    """Not one draw repeated: the added axes have to carry their own randomness."""
    d = base.expand((4, 3))

    draws = d.sample(jrd.PRNGKey(43))

    assert jnp.shape(draws) == (4, 3)
    assert len(np.unique(np.asarray(draws))) == draws.size


def test_expand_broadcasts_the_density():
    base = Normal(jnp.zeros(3), 1.0)
    d = base.expand((2, 3))
    value = jnp.array([0.5, -1.0, 2.0])

    assert jnp.shape(d.log_prob(value)) == (2, 3)
    assert_allclose(d.log_prob(value), jnp.broadcast_to(base.log_prob(value), (2, 3)))


def test_expand_to_the_same_shape_is_the_distribution_itself():
    base = Normal(jnp.zeros(3), 1.0)

    assert base.expand((3,)) is base


def test_expand_rejects_an_incompatible_shape():
    with pytest.raises(ValueError):
        Normal(jnp.zeros(3), 1.0).expand((2,))


def test_expand_does_not_nest():
    """Wrapping a wrapper would draw for the same axis twice."""
    d = Normal().expand((3,)).expand((2, 3))

    assert isinstance(d.base_dist, Normal)  # pyright: ignore
    assert d.batch_shape == (2, 3)


def test_expand_keeps_the_support():
    d = Uniform(0.0, 1.0).expand((3,))

    assert isinstance(d.support, Constraint)
    assert jnp.shape(d.support(jnp.zeros(3))) == (3,)
