# Copyright 2026 The Kokab-Core Authors
# SPDX-License-Identifier: Apache-2.0


import warnings

import equinox as eqx
import jax
import numpy as np
import pytest
import scipy.stats
from jax import numpy as jnp, random as jrd
from jaxtyping import Array
from numpy.testing import assert_allclose

from kokab_core import constraints
from kokab_core.bijections import (
    Bijection,
    Chain,
    Exp,
    ScalarAffine,
    ScalarLoc,
    ScalarScale,
    Sigmoid,
    Softplus,
    Tanh,
)
from kokab_core.distributions import (
    Distribution,
    InverseGamma,
    LogNormal,
    Normal,
    TransformedDistribution,
    Uniform,
)
from kokab_core.utils import sum_rightmost


RTOL = 1e-4
ATOL = 1e-5

DIM = 2


class _RunningSum(Bijection):
    """A map that reads a whole vector at a time: each component plus those before it.

    The package's own bijections are elementwise, and what is tested here is what a
    ``TransformedDistribution`` does with one that is not. Volume preserving, of a
    stated width.
    """

    dim: int = eqx.field(static=True)

    @property
    def domain(self) -> constraints.Constraint:
        return constraints.real_vector

    @property
    def codomain(self) -> constraints.Constraint:
        return constraints.real_vector

    def _checked(self, shape: tuple[int, ...]) -> tuple[int, ...]:
        if tuple(shape[-1:]) != (self.dim,):
            raise ValueError(f"a vector of {self.dim} components, got shape {shape}")
        return tuple(shape)

    forward_shape = inverse_shape = _checked

    def forward(self, value):
        self._checked(jnp.shape(value))
        return jnp.cumsum(value, axis=-1), jnp.zeros(jnp.shape(value)[:-1])

    def inverse(self, value):
        self._checked(jnp.shape(value))
        first = value[..., :1]
        return jnp.concatenate([first, jnp.diff(value, axis=-1)], -1), jnp.zeros(
            jnp.shape(value)[:-1]
        )


def flow(dim: int = DIM) -> Bijection:
    return _RunningSum(dim)


def standard_base(dim: int = DIM) -> Normal:
    return Normal(jnp.zeros(dim), jnp.ones(dim))


def flow_dist(dim: int = DIM) -> TransformedDistribution:
    return TransformedDistribution(standard_base(dim), flow(dim))


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------


def test_rejects_non_distribution_base():
    with pytest.raises(ValueError, match="base_dist must be a Distribution"):
        TransformedDistribution(Exp(), Exp())  # pyright: ignore


def test_rejects_non_bijection():
    with pytest.raises(ValueError, match="bijection must be a Bijection"):
        TransformedDistribution(Normal(), Normal())  # pyright: ignore


def test_rejects_a_base_smaller_than_the_bijections_event():
    """The box reads a whole vector, so a scalar base has nothing to hand it."""
    with pytest.raises(ValueError, match="smaller than the"):
        TransformedDistribution(Normal(), flow())


@pytest.mark.parametrize(
    ("base", "batch_shape", "event_shape"),
    [
        (Normal(), (), ()),
        (Normal(jnp.zeros(3), 1.0), (3,), ()),
        (Normal(jnp.zeros(3), 1.0).to_event(1), (), (3,)),
        (Normal(jnp.zeros((2, 3)), 1.0), (2, 3), ()),
        (Normal(jnp.zeros((2, 3)), 1.0).to_event(1), (2,), (3,)),
        (Normal(jnp.zeros((2, 3)), 1.0).to_event(2), (), (2, 3)),
        (Normal(jnp.zeros((2, 3)), 1.0).to_event(), (), (2, 3)),
        (Uniform(jnp.zeros(4), 1.0).to_event(1), (), (4,)),
    ],
)
def test_shape_metadata(
    base: Distribution,
    batch_shape: tuple[int, ...],
    event_shape: tuple[int, ...],
):
    """The base's event split is carried over; an elementwise map does not move it."""
    d = TransformedDistribution(base, Exp())

    assert d.batch_shape == batch_shape
    assert d.event_shape == event_shape
    assert d.batch_shape + d.event_shape == base.batch_shape + base.event_shape


def test_a_map_over_a_vector_takes_the_event_from_its_own_domain():
    """The bijection may widen the event the base declares, and says so itself."""
    d = TransformedDistribution(standard_base(), flow())

    assert d.batch_shape == ()
    assert d.event_shape == (DIM,)
    assert d.support.event_dim == 1


def test_a_bijection_that_widens_the_base_expands_it():
    """Three copies of one draw would not be three components a density is written for.

    ``ScalarAffine(loc=zeros(3))`` of a scalar base returns three numbers, and they are
    only three components of something if the base draws three of them. Expanding the
    base is what makes that so, rather than pushing one draw through three maps.
    """
    d = TransformedDistribution(Normal(), ScalarAffine(jnp.arange(3.0), 2.0))

    assert d.batch_shape == (3,)
    assert d.event_shape == ()

    draw = d.sample(jrd.PRNGKey(35))
    preimage = (draw - jnp.arange(3.0)) / 2.0

    assert jnp.shape(draw) == (3,)
    assert len(set(np.asarray(preimage).tolist())) == 3, (
        "the three components are one draw transformed three ways"
    )
    assert_allclose(
        d.log_prob(draw), Normal().log_prob(preimage) - jnp.log(2.0), rtol=RTOL
    )


def test_accepts_array_parameters_the_base_also_has():
    """It is the widening that is refused, not array-valued parameters as such."""
    d = TransformedDistribution(
        Normal(jnp.zeros(3), jnp.ones(3)), ScalarAffine(jnp.arange(3.0), 2.0)
    )

    assert d.batch_shape == (3,)
    assert d.event_shape == ()
    assert jnp.shape(d.sample(jrd.PRNGKey(30), (5,))) == (5, 3)


def test_rejects_a_map_whose_bounds_are_not_the_event():
    """The bounds *are* the event shape, so a base of another width cannot be boxed."""
    with pytest.raises(ValueError):
        TransformedDistribution(Normal(jnp.zeros(DIM + 1), 1.0), flow())


def test_a_batch_of_events_under_a_map_over_a_vector_is_a_batch():
    """The axes in front of the map's own event stay batch axes."""
    d = TransformedDistribution(Normal(jnp.zeros((2, DIM)), 1.0), flow())

    assert d.batch_shape == (2,)
    assert d.event_shape == (DIM,)
    assert jnp.shape(d.log_prob(d.sample(jrd.PRNGKey(36), (5,)))) == (5, 2)


def test_shape_metadata_is_static():
    """The split must live in the treedef, not in the leaves."""
    d = flow_dist()

    for leaf in jax.tree_util.tree_leaves(d):
        assert eqx.is_array(leaf), (
            f"{leaf!r} is a pytree leaf; shape metadata must be a static field"
        )
    assert str(d.event_shape) in str(jax.tree_util.tree_structure(d))


# ---------------------------------------------------------------------------
# Elementwise bijections
#
# Every case here has a density in closed form, so `log_prob` is checked against an
# independent expression rather than against itself.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("loc", "scale"), [(0.0, 1.0), (-0.7, 2.5), (1.5, 0.4)])
def test_exp_of_normal_is_lognormal(loc: float, scale: float):
    d = TransformedDistribution(Normal(loc, scale), Exp())
    value = np.exp(np.linspace(loc - 3.0 * scale, loc + 3.0 * scale, 33))

    expected = (
        -np.log(value)
        - np.log(scale * np.sqrt(2.0 * np.pi))
        - 0.5 * ((np.log(value) - loc) / scale) ** 2
    )

    assert_allclose(d.log_prob(jnp.asarray(value)), expected, rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize(("loc", "scale"), [(0.0, 1.0), (-0.7, 2.5), (1.5, 0.4)])
def test_a_log_normal_pulled_back_through_the_log_is_the_normal(
    loc: float, scale: float
):
    r"""The arrangement a prior on a positive leaf uses, in the case with a closed form
    both ways: ``Exp().inv`` carries the law of :math:`x` to the law of :math:`\log x`,
    Jacobian included, so a log-normal comes back as the normal it was built from.
    """
    d = TransformedDistribution(LogNormal(loc, scale), Exp().inv)
    value = jnp.linspace(loc - 4.0 * scale, loc + 4.0 * scale, 33)

    assert d.event_shape == ()
    assert d.support is constraints.real
    assert_allclose(
        d.log_prob(value), Normal(loc, scale).log_prob(value), rtol=RTOL, atol=ATOL
    )
    draws = d.sample(jrd.PRNGKey(0), (1000,))
    assert bool(jnp.all(jnp.isfinite(draws)))
    assert_allclose(float(jnp.mean(draws)), loc, atol=5.0 * scale / np.sqrt(1000.0))


@pytest.mark.parametrize(("concentration", "rate"), [(1.0, 1.0), (3.0, 2.0)])
def test_an_inverse_gamma_pulled_back_through_the_log_pays_the_jacobian(
    concentration: float, rate: float
):
    r"""``log_prob`` at :math:`y = \log x` is the inverse-gamma's at :math:`x` plus
    :math:`y`, the log-derivative of the exponential.
    """
    d = TransformedDistribution(InverseGamma(concentration, rate), Exp().inv)
    y = np.linspace(-2.0, 2.0, 17)
    expected = scipy.stats.invgamma.logpdf(np.exp(y), concentration, scale=rate) + y

    assert_allclose(d.log_prob(jnp.asarray(y)), expected, rtol=RTOL, atol=ATOL)
    assert bool(jnp.all(jnp.isfinite(d.sample(jrd.PRNGKey(0), (100,)))))


@pytest.mark.parametrize(("shift", "factor"), [(0.0, 1.0), (2.0, 3.0), (-1.0, -0.5)])
def test_affine_of_normal_is_normal(shift: float, factor: float):
    """An affine map of a normal is the normal the parameters transform to."""
    d = TransformedDistribution(Normal(0.5, 2.0), ScalarAffine(shift, factor))
    expected_dist = Normal(shift + factor * 0.5, abs(factor) * 2.0)
    value = jnp.linspace(-10.0, 10.0, 33)

    assert_allclose(
        d.log_prob(value), expected_dist.log_prob(value), rtol=RTOL, atol=ATOL
    )


@pytest.mark.parametrize(("shift", "factor"), [(1.0, 4.0), (-3.0, 2.0)])
def test_affine_of_uniform_is_uniform(shift: float, factor: float):
    d = TransformedDistribution(Uniform(0.0, 1.0), ScalarAffine(shift, factor))
    value = jnp.linspace(shift, shift + factor, 33)

    assert_allclose(d.log_prob(value), -np.log(factor), rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize(
    "bijection",
    [
        ScalarLoc(1.5),
        ScalarScale(-2.0),
        ScalarAffine(0.5, 1.5),
        Exp(),
        Softplus(),
        Sigmoid(),
        Tanh(),
        Chain((ScalarAffine(0.5, 0.3), Exp())),
        Chain((ScalarScale(0.5), Tanh(), ScalarLoc(1.0))),
    ],
)
def test_elementwise_matches_change_of_variables(bijection: Bijection):
    """The density is the base's at the preimage plus the log-determinant, by hand."""
    base = Normal(0.2, 1.3)
    d = TransformedDistribution(base, bijection)
    value = d.sample(jrd.PRNGKey(11), (64,))

    preimage, log_abs_det_jacobian = bijection.inverse(value)
    expected = base.log_prob(preimage) + log_abs_det_jacobian

    assert_allclose(d.log_prob(value), expected, rtol=RTOL, atol=ATOL)


def test_elementwise_density_integrates_to_one():
    d = TransformedDistribution(Normal(0.3, 0.7), Exp())
    grid = jnp.linspace(1e-6, 60.0, 200001)

    integral = jnp.trapezoid(jnp.exp(d.log_prob(grid)), grid)

    assert_allclose(integral, 1.0, rtol=1e-3)


def test_elementwise_keeps_array_valued_base_batched():
    """A base with array parameters stays elementwise, one density per component."""
    base = Normal(jnp.array([-1.0, 0.0, 1.0]), jnp.array([1.0, 2.0, 3.0]))
    d = TransformedDistribution(base, Exp())
    value = d.sample(jrd.PRNGKey(3), (5,))

    assert d.batch_shape == (3,)
    assert jnp.shape(value) == (5, 3)
    assert jnp.shape(d.log_prob(value)) == (5, 3)


def test_sample_is_the_base_pushed_forward():
    """``sample`` must be ``forward`` of the base draw from the very same key."""
    base = Normal(0.5, 2.0)
    bijection = ScalarAffine(1.0, -3.0)
    d = TransformedDistribution(base, bijection)
    key = jrd.PRNGKey(17)

    assert_allclose(
        d.sample(key, (8,)),
        bijection.forward(base.sample(key, (8,)))[0],
        rtol=RTOL,
        atol=ATOL,
    )


@pytest.mark.parametrize("prepend_shape", [(), (2,), (2, 3)])
def test_sample_shape(prepend_shape: tuple[int, ...]):
    d = TransformedDistribution(Normal(jnp.zeros(3), 1.0), Exp())

    samples = d.sample(jrd.PRNGKey(0), prepend_shape)

    assert jnp.shape(samples) == d.shape(prepend_shape)


# ---------------------------------------------------------------------------
# Support
# ---------------------------------------------------------------------------


def test_outside_the_codomain_is_neg_inf():
    """``Exp`` maps onto ``(0, inf)``, so nothing below it has a preimage at all."""
    d = TransformedDistribution(Normal(), Exp())

    with pytest.warns(UserWarning, match="Out-of-support"):
        log_prob = d.log_prob(jnp.array([-2.0, 0.0, 1.0]))

    assert jnp.isneginf(log_prob[0])
    assert jnp.isneginf(log_prob[1])
    assert jnp.isfinite(log_prob[2])


def test_outside_the_base_support_is_neg_inf():
    """``Uniform``'s bounds pull back through the bijection with it."""
    d = TransformedDistribution(Uniform(0.0, 1.0), ScalarAffine(2.0, 4.0))

    with pytest.warns(UserWarning, match="Out-of-support"):
        log_prob = d.log_prob(jnp.array([1.0, 4.0, 7.0]))

    assert jnp.isneginf(log_prob[0])
    assert jnp.isfinite(log_prob[1])
    assert jnp.isneginf(log_prob[2])


def test_support_is_the_codomain_rather_than_the_base_support():
    """The support is which values have a preimage at all; what the base makes of that
    preimage is the base's own business.

    Every positive number has one under ``Exp``, and the ones the uniform base does not
    support are sent to ``-inf`` by its density rather than by this mask -- which is the
    same answer by a different route, and the route that keeps the two supports from
    having to be composed here.
    """
    d = TransformedDistribution(Uniform(0.0, 1.0), Exp())
    value = jnp.array([0.5, 1.5, 2.0, 3.0])

    assert jnp.all(d.support(value))

    with pytest.warns(UserWarning, match="Out-of-support"):
        log_prob = d.log_prob(value)

    # `exp` of `[0, 1]` is `[1, e]`.
    assert_allclose(np.isneginf(np.asarray(log_prob)), [True, False, False, True])


def test_in_support_does_not_warn():
    d = TransformedDistribution(Normal(), Exp())

    log_prob = d.log_prob(jnp.array([0.25, 1.0, 4.0]))

    assert jnp.all(jnp.isfinite(log_prob))


def test_out_of_support_does_not_warn_under_jit():
    d = TransformedDistribution(Normal(), Exp())

    log_prob = jax.jit(lambda x: d.log_prob(x))(jnp.array(-5.0))

    assert jnp.isneginf(log_prob)


def test_support_is_the_codomain():
    """Exactly the values with a preimage, which is what the bijection's codomain is."""
    d = TransformedDistribution(Normal(), Exp())

    assert d.support is Exp().codomain
    assert d.support.event_dim == 0


# ---------------------------------------------------------------------------
# A map over a whole vector
#
# A box whose one bound moves with another component mixes the components of an event
# and returns one log-determinant for the whole of it, so these are the cases that
# exercise `event_ndims > 0`: the base's per-component densities have to be summed
# and the map carried over the batch.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("prepend_shape", [(), (4,), (2, 3)])
def test_vector_map_shapes(prepend_shape: tuple[int, ...]):
    d = flow_dist()

    samples = d.sample(jrd.PRNGKey(1), prepend_shape)

    assert d.batch_shape == ()
    assert d.event_shape == (DIM,)
    assert jnp.shape(samples) == prepend_shape + (DIM,)
    # One density per event, i.e. the event axis is reduced away.
    assert jnp.shape(d.log_prob(samples)) == prepend_shape


def test_vector_map_matches_change_of_variables():
    """The joint density by hand: the base summed over the event, plus the log-
    determinant.
    """
    base = standard_base()
    bijection = flow()
    d = TransformedDistribution(base, bijection)
    value = d.sample(jrd.PRNGKey(6), (16,))

    preimage, log_abs_det_jacobian = bijection.inverse(value)
    expected = jnp.sum(base.log_prob(preimage), axis=-1) + log_abs_det_jacobian

    assert_allclose(d.log_prob(value), expected, rtol=RTOL, atol=ATOL)


def test_vector_map_batches_independently():
    """Each event must be transformed on its own, not mixed with its neighbours."""
    d = flow_dist()
    values = d.sample(jrd.PRNGKey(8), (5,))

    batched = d.log_prob(values)
    looped = jnp.stack([d.log_prob(v) for v in values])

    assert_allclose(batched, looped, rtol=RTOL, atol=ATOL)


def test_vector_map_sample_is_the_base_pushed_forward():
    base = standard_base()
    bijection = flow()
    d = TransformedDistribution(base, bijection)
    key = jrd.PRNGKey(12)

    assert_allclose(
        d.sample(key, (8,)),
        bijection.forward(base.sample(key, (8,)))[0],
        rtol=RTOL,
        atol=ATOL,
    )


def test_an_elementwise_bijection_over_an_event_sums_its_log_determinant():
    """The two log-determinant conventions are reconciled by the event dimensions.

    An elementwise bijection returns one log-determinant per component, and the base
    here declares those components to be one event, so they are summed rather than
    broadcast against a joint density and counted once per component.
    """
    base = standard_base().to_event(1)
    d = TransformedDistribution(base, Exp())
    value = d.sample(jrd.PRNGKey(15), (8,))

    preimage, log_abs_det_jacobian = Exp().inverse(value)
    expected = base.log_prob(preimage) + jnp.sum(log_abs_det_jacobian, axis=-1)

    assert d.event_shape == (DIM,)
    assert jnp.shape(d.log_prob(value)) == (8,)
    assert_allclose(d.log_prob(value), expected, rtol=RTOL, atol=ATOL)


def test_an_inverted_affine_map_over_an_event_has_the_closed_form_density():
    """With ``z = loc + scale * x`` standard normal, ``x`` is normal with mean ``-loc /
    scale`` and scale ``1 / |scale|``.

    An elementwise bijection reports one log-determinant per component where a map over
    a vector reports one per event, so this is where a model that forgot to reduce
    over the components would show up.
    """
    loc = jnp.array([0.5, -1.0, 2.0, 0.0])
    scale = jnp.array([2.0, 0.5, -1.5, 1.0])
    m = TransformedDistribution(
        Normal(jnp.zeros(4), jnp.ones(4)), ScalarAffine(loc, scale).inv
    ).to_event()
    x = jrd.normal(jrd.PRNGKey(11), (8, 4))

    expected = jnp.sum(Normal(-loc / scale, 1.0 / jnp.abs(scale)).log_prob(x), axis=-1)

    assert_allclose(jax.vmap(m.log_prob)(x), expected, rtol=RTOL, atol=ATOL)


def test_a_chain_of_elementwise_maps_inverted_is_a_density_over_an_event():
    base = Normal(jnp.zeros(2), jnp.ones(2))
    m = TransformedDistribution(
        base, Chain((ScalarAffine(0.5, 1.5), Tanh())).inv
    ).to_event()
    grid = jnp.linspace(-0.999, 0.999, 20001)
    points = jnp.stack([grid, jnp.zeros_like(grid)], axis=-1)

    values = jax.vmap(m.log_prob)(points)

    assert values.shape == (20001,)
    assert jnp.all(jnp.isfinite(values))


def test_value_smaller_than_the_event_is_refused():
    d = flow_dist()

    with pytest.raises(ValueError):
        d.log_prob(jnp.asarray(1.0))


def test_value_with_another_event_shape_is_refused():
    """The trailing axes are the event, and the bijection is defined on that one only.

    Left to broadcast this would be read as an event rather than raise, which is why the
    map checks the shape it is handed before doing anything with it.
    """
    d = flow_dist()

    with pytest.raises(ValueError):
        d.log_prob(jnp.ones(DIM + 1))


# ---------------------------------------------------------------------------
# Consistency across transformations
# ---------------------------------------------------------------------------


@pytest.fixture(
    params=["elementwise", "vector"], ids=["elementwise", "vector"], scope="module"
)
def transformed(request: pytest.FixtureRequest) -> TransformedDistribution:
    if request.param == "elementwise":
        return TransformedDistribution(Normal(0.2, 1.3), Chain((ScalarAffine(), Exp())))
    return flow_dist()


def test_log_prob_is_the_change_of_variables(transformed: TransformedDistribution):
    """One inverse pass: the base's density at the preimage, plus the correction."""
    values = transformed.sample(jrd.PRNGKey(22), (8,))
    bijection = transformed.bijection

    preimage, log_abs_det_jacobian = bijection.inverse(values)
    expected = transformed.base_dist.log_prob(preimage) + sum_rightmost(
        log_abs_det_jacobian,
        transformed.event_dim - bijection.codomain.event_dim,
    )

    assert_allclose(transformed.log_prob(values), expected, rtol=RTOL, atol=ATOL)


def test_jit_matches_eager(transformed: TransformedDistribution):
    values = transformed.sample(jrd.PRNGKey(23), (8,))
    expected = transformed.log_prob(values)

    assert_allclose(
        jax.jit(lambda x: transformed.log_prob(x))(values), expected, rtol=RTOL
    )
    assert_allclose(eqx.filter_jit(transformed.log_prob)(values), expected, rtol=RTOL)


def test_vmap_matches_loop(transformed: TransformedDistribution):
    values = transformed.sample(jrd.PRNGKey(24), (8,))

    batched = jax.vmap(transformed.log_prob)(values)
    looped = jnp.stack([transformed.log_prob(v) for v in values])

    assert_allclose(batched, looped, rtol=RTOL, atol=ATOL)


def test_gradient_reaches_the_bijection(transformed: TransformedDistribution):
    """The training path: the loss must have a finite, non-zero gradient everywhere.

    The bijection's parameters are reached through ``inverse``, which is the direction
    ``log_prob`` uses, so a flow that trains at all depends on this.
    """
    values = transformed.sample(jrd.PRNGKey(25), (16,))

    def loss(d: TransformedDistribution) -> Array:
        return -jnp.mean(d.log_prob(values))

    grads = eqx.filter_grad(loss)(transformed)
    leaves = [leaf for leaf in jax.tree_util.tree_leaves(grads) if eqx.is_array(leaf)]

    assert leaves, "expected at least one differentiable leaf"
    assert all(jnp.all(jnp.isfinite(leaf)) for leaf in leaves)
    assert any(jnp.any(leaf != 0.0) for leaf in leaves)


# ---------------------------------------------------------------------------
# Pytree integrity
# ---------------------------------------------------------------------------


def test_survives_jit_boundary(transformed: TransformedDistribution):
    out = jax.jit(lambda x: x)(transformed)

    assert type(out) is type(transformed)
    assert out.batch_shape == transformed.batch_shape
    assert out.event_shape == transformed.event_shape


def test_flatten_unflatten_roundtrip(transformed: TransformedDistribution):
    values = transformed.sample(jrd.PRNGKey(26), (4,))

    leaves, treedef = jax.tree_util.tree_flatten(transformed)
    rebuilt = jax.tree_util.tree_unflatten(treedef, leaves)

    assert type(rebuilt) is type(transformed)
    assert_allclose(rebuilt.log_prob(values), transformed.log_prob(values), rtol=RTOL)


def test_usable_as_cond_operand(transformed: TransformedDistribution):
    value = transformed.sample(jrd.PRNGKey(27))

    taken = jax.lax.cond(
        True,
        lambda d: d.log_prob(value),
        lambda d: d.log_prob(value),
        transformed,
    )

    assert_allclose(taken, transformed.log_prob(value), rtol=RTOL)


def test_no_tracer_leak_log_prob(transformed: TransformedDistribution):
    value = transformed.sample(jrd.PRNGKey(28), (4,))

    with jax.check_tracer_leaks():
        jax.jit(lambda d, x: d.log_prob(x))(transformed, value)


def test_no_tracer_leak_sample(transformed: TransformedDistribution):
    with jax.check_tracer_leaks():
        jax.jit(lambda d, k: d.sample(k, (4,)))(transformed, jrd.PRNGKey(29))


def test_a_box_claimed_after_a_sigmoid_is_the_support():
    """The case a flow squashed onto a box is: a ``Sigmoid`` and then the affine map
    onto the box.

    The chain's codomain is its last member's, and an affine map's is the real line
    unless it claims its domain -- so without the claim the support is the real line, a
    value outside the box is admitted, and the logit of it is a NaN density and not a
    ``-inf`` one. With the claim the box is the support, and everything outside it is
    sent to ``-inf`` before the sigmoid's inverse sees it.
    """
    low, high = jnp.array([3.0, -1.0]), jnp.array([300.0, 1.0])
    base = Normal(jnp.zeros(2), 1.0).to_event(1)
    claimed = TransformedDistribution(
        base,
        [
            Sigmoid(),
            ScalarAffine(low, high - low, domain=constraints.open_interval(0.0, 1.0)),
        ],
    )
    unclaimed = TransformedDistribution(
        base, [Sigmoid(), ScalarAffine(low, high - low)]
    )
    inside = jnp.array([[30.0, 0.2], [299.0, -0.9]])
    outside = jnp.array([[400.0, 0.2], [30.0, 1.0], [2.0, 0.2]])

    assert claimed.support.event_dim == 1
    assert isinstance(claimed.support.base_constraint, constraints.open_interval)
    assert_allclose(np.asarray(claimed.support.base_constraint.lower_bound), low)
    assert_allclose(np.asarray(claimed.support.base_constraint.upper_bound), high)
    assert bool(jnp.all(jnp.isfinite(claimed.log_prob(inside))))
    with pytest.warns(UserWarning, match="Out-of-support"):
        log_prob = claimed.log_prob(outside)
    assert bool(jnp.all(jnp.isneginf(log_prob)))
    draws = claimed.sample(jrd.PRNGKey(0), (256,))
    assert bool(jnp.all(claimed.support(draws)))

    assert unclaimed.support.base_constraint is constraints.real
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert bool(jnp.all(jnp.isnan(unclaimed.log_prob(outside))))
