# Copyright 2026 The Kokab-Core Authors
# SPDX-License-Identifier: Apache-2.0


import equinox as eqx
import jax
import numpy as np
import pytest
from conftest import MVN_FACTOR_2D
from jax import numpy as jnp, random as jrd
from jaxtyping import Array

import kokab_core
from kokab_core.distributions import (
    Distribution,
    Mixture,
    MultivariateNormal,
    Normal,
    Uniform,
)
from tests.conftest import FlatRate


Z_MAX = 1.9


def members() -> list[Distribution]:
    """Three densities over the same two-component event, told apart by their
    parameters.
    """
    return [
        Normal(loc=np.array([1.0, -1.0]), scale=0.5).to_event(1),
        Normal(loc=np.zeros(2), scale=2.0).to_event(1),
        MultivariateNormal(loc=np.zeros(2), cholesky=MVN_FACTOR_2D),
    ]


def reference_log_prob(dists: list[Distribution], value: Array) -> np.ndarray:
    r"""The average of the members' densities, in ``float64`` and without a
    ``logsumexp``.

    Exponentiated, averaged and logged again, which is the definition rather than the
    implementation: the two agree only if the shifted sum the implementation takes is
    shifted back correctly, and at these magnitudes ``float64`` has the room to say so.
    """
    densities = np.stack([
        np.exp(np.asarray(dist.log_prob(value), dtype=np.float64)) for dist in dists
    ])
    return np.log(densities.mean(axis=0))


# ---------------------------------------------------------------------------
# The density
# ---------------------------------------------------------------------------


def test_the_density_is_the_average_of_the_members() -> None:
    """Which is the whole of what a mixture claims, written out again."""
    dists = members()
    mixture = Mixture(dists)
    value = jrd.normal(jrd.key(0), (16, 2))

    np.testing.assert_allclose(
        np.asarray(mixture.log_prob(value), dtype=np.float64),
        reference_log_prob(dists, value),
        rtol=1e-5,
    )


def test_a_mixture_of_one_is_that_one() -> None:
    """The average of a single density is that density, to the last bit."""
    only = Normal(loc=np.array([1.0, -1.0]), scale=0.5).to_event(1)
    value = jrd.normal(jrd.key(1), (8, 2))

    np.testing.assert_allclose(
        np.asarray(Mixture([only]).log_prob(value)),
        np.asarray(only.log_prob(value)),
        rtol=1e-6,
    )


def test_the_members_are_weighted_equally() -> None:
    """Two copies of one density weigh the same as one of it, and adding a third that is
    elsewhere pulls the average down by exactly a third of the way.
    """
    here = Normal(loc=0.0, scale=1.0)
    value = jnp.zeros(())

    doubled = Mixture([here, here]).log_prob(value)
    np.testing.assert_allclose(
        np.asarray(doubled), np.asarray(here.log_prob(value)), rtol=1e-6
    )

    far = Normal(loc=50.0, scale=1.0)
    thirds = Mixture([here, here, far]).log_prob(value)
    np.testing.assert_allclose(
        float(thirds), float(here.log_prob(value)) + np.log(2.0 / 3.0), rtol=1e-6
    )


def test_an_average_of_rate_densities_is_a_rate_density() -> None:
    """Two constant rates of ten and thirty average to twenty: the average carries the
    constant rather than dividing it away, and draws from its members' shapes all the
    same.
    """
    mixture = Mixture([
        FlatRate(Z_MAX, jnp.log(10.0)),
        FlatRate(Z_MAX, jnp.log(30.0)),
    ])

    np.testing.assert_allclose(
        np.asarray(jnp.exp(mixture.log_prob(jnp.linspace(0.1, 1.8, 5)))),
        np.full(5, 20.0),
        rtol=1e-5,
    )
    draws = mixture.sample(jrd.key(7), (64,))
    assert draws.shape == (64,)
    assert bool(jnp.all((draws > 0.0) & (draws < Z_MAX)))


def test_a_value_no_member_reaches_is_minus_infinity() -> None:
    """And the gradient that comes back from it is finite.

    Every member sends a value outside its support to :math:`-\\infty`, so the mixture's
    average is a logarithm of zero -- whose derivative, taken naively, is zero over
    zero. That NaN would come back through the reverse pass even though the value never
    came out, which is the failure the substitution in ``log_prob`` exists to prevent.
    """
    mixture = Mixture([
        FlatRate(Z_MAX, jnp.log(10.0)),
        FlatRate(Z_MAX, jnp.log(30.0)),
    ])
    outside = jnp.asarray([-1.0, 5.0])

    with pytest.warns(UserWarning, match="Out-of-support"):
        log_prob = mixture.log_prob(outside)
    assert bool(jnp.all(jnp.isneginf(log_prob)))

    with pytest.warns(UserWarning, match="Out-of-support"):
        grads = eqx.filter_grad(
            lambda m: jnp.sum(jnp.nan_to_num(m.log_prob(outside), neginf=0.0))
        )(mixture)

    for leaf in jax.tree.leaves(eqx.filter(grads, eqx.is_inexact_array)):
        assert bool(jnp.all(jnp.isfinite(leaf)))


def test_every_member_receives_a_gradient() -> None:
    """Nothing learnable is hidden behind the average."""
    mixture = Mixture(members())
    value = jrd.normal(jrd.key(2), (16, 2))

    grads = eqx.filter_grad(lambda m: jnp.sum(m.log_prob(value)))(mixture)

    for dist in grads.dists:
        leaves = jax.tree.leaves(eqx.filter(dist, eqx.is_inexact_array))
        assert leaves
        assert any(bool(jnp.any(leaf != 0.0)) for leaf in leaves)


# ---------------------------------------------------------------------------
# Shapes and draws
# ---------------------------------------------------------------------------


def test_the_shapes_are_the_members_lined_up() -> None:
    mixture = Mixture(members())

    assert mixture.batch_shape == ()
    assert mixture.event_shape == (2,)
    assert mixture.shape((5,)) == (5, 2)


def test_the_batch_shapes_are_broadcast_and_the_members_widened_once() -> None:
    """Widened at construction rather than at every call, so that a draw of one member
    is a draw of all of them.
    """
    narrow = Normal(loc=np.zeros(2)).to_event(1)
    wide = Normal(loc=np.zeros((4, 2))).to_event(1)

    mixture = Mixture([narrow, wide])

    assert mixture.batch_shape == (4,)
    assert all(dist.batch_shape == (4,) for dist in mixture.dists)
    assert mixture.log_prob(jnp.zeros((3, 4, 2))).shape == (3, 4)


@pytest.mark.parametrize("sample_shape", [(), (5,), (2, 3)])
def test_a_draw_has_the_shape_it_promises(sample_shape: tuple[int, ...]) -> None:
    mixture = Mixture(members())

    assert mixture.sample(jrd.key(3), sample_shape).shape == mixture.shape(sample_shape)


def test_the_draws_come_from_the_members_in_equal_parts() -> None:
    """A member is chosen uniformly, which is the sampling counterpart of the equal
    weights.

    Two densities far enough apart that a draw says which it came from, so counting is
    the whole test. Four thousand of them puts three binomial standard deviations at
    about two and a half per cent.
    """
    mixture = Mixture([Normal(loc=-100.0, scale=1.0), Normal(loc=100.0, scale=1.0)])

    draws = np.asarray(mixture.sample(jrd.key(0xD4), (4000,)))
    from_the_first = float(np.mean(draws < 0.0))

    assert abs(from_the_first - 0.5) < 0.03


def test_two_keys_draw_differently_and_one_key_draws_the_same() -> None:
    mixture = Mixture(members())

    np.testing.assert_array_equal(
        np.asarray(mixture.sample(jrd.key(4), (8,))),
        np.asarray(mixture.sample(jrd.key(4), (8,))),
    )
    assert not np.array_equal(
        np.asarray(mixture.sample(jrd.key(4), (8,))),
        np.asarray(mixture.sample(jrd.key(5), (8,))),
    )


# ---------------------------------------------------------------------------
# What is refused
# ---------------------------------------------------------------------------


def test_an_empty_mixture_is_refused() -> None:
    with pytest.raises(ValueError, match="at least one distribution"):
        Mixture([])


def test_something_that_is_not_a_distribution_is_refused() -> None:
    with pytest.raises(ValueError, match="must be a distribution"):
        Mixture([Normal(), "not a density"])  # pyright: ignore


def test_members_over_different_events_are_refused() -> None:
    with pytest.raises(ValueError, match="different events"):
        Mixture([
            Normal(loc=np.zeros(2)).to_event(1),
            Normal(loc=np.zeros(3)).to_event(1),
        ])


def test_members_with_different_supports_are_refused() -> None:
    """The average is defined on the union of the two, and this class does not carry
    one.
    """
    with pytest.raises(ValueError, match="union"):
        Mixture([
            Normal(loc=np.zeros(2)).to_event(1),
            Uniform(low=np.zeros(2), high=1.0).to_event(1),
        ])


def test_supports_carrying_arrays_are_compared_by_value() -> None:
    """Two intervals are the same support when their bounds are, and a constraint's
    bounds are arrays.

    Worth its own test because the comparison is between modules holding arrays rather
    than between two names, so what it returns is an array too, and the accepted case is
    the one that would go wrong quietly.
    """
    low, high = np.zeros(2), 1.0
    same = Mixture([
        Uniform(low=low, high=high).to_event(1),
        Uniform(low=low, high=high).to_event(1),
    ])
    assert same.event_shape == (2,)

    with pytest.raises(ValueError, match="union"):
        Mixture([
            Uniform(low=low, high=high).to_event(1),
            Uniform(low=low, high=2.0).to_event(1),
        ])


# ---------------------------------------------------------------------------
# What it is
# ---------------------------------------------------------------------------


def test_a_mixture_is_a_distribution() -> None:
    assert issubclass(Mixture, Distribution)


def test_it_is_reachable_from_the_top_level() -> None:
    assert kokab_core.distributions.Mixture is Mixture


def test_a_mixture_of_mixtures_is_a_mixture() -> None:
    """Nothing about a member says it may not itself be an average."""
    inner = Mixture(members())
    outer = Mixture([inner, Normal(loc=np.zeros(2), scale=3.0).to_event(1)])
    value = jrd.normal(jrd.key(6), (8, 2))

    np.testing.assert_allclose(
        np.asarray(outer.log_prob(value), dtype=np.float64),
        reference_log_prob(
            [inner, Normal(loc=np.zeros(2), scale=3.0).to_event(1)], value
        ),
        rtol=1e-5,
    )
