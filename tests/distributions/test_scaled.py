# Copyright 2026 The Kokab-Core Authors
# SPDX-License-Identifier: Apache-2.0


import equinox as eqx
import h5py
import jax
import numpy as np
import pytest
from jax import numpy as jnp, random as jrd
from numpy.testing import assert_allclose

from kokab_core import constraints
from kokab_core.distributions import (
    Blockwise,
    Distribution,
    ExpandedDistribution,
    Independent,
    Mixture,
    Normal,
    ScaledDistribution,
    Uniform,
)
from tests.conftest import FlatRate


KEY = jrd.key(0x5CA1)
LOG_FACTOR = jnp.log(7.5)


def base() -> Distribution:
    return Blockwise([Uniform(0.0, 1.0), Normal(jnp.zeros(()), 2.0)])


def test_the_density_is_the_bases_plus_the_factor() -> None:
    inner = base()
    model = ScaledDistribution(inner, LOG_FACTOR)
    value = inner.sample(KEY, (5,))

    assert model.batch_shape == inner.batch_shape
    assert model.event_shape == inner.event_shape
    assert model.support == inner.support
    assert model.base_dist is inner
    assert_allclose(
        np.asarray(model.log_prob(value)),
        np.asarray(inner.log_prob(value)) + float(LOG_FACTOR),
        rtol=1e-6,
    )


def test_the_draw_is_the_bases() -> None:
    inner = base()
    model = ScaledDistribution(inner, LOG_FACTOR)

    np.testing.assert_array_equal(
        np.asarray(model.sample(KEY, (5,))), np.asarray(inner.sample(KEY, (5,)))
    )


def test_off_the_support_is_neg_inf_and_warns_once() -> None:
    model = ScaledDistribution(Uniform(0.0, 1.0), LOG_FACTOR)

    with pytest.warns(UserWarning, match="Out-of-support") as record:
        log_prob = model.log_prob(jnp.asarray([0.5, 2.0]))

    # One warning and not two: the wrapper leaves the support check to the base.
    assert len(record) == 1
    assert np.isfinite(float(log_prob[0]))
    assert float(log_prob[1]) == -np.inf


def test_the_factor_is_a_leaf_the_density_moves_with() -> None:
    model = ScaledDistribution(Normal(), LOG_FACTOR)
    value = jnp.asarray(0.3)

    moved = eqx.tree_at(lambda m: m.log_factor, model, jnp.asarray(0.0))
    gradient = eqx.filter_grad(lambda m: m.log_prob(value))(model)

    assert float(moved.log_factor) == 0.0
    assert float(model.log_factor) == float(LOG_FACTOR)
    assert_allclose(float(moved.log_prob(value)), float(Normal().log_prob(value)))
    assert_allclose(float(gradient.log_factor), 1.0)


def test_a_wider_factor_expands_the_base() -> None:
    model = ScaledDistribution(Normal(), jnp.asarray([0.0, 1.0, 2.0]))
    draws = model.sample(KEY, (4,))

    assert model.batch_shape == (3,)
    assert model.event_shape == ()
    assert isinstance(model.base_dist, ExpandedDistribution)
    assert draws.shape == (4, 3)
    # Independent draws along the new axis, not one draw repeated three times.
    assert not np.allclose(np.asarray(draws[:, 0]), np.asarray(draws[:, 1]))
    assert model.log_prob(draws).shape == (4, 3)
    assert_allclose(
        np.asarray(model.log_prob(draws)),
        np.asarray(Normal().log_prob(draws)) + np.array([0.0, 1.0, 2.0]),
        rtol=1e-6,
    )


def test_a_factor_that_fits_leaves_the_base_alone() -> None:
    inner = Normal(jnp.zeros((2, 3)), 1.0)
    model = ScaledDistribution(inner, jnp.asarray([0.0, 1.0, 2.0]))

    assert model.base_dist is inner
    assert model.batch_shape == (2, 3)
    assert_allclose(
        np.asarray(model.log_prob(jnp.zeros((2, 3)))),
        np.asarray(inner.log_prob(jnp.zeros((2, 3)))) + np.array([0.0, 1.0, 2.0]),
        rtol=1e-6,
    )


def test_the_wrappers_wrap_it() -> None:
    model = ScaledDistribution(Normal(jnp.zeros(3), 1.0), jnp.asarray([0.0, 1.0, 2.0]))
    value = jnp.ones(3)

    event = model.to_event(1)
    wider = model.expand((2, 3))

    assert isinstance(event, Independent)
    assert isinstance(event.base_dist, ScaledDistribution)
    assert event.event_shape == (3,)
    # One factor per component, summed as the components' densities are.
    assert_allclose(
        float(event.log_prob(value)),
        float(Normal(jnp.zeros(3), 1.0).to_event(1).log_prob(value)) + 3.0,
        rtol=1e-6,
    )
    assert isinstance(wider, ExpandedDistribution)
    assert wider.log_prob(jnp.ones((2, 3))).shape == (2, 3)


def test_scaling_a_rate_is_a_rate_of_the_scaled_amplitude() -> None:
    scaled = Blockwise([
        Normal(jnp.zeros(2), 1.0),
        ScaledDistribution(FlatRate(1.9, jnp.log(3.0)), jnp.log(4.0)),
    ])
    reference = Blockwise([Normal(jnp.zeros(2), 1.0), FlatRate(1.9, jnp.log(12.0))])
    value = reference.sample(KEY, (6,))

    assert_allclose(
        np.asarray(scaled.log_prob(value)),
        np.asarray(reference.log_prob(value)),
        rtol=1e-6,
    )


def test_a_mixture_takes_them_as_members() -> None:
    one = ScaledDistribution(base(), jnp.log(2.0))
    two = ScaledDistribution(base(), jnp.log(2.0))
    value = one.sample(KEY, (4,))

    mixture = Mixture([one, two])

    assert_allclose(
        np.asarray(mixture.log_prob(value)), np.asarray(one.log_prob(value)), rtol=1e-6
    )


def test_log_prob_under_jit_matches_eager() -> None:
    model = ScaledDistribution(Normal(), jnp.asarray([0.0, 1.0]))
    value = jnp.asarray([[0.1, -0.2], [1.5, 0.3]])

    assert_allclose(
        np.asarray(jax.jit(lambda m, v: m.log_prob(v))(model, value)),
        np.asarray(model.log_prob(value)),
        rtol=1e-6,
    )


def test_it_round_trips(tmp_path) -> None:
    model = ScaledDistribution(base(), LOG_FACTOR)
    path = str(tmp_path / "model.h5")

    model.serialize(path, "model")
    back = Distribution.deserialize(path, "model")

    assert isinstance(back, ScaledDistribution)
    assert isinstance(back.base_dist, Blockwise)
    assert_allclose(float(back.log_factor), float(LOG_FACTOR))
    with h5py.File(path, "r") as f:
        assert f["model"].attrs["distribution"] == "ScaledDistribution"
        assert isinstance(f["model/log_factor"], h5py.Dataset)
        assert f["model/base_dist"].attrs["distribution"] == "Blockwise"


def test_a_wider_factor_round_trips_as_itself(tmp_path) -> None:
    model = ScaledDistribution(Normal(), jnp.asarray([0.0, 1.0, 2.0]))
    path = str(tmp_path / "model.h5")

    model.serialize(path, "model")
    back = Distribution.deserialize(path, "model")

    assert eqx.tree_equal(model, back)
    assert back.batch_shape == (3,)


def test_a_file_without_the_factor_is_refused(tmp_path) -> None:
    model = ScaledDistribution(base(), LOG_FACTOR)
    path = str(tmp_path / "model.h5")
    model.serialize(path, "model")
    with h5py.File(path, "a") as f:
        del f["model/log_factor"]

    with pytest.raises(ValueError, match="log_factor"):
        Distribution.deserialize(path, "model")


@pytest.mark.parametrize(
    ("inner", "log_factor", "match"),
    [
        (constraints.real, 0.0, "Distribution"),
        (Normal(), 3, "floating-point"),
        (Normal(), True, "floating-point"),
        (Normal(), np.array([1, 2]), "floating-point"),
        (Normal(), np.nan, "log_factor"),
        (Normal(), np.inf, "log_factor"),
        (Normal(), np.array([0.0, -np.inf]), "log_factor"),
        (Normal(jnp.zeros(3), 1.0), np.zeros(2), "broadcast"),
        (Normal(jnp.zeros((2, 3)), 1.0), np.zeros((3, 1)), "broadcast"),
    ],
)
def test_what_is_not_a_density_times_a_constant_is_refused(
    inner, log_factor, match
) -> None:
    with pytest.raises(ValueError, match=match):
        ScaledDistribution(inner, log_factor)  # pyright: ignore
