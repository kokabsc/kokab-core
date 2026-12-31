# Copyright 2026 The Kokab-Core Authors
# SPDX-License-Identifier: Apache-2.0


import jax
import numpy as np
import pytest
from jax import nn as jnn, numpy as jnp, random as jrd
from numpy.testing import assert_allclose

from kokab_core.utils import (
    logsumexp_and_square,
)


@pytest.mark.parametrize("axis", [-1, 0])
def test_both_reductions_are_logsumexp(axis: int) -> None:
    x = jrd.normal(jrd.key(0), (5, 7)) * 30.0
    log_sum, log_sum_sq = logsumexp_and_square(x, axis=axis)
    assert_allclose(log_sum, jnn.logsumexp(x, axis=axis), rtol=1e-6)
    assert_allclose(log_sum_sq, jnn.logsumexp(2.0 * x, axis=axis), rtol=1e-6)


def test_a_slice_of_nothing_is_minus_infinity() -> None:
    x = jnp.array([[0.0, -jnp.inf], [-jnp.inf, -jnp.inf]])
    log_sum, log_sum_sq = logsumexp_and_square(x, axis=-1)
    assert_allclose(log_sum, [0.0, -jnp.inf])
    assert_allclose(log_sum_sq, [0.0, -jnp.inf])


def test_the_gradient_is_logsumexps() -> None:
    x = jrd.normal(jrd.key(1), (4, 6)) * 5.0
    ours = jax.grad(lambda x: jnp.sum(sum(logsumexp_and_square(x, axis=-1))))(x)
    reference = jax.grad(
        lambda x: jnp.sum(jnn.logsumexp(x, axis=-1) + jnn.logsumexp(2.0 * x, axis=-1))
    )(x)
    assert_allclose(ours, reference, rtol=1e-5, atol=1e-6)


# ---------------------------------------------------------------------------
# Sharding helpers
# ---------------------------------------------------------------------------


def test_logsubexp_is_the_log_of_a_difference_of_exponentials() -> None:
    from kokab_core.utils import logsubexp

    np.testing.assert_allclose(
        logsubexp(jnp.log(5.0), jnp.log(3.0)), np.log(2.0), rtol=1e-6
    )
