# Copyright 2026 The Kokab-Core Authors
# SPDX-License-Identifier: Apache-2.0


import numpy as np
import pytest
from jax import numpy as jnp

from kokab_core.distributions import (
    Distribution,
    Gamma,
    InverseGamma,
    Logistic,
    LogNormal,
    MultivariateNormal,
    Normal,
    ScaledDistribution,
    StudentT,
    TruncatedNormal,
    Uniform,
)


# ---------------------------------------------------------------------------
# Multivariate normal parameters
#
# `MultivariateNormal` is parameterised by the Cholesky factor `L` of its
# covariance, not by the covariance itself, so every case below is written as a factor:
# lower triangular with a strictly positive diagonal. `L @ L.T` is the covariance it
# stands for, and is what the tests compare against.
#
# The factors are deliberately not diagonal. A diagonal one makes the distribution a
# product of independent normals, which would leave the triangular solve and the
# correlated sampling path untested.
# ---------------------------------------------------------------------------

#: A 2-D factor with off-diagonal mass, i.e. genuinely correlated components.
MVN_FACTOR_2D = np.array([[1.0, 0.0], [0.5, 2.0]])
#: A 3-D factor, from a covariance with both signs of correlation.
MVN_COV_3D = np.array([[2.0, 0.3, 0.1], [0.3, 1.5, -0.4], [0.1, -0.4, 1.0]])
MVN_FACTOR_3D = np.linalg.cholesky(MVN_COV_3D)
#: Badly conditioned: components correlated at ``0.99``, which is where the triangular
#: solve and the log-determinant are most easily got wrong.
#:
#: The correlation is not pushed further on purpose. The covariance here already has a
#: condition number near ``200``, and the tests that compare two routes to the same
#: density -- ``vmap`` against a loop, ``jit`` against eager -- hold them to ``rtol``
#: near ``float32`` resolution. Past this point those disagree in their last bits for
#: reasons that are a property of floating point rather than of this package, and the
#: tolerance that would admit such a case is too loose to catch what it is there for.
MVN_FACTOR_ILL = np.array([[1.0, 0.0], [0.99, np.sqrt(1.0 - 0.99**2)]])


VALID_DISTRIBUTIONS: list[
    tuple[type[Distribution], dict[str, int | float | np.ndarray | Distribution]]
] = [
    (Normal, {"loc": -1.0, "scale": 10.0}),
    (Normal, {"loc": -2.0, "scale": 0.01}),
    (Normal, {}),
    (Uniform, {"low": -1.0, "high": 10.0}),
    (Uniform, {"low": -2.0, "high": 0.0}),
    (Uniform, {"low": -200.0, "high": -1.0}),
    (Uniform, {"low": -200.0, "high": 10000.0}),
    (Uniform, {"low": 0.0, "high": 1.0}),
    (Uniform, {}),
    (Logistic, {"loc": -1.0, "scale": 10.0}),
    (StudentT, {"df": 3.0, "loc": -1.0, "scale": 10.0}),
    (StudentT, {"df": 1.0}),
    # A batch over `df`, kept where `gammaln` is small. The normaliser is a
    # difference of two `gammaln` terms, and XLA evaluates `lgamma` one way when
    # it folds a closed-over constant and another at run time; once those terms are
    # of order one the two routes differ by more than the tolerance the jit-against-
    # eager tests hold them to, for the reason the MVN factors above give.
    (StudentT, {"df": np.array([2.0, 4.0]), "loc": -1.0, "scale": 10.0}),
    (Logistic, {"loc": -2.0, "scale": 0.01}),
    (Logistic, {}),
    # The positive laws. `InverseGamma` and `LogNormal` are transformed
    # distributions built from keywords, so they are here beside the laws they are
    # built on and not among the wrapped ones below. The inverse-gamma's rates are
    # large so that its log density at a draw sits well away from zero: a change of
    # variables adds a log-determinant XLA folds one way and eager rounds another, a
    # last-bit difference the jit-against-eager tests hold to a relative tolerance a
    # log density near zero cannot meet, for the reason the MVN factors above give.
    (Gamma, {"concentration": 2.5, "rate": 1.5}),
    (Gamma, {"concentration": 1.0}),
    (Gamma, {"concentration": np.array([1.5, 3.0]), "rate": 2.0}),  # batch (2,)
    (InverseGamma, {"concentration": 2.5, "rate": 10.0}),
    (InverseGamma, {"concentration": np.array([2.0, 4.0]), "rate": 10.0}),  # batch (2,)
    (LogNormal, {"loc": 0.3, "scale": 0.7}),
    (LogNormal, {}),
    (LogNormal, {"loc": np.array([-1.0, 0.0, 1.0]), "scale": 0.5}),  # batch (3,)
    # A normal held to an interval. The cases are wide ones -- the density below one
    # everywhere, its log away from zero -- because the log density is a normal's less
    # the log of its mass on the interval, two numbers of order one that XLA rounds one
    # way when it folds the constants and eager rounds another, and the jit-against-
    # eager tests hold the difference to a relative tolerance a log density near zero
    # cannot meet, for the reason the MVN factors above give. Narrow ones, with the
    # density above one at the peak, are checked against the closed form on their own.
    # The gradient test also steps each bound by 1e-3, and a draw within that of a
    # bound would fall off the support and warn; the fixed-key draws of these do not.
    (TruncatedNormal, {"loc": 0.0, "scale": 2.0, "low": -1.0, "high": 1.0}),
    (TruncatedNormal, {"loc": 2.0, "scale": 3.0, "low": -1.0, "high": 1.0}),  # tail
    (
        TruncatedNormal,
        {"loc": np.array([-0.5, 0.0, 0.5]), "scale": 1.0, "low": -1.0, "high": 1.0},
    ),  # batch_shape == (3,) from `loc`
    (
        TruncatedNormal,
        {"loc": 0.5, "scale": 1.0, "low": np.array([-1.0, 0.0]), "high": 2.0},
    ),  # batch_shape == (2,) from a bound
    # Array-valued parameters, so that batch_shape is not always `()` and the
    # broadcasting in `__post_init__` and `unchecked_log_prob` is exercised.
    # Both directions of broadcasting are covered, plus a 2-D batch.
    (
        Normal,
        {"loc": np.array([-1.0, 0.0, 1.0]), "scale": np.array([1.0, 2.0, 3.0])},
    ),  # batch_shape == (3,)
    (Normal, {"loc": 0.0, "scale": np.array([0.5, 2.0])}),  # batch_shape == (2,)
    (Normal, {"loc": np.zeros((2, 3)), "scale": 1.0}),  # batch_shape == (2, 3)
    (
        Uniform,
        {"low": np.array([-1.0, 0.0, 5.0]), "high": np.array([1.0, 10.0, 6.0])},
    ),  # batch_shape == (3,)
    (Uniform, {"low": np.zeros((2, 3)), "high": 1.0}),  # batch_shape == (2, 3)
    (
        Logistic,
        {"loc": np.array([-1.0, 0.0, 1.0]), "scale": np.array([1.0, 2.0, 3.0])},
    ),  # batch_shape == (3,)
    (Logistic, {"loc": np.zeros((2, 3)), "scale": 1.0}),  # batch_shape == (2, 3)
    # The only multivariate distribution here, i.e. the only one whose `event_shape`
    # is not `()`. Its two parameters drop a different number of trailing axes on the
    # way to the batch shape -- `loc` is `batch + (n,)` and `cholesky` is
    # `batch + (n, n)` -- so each broadcasting direction is covered separately.
    (
        MultivariateNormal,
        {"loc": np.zeros(2), "cholesky": np.eye(2)},
    ),  # batch_shape == (), event_shape == (2,)
    (
        MultivariateNormal,
        {"loc": np.array([0.5, -1.0]), "cholesky": MVN_FACTOR_2D},
    ),  # correlated
    (
        MultivariateNormal,
        {"loc": np.array([1.0, -2.0, 0.5]), "cholesky": MVN_FACTOR_3D},
    ),  # event_shape == (3,)
    (
        MultivariateNormal,
        {"loc": np.zeros(2), "cholesky": MVN_FACTOR_ILL},
    ),  # badly conditioned
    (
        MultivariateNormal,
        {
            "loc": np.stack([np.zeros(2), np.ones(2), -np.ones(2)]),
            "cholesky": np.broadcast_to(MVN_FACTOR_2D, (3, 2, 2)),
        },
    ),  # batch_shape == (3,) on both parameters
    (
        MultivariateNormal,
        {"loc": np.zeros((3, 2)), "cholesky": MVN_FACTOR_2D},
    ),  # batch_shape == (3,) from `loc` alone
    (
        MultivariateNormal,
        {"loc": np.zeros(2), "cholesky": np.broadcast_to(MVN_FACTOR_2D, (3, 2, 2))},
    ),  # batch_shape == (3,) from `cholesky` alone
    (
        MultivariateNormal,
        {"loc": np.zeros((2, 3, 2)), "cholesky": MVN_FACTOR_2D},
    ),  # batch_shape == (2, 3)
    # A density times a constant: the one wrapper here, since it is the one built from
    # keywords. A scalar factor, a factor wider than its base (which expands the base),
    # and a factor over a batched multivariate base, so the event is not always empty.
    # The factors are kept small enough that the scaled density stays below one at
    # its mode: XLA folds the factor into the base's own constant under `jit` and
    # rounds that sum once where eager rounds twice, a last-bit difference the
    # jit-against-eager tests hold to a relative tolerance a log density near zero
    # cannot meet, for the reason the MVN factors above give.
    (
        ScaledDistribution,
        {"base_dist": Normal(0.3, 1.2), "log_factor": np.log(2.0)},
    ),  # batch_shape == ()
    (
        ScaledDistribution,
        {"base_dist": Normal(), "log_factor": np.array([-1.0, 0.0, 0.5])},
    ),  # batch_shape == (3,), the base expanded to it
    (
        ScaledDistribution,
        {
            "base_dist": MultivariateNormal(
                loc=np.zeros((3, 2)), cholesky=MVN_FACTOR_2D
            ),
            "log_factor": np.array([-1.0, 0.0, 1.0]),
        },
    ),  # batch_shape == (3,), event_shape == (2,)
]

INVALID_DISTRIBUTIONS: list[
    tuple[type[Distribution], dict[str, int | float | np.ndarray | Distribution]]
] = [
    (Normal, {"loc": -2.0, "scale": -0.01}),
    (Normal, {"loc": -2.0, "scale": jnp.inf}),
    (Normal, {"loc": jnp.inf, "scale": 1.0}),
    (Uniform, {"low": 1.0, "high": 1.0}),
    (Uniform, {"low": 2.0, "high": 1.0}),
    (StudentT, {"df": 0.0}),
    (StudentT, {"df": -1.0}),
    (StudentT, {"df": 3.0, "scale": 0.0}),
    (StudentT, {"df": jnp.inf}),
    (Gamma, {"concentration": 0.0}),
    (Gamma, {"concentration": -1.0}),
    (Gamma, {"concentration": 2.0, "rate": 0.0}),
    (Gamma, {"concentration": 2.0, "rate": -1.0}),
    (InverseGamma, {"concentration": 0.0}),
    (InverseGamma, {"concentration": 2.0, "rate": -1.0}),
    (LogNormal, {"loc": 0.0, "scale": 0.0}),
    (LogNormal, {"loc": 0.0, "scale": -1.0}),
    (TruncatedNormal, {"loc": 0.0, "scale": 0.0, "low": -1.0, "high": 1.0}),
    (TruncatedNormal, {"loc": 0.0, "scale": -1.0, "low": -1.0, "high": 1.0}),
    (TruncatedNormal, {"loc": jnp.inf, "scale": 1.0, "low": -1.0, "high": 1.0}),
    (TruncatedNormal, {"loc": 0.0, "scale": 1.0, "low": 1.0, "high": 1.0}),
    (TruncatedNormal, {"loc": 0.0, "scale": 1.0, "low": 2.0, "high": 1.0}),
    (
        TruncatedNormal,
        {"loc": 0.0, "scale": 1.0, "low": np.array([0.0, 2.0]), "high": 1.0},
    ),
    (Logistic, {"loc": -2.0, "scale": -0.01}),
    (Logistic, {"loc": -2.0, "scale": 0.0}),
    (Logistic, {"loc": -2.0, "scale": jnp.inf}),
    (Logistic, {"loc": jnp.inf, "scale": 1.0}),
    (Logistic, {"loc": np.zeros(2), "scale": np.array([1.0, -1.0])}),
    # A single bad entry in an otherwise valid array must still be rejected.
    (Normal, {"loc": np.zeros(2), "scale": np.array([1.0, -1.0])}),
    (Normal, {"loc": np.array([0.0, np.inf]), "scale": np.ones(2)}),
    (Uniform, {"low": np.array([0.0, 2.0]), "high": np.array([1.0, 1.0])}),
    # `cholesky` is a Cholesky factor, so the constraint on it is triangularity with
    # a positive diagonal -- not the positive-definiteness of the covariance it
    # factors. The first case is the one worth stating explicitly: a symmetric
    # positive-definite matrix is a perfectly good *covariance* and a perfectly bad
    # *factor*, and passing one here is silent rather than loud, because the triangular
    # solve that consumes it simply ignores the upper triangle and returns a density
    # for a different distribution.
    (
        MultivariateNormal,
        {"loc": np.zeros(2), "cholesky": MVN_FACTOR_2D @ MVN_FACTOR_2D.T},
    ),
    (
        MultivariateNormal,
        {"loc": np.zeros(2), "cholesky": np.array([[1.0, 0.5], [0.0, 2.0]])},  # upper
    ),
    (
        MultivariateNormal,
        {"loc": np.zeros(2), "cholesky": np.array([[1.0, 0.0], [0.5, -2.0]])},  # neg
    ),
    (
        MultivariateNormal,
        {
            "loc": np.zeros(2),
            "cholesky": np.array([[1.0, 0.0], [0.5, 0.0]]),
        },  # singular
    ),
    (
        MultivariateNormal,
        {"loc": np.zeros(2), "cholesky": np.array([[1.0, 0.0], [0.5, np.inf]])},
    ),
    (MultivariateNormal, {"loc": np.array([0.0, np.nan]), "cholesky": np.eye(2)}),
    # Shape violations: each parameter carries the event on its trailing axes, so a
    # rank too low is a missing event rather than an empty batch.
    (MultivariateNormal, {"loc": 0.0, "cholesky": np.eye(2)}),  # scalar loc
    (MultivariateNormal, {"loc": np.zeros(2), "cholesky": np.ones(2)}),  # 1-D cholesky
    (
        MultivariateNormal,
        {"loc": np.zeros(2), "cholesky": np.ones((2, 3))},
    ),  # not square
    (MultivariateNormal, {"loc": np.zeros(3), "cholesky": np.eye(2)}),  # event mismatch
    (
        MultivariateNormal,
        {  # batch shapes that cannot be broadcast against one another
            "loc": np.zeros((3, 2)),
            "cholesky": np.broadcast_to(np.eye(2), (4, 2, 2)),
        },
    ),
    # A factor that is not one constant per member of the base's batch, one that is
    # not a number a fit can walk, and ones that are the logarithm of no constant.
    (
        ScaledDistribution,
        {"base_dist": Normal(np.zeros(3), 1.0), "log_factor": np.zeros(2)},
    ),
    (ScaledDistribution, {"base_dist": Normal(), "log_factor": 3}),
    (ScaledDistribution, {"base_dist": Normal(), "log_factor": np.nan}),
    (ScaledDistribution, {"base_dist": Normal(), "log_factor": np.inf}),
    (
        ScaledDistribution,
        {"base_dist": Normal(), "log_factor": np.array([0.0, -np.inf])},
    ),
]


@pytest.fixture(scope="module", params=VALID_DISTRIBUTIONS)
def dist_and_params(
    request: pytest.FixtureRequest,
) -> tuple[type[Distribution], dict[str, int | float | np.ndarray | Distribution]]:
    dist, params = request.param
    return dist, params
