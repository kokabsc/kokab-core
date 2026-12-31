# Copyright 2026 The Kokab-Core Authors
# SPDX-License-Identifier: Apache-2.0


from typing import Any, NamedTuple

import equinox as eqx
import numpy as np
import pytest
from jax import numpy as jnp, random as jrd
from jaxtyping import Array, PRNGKeyArray

from kokab_core import constraints
from kokab_core.bijections import (
    Bijection,
    Box,
    Chain,
    Exp,
    Power,
    ScalarAffine,
    ScalarLoc,
    ScalarScale,
    Sigmoid,
    Softplus,
    Tanh,
)


def sample_domain(
    key: PRNGKeyArray, domain: tuple[float, float], shape: tuple[int, ...]
) -> Array:
    """Draws from the open interval ``domain``, with shape ``shape``.

    Endpoints are shrunk inwards by a small margin so that open domains such as
    ``Sigmoid``'s codomain never see an exact boundary value.
    """
    low, high = domain
    margin = 1e-3 * (high - low)
    return jrd.uniform(key, shape, minval=low + margin, maxval=high - margin)


class BijectionCase(NamedTuple):
    """A bijection together with everything needed to exercise it numerically.

    A bijection is only a bijection on its own domain, and its parameters may be array-
    valued, so a bare ``(cls, params)`` pair is not enough to build a valid input for
    it. Each case therefore also carries

    domain The open interval of ``forward`` inputs on which the map is invertible and
    numerically well conditioned in ``float32``. Inputs are drawn from here. param_shape
    The broadcast shape of the parameters, i.e. the batch shape the bijection imposes on
    its output regardless of the input shape. static Configuration the map carries but
    is not differentiated with respect to -- a claimed domain -- passed at construction
    beside the parameters and left out of every test that perturbs them.
    """

    bijection: type[Bijection]
    params: dict[str, int | float | np.ndarray]
    domain: tuple[float, float]
    param_shape: tuple[int, ...] = ()
    static: dict[str, Any] = {}

    def build(self) -> Bijection:
        return self.bijection(**self.params, **self.static)  # pyright: ignore

    def sample(self, key: PRNGKeyArray, sample_shape: tuple[int, ...] = ()) -> Array:
        """Draws inputs for ``forward`` of shape ``sample_shape + param_shape``."""
        return sample_domain(key, self.domain, sample_shape + self.param_shape)


#: The bijections under test.
#:
#: The list deliberately covers, for every implementation:
#:
#: * default construction, where the class has defaults;
#: * an orientation-reversing instance (negative ``scale``/``exponent``), so that the
#:   absolute value in the returned log-Jacobian is actually exercised;
#: * a badly scaled instance, so that a formula that is only accurate near unity is
#:   caught;
#: * array-valued parameters, so ``param_shape`` is not always ``()`` and the
#:   broadcasting against the input is exercised, including a 2-D batch.
BIJECTIONS: list[BijectionCase] = [
    # ---------------------------------------------------------------- affine
    BijectionCase(ScalarAffine, {}, (-5.0, 5.0)),
    BijectionCase(ScalarAffine, {"loc": 1.0, "scale": 2.0}, (-5.0, 5.0)),
    BijectionCase(ScalarAffine, {"loc": -1.0, "scale": 2.0}, (-5.0, 5.0)),
    BijectionCase(ScalarAffine, {"loc": 2.5, "scale": -3.0}, (-5.0, 5.0)),
    BijectionCase(ScalarAffine, {"loc": 0.0, "scale": 1e-3}, (-5.0, 5.0)),
    BijectionCase(ScalarAffine, {"loc": -20.0, "scale": 1e3}, (-5.0, 5.0)),
    BijectionCase(
        ScalarAffine,
        {"loc": np.array([-1.0, 0.0, 1.0]), "scale": np.array([1.0, 2.0, -3.0])},
        (-5.0, 5.0),
        (3,),
    ),
    BijectionCase(
        ScalarAffine,
        {"loc": np.zeros((2, 3)), "scale": np.full((2, 3), 2.0)},
        (-5.0, 5.0),
        (2, 3),
    ),
    # A claimed domain: the map is the same map, and the inputs are drawn from what
    # was claimed -- the unit interval a `Sigmoid` hands on, or a half-line.
    BijectionCase(
        ScalarAffine,
        {"loc": 3.0, "scale": 297.0},
        (0.0, 1.0),
        static={"domain": constraints.open_interval(0.0, 1.0)},
    ),
    BijectionCase(
        ScalarAffine,
        {"loc": 1.0, "scale": -2.0},
        (0.0, 1.0),
        static={"domain": constraints.interval(0.0, 1.0)},
    ),
    BijectionCase(
        ScalarAffine,
        {"loc": np.array([3.0, -1.0]), "scale": np.array([297.0, 2.0])},
        (0.0, 1.0),
        (2,),
        static={"domain": constraints.open_interval(0.0, 1.0)},
    ),
    BijectionCase(
        ScalarAffine,
        {"loc": 1.0, "scale": -0.5},
        (0.0, 5.0),
        static={"domain": constraints.positive},
    ),
    BijectionCase(ScalarLoc, {}, (-5.0, 5.0)),
    BijectionCase(ScalarLoc, {"loc": 3.0}, (-5.0, 5.0)),
    BijectionCase(ScalarLoc, {"loc": -1e2}, (-5.0, 5.0)),
    BijectionCase(ScalarLoc, {"loc": np.array([-1.0, 0.0, 1.0])}, (-5.0, 5.0), (3,)),
    BijectionCase(ScalarScale, {}, (-5.0, 5.0)),
    BijectionCase(ScalarScale, {"scale": 2.0}, (-5.0, 5.0)),
    BijectionCase(ScalarScale, {"scale": -2.0}, (-5.0, 5.0)),
    BijectionCase(ScalarScale, {"scale": 1e-3}, (-5.0, 5.0)),
    BijectionCase(
        ScalarScale, {"scale": np.array([0.5, -1.0, 2.0])}, (-5.0, 5.0), (3,)
    ),
    # ------------------------------------------------------------ elementwise
    # `Exp` maps onto `(0, inf)`; keep the range away from `float32` overflow.
    BijectionCase(Exp, {}, (-10.0, 10.0)),
    # `arctanh` amplifies error by `1 / (1 - y ** 2)`, so stay off the asymptotes.
    BijectionCase(Tanh, {}, (-2.5, 2.5)),
    BijectionCase(Sigmoid, {}, (-5.0, 5.0)),
    BijectionCase(Softplus, {}, (-3.0, 5.0)),
    # ------------------------------------------------------------------- box
    # The bounds are static, so they go in `static` and there is no parameter to
    # perturb; what is exercised is the map onto a wide box, a box below zero, and one
    # box per component.
    BijectionCase(Box, {}, (-5.0, 5.0), static={"low": 3.0, "high": 300.0}),
    BijectionCase(Box, {}, (-5.0, 5.0), static={"low": -2.0, "high": -0.5}),
    BijectionCase(
        Box,
        {},
        (-5.0, 5.0),
        (3,),
        static={"low": np.array([-1.0, 2.0, 0.0]), "high": np.array([1.0, 5.0, 0.5])},
    ),
    # ----------------------------------------------------------------- power
    # `Power` is only invertible on `(0, inf)` for a general real exponent, and
    # `exponent == 0` is not a bijection at all, so both are kept out of the domain.
    BijectionCase(Power, {"exponent": 2.0}, (0.5, 3.0)),
    BijectionCase(Power, {"exponent": 3.0}, (0.5, 3.0)),
    BijectionCase(Power, {"exponent": 0.5}, (0.5, 3.0)),
    BijectionCase(Power, {"exponent": 1.0}, (0.5, 3.0)),
    BijectionCase(Power, {"exponent": -1.0}, (0.5, 3.0)),
    BijectionCase(Power, {"exponent": -2.5}, (0.5, 3.0)),
    BijectionCase(Power, {"exponent": np.array([2.0, 0.5, -1.5])}, (0.5, 3.0), (3,)),
]

#: Parameters that must be rejected by ``__check_init__``.
#:
#: Every constrained field is covered by a scalar violation and by an array whose
#: entries are valid except for one, since a check that forgets to reduce over the
#: array would still pass the scalar cases.
INVALID_BIJECTIONS: list[tuple[type[Bijection], dict[str, Any]]] = [
    (ScalarAffine, {"loc": jnp.inf, "scale": 1.0}),
    # A domain whose image under the map is nothing a constraint names.
    (ScalarAffine, {"loc": 0.0, "scale": 1.0, "domain": constraints.simplex}),
    (ScalarAffine, {"loc": 0.0, "scale": 1.0, "domain": constraints.real_vector}),
    (ScalarAffine, {"loc": -jnp.inf, "scale": 1.0}),
    (ScalarAffine, {"loc": jnp.nan, "scale": 1.0}),
    (ScalarAffine, {"loc": 0.0, "scale": jnp.inf}),
    (ScalarAffine, {"loc": 0.0, "scale": jnp.nan}),
    (ScalarAffine, {"loc": np.array([0.0, np.inf]), "scale": np.ones(2)}),
    (ScalarAffine, {"loc": np.zeros(2), "scale": np.array([1.0, np.nan])}),
    # A box is empty when an end is missing or the two ends touch or cross, in any
    # component.
    (Box, {"low": 1.0, "high": 1.0}),
    (Box, {"low": 2.0, "high": 1.0}),
    (Box, {"low": np.zeros(2), "high": np.array([1.0, 0.0])}),
    (Box, {"low": -jnp.inf, "high": 1.0}),
    (Box, {"low": 0.0, "high": jnp.inf}),
    (Box, {"low": jnp.nan, "high": 1.0}),
    (Box, {"low": 0.0, "high": jnp.nan}),
    (Box, {"low": np.zeros(2), "high": np.array([1.0, np.nan])}),
    (ScalarLoc, {"loc": jnp.inf}),
    (ScalarLoc, {"loc": jnp.nan}),
    (ScalarLoc, {"loc": np.array([0.0, -np.inf])}),
    (ScalarScale, {"scale": jnp.inf}),
    (ScalarScale, {"scale": jnp.nan}),
    (ScalarScale, {"scale": np.array([1.0, np.inf])}),
    (Power, {"exponent": jnp.inf}),
    (Power, {"exponent": jnp.nan}),
    (Power, {"exponent": np.array([2.0, np.inf])}),
]


def bijection_ids(cases: list[BijectionCase]) -> list[str]:
    """Stable, human-readable test ids.

    ``BijectionCase`` holds a ``dict`` and so is unhashable; the index keeps ids unique
    for the several cases that share a class.
    """
    return [f"{i}_{case.bijection.__name__}" for i, case in enumerate(cases)]


@pytest.fixture(scope="module", params=BIJECTIONS, ids=bijection_ids(BIJECTIONS))
def bijection_case(request: pytest.FixtureRequest) -> BijectionCase:
    return request.param


# ---------------------------------------------------------------------------
# Chains
#
# `Chain` composes members of any class, so its cases are written out as whole chains
# rather than built from `BIJECTIONS`: what has to be covered is the combinations, not
# the members, which the cases above already exercise on their own.
# ---------------------------------------------------------------------------


class ChainCase(NamedTuple):
    """A chain together with a domain on which the *composition* is well conditioned.

    ``domain`` is not the intersection of the members' own domains: a member only ever
    sees what the one before it produced, so the interval has to be narrow enough that
    nothing downstream is driven into its ill conditioned region. It is stated per chain
    for that reason rather than derived.
    """

    name: str
    bijections: tuple[Bijection, ...]
    domain: tuple[float, float]
    param_shape: tuple[int, ...] = ()

    def build(self) -> Chain:
        return Chain(self.bijections)

    def sample(self, key: PRNGKeyArray, sample_shape: tuple[int, ...] = ()) -> Array:
        return sample_domain(key, self.domain, sample_shape + self.param_shape)


#: The chains under test.
#:
#: The list deliberately covers:
#:
#: * a chain of one, which must be the member itself;
#: * a chain whose members are *all* parameterless, i.e. one whose array leaves are
#:   empty -- an implementation that steps over the leaves rather than over the members
#:   sees no member at all here;
#: * chains mixing parameterised with parameterless members, where the leaves belong to
#:   some members and not others;
#: * members of different classes with differently shaped parameters, which is what
#:   rules out stacking them into one batched module;
#: * an orientation-reversing member, so the absolute value in the sum is exercised;
#: * array-valued parameters, including a 2-D batch;
#: * a chain nested inside a chain.
CHAINS: list[ChainCase] = [
    ChainCase("single_parameterised", (ScalarAffine(1.0, 2.0),), (-3.0, 3.0)),
    ChainCase("single_parameterless", (Tanh(),), (-2.5, 2.5)),
    # No array leaf anywhere in the chain.
    ChainCase("parameterless_only", (Tanh(), Sigmoid()), (-2.5, 2.5)),
    ChainCase("affine_then_exp", (ScalarAffine(0.5, 0.3), Exp()), (-3.0, 3.0)),
    # The chain a model squashed onto a box ends in; its codomain is the box.
    ChainCase(
        "sigmoid_then_bounded_affine",
        (
            Sigmoid(),
            ScalarAffine(3.0, 297.0, domain=constraints.open_interval(0.0, 1.0)),
        ),
        (-3.0, 3.0),
    ),
    # The same box as one member: what a model squashed onto a box ends in now.
    ChainCase("affine_then_box", (ScalarAffine(0.5, 2.0), Box(-1.0, 4.0)), (-3.0, 3.0)),
    # `scale=-2` reverses orientation, so the log-Jacobian is only right if the
    # absolute value survives the sum.
    ChainCase(
        "exp_then_reversing_affine", (Exp(), ScalarAffine(1.0, -2.0)), (-3.0, 3.0)
    ),
    ChainCase("three_mixed", (ScalarScale(0.5), Tanh(), ScalarLoc(1.0)), (-4.0, 4.0)),
    ChainCase("softplus_then_power", (Softplus(), Power(2.0)), (-2.0, 3.0)),
    # Array-valued parameters, so `param_shape` is not always `()`; the domain keeps
    # `|loc + scale * x| <= 1.75` so that `arctanh` stays well conditioned.
    ChainCase(
        "array_params_then_tanh",
        (
            ScalarAffine(np.array([-1.0, 0.0, 1.0]), np.array([1.0, 2.0, -1.5])),
            Tanh(),
        ),
        (-0.5, 0.5),
        (3,),
    ),
    ChainCase(
        "2d_array_params_then_sigmoid",
        (ScalarAffine(np.zeros((2, 3)), np.full((2, 3), 2.0)), Sigmoid()),
        (-2.0, 2.0),
        (2, 3),
    ),
    ChainCase(
        "nested",
        (Chain((ScalarScale(1.5), ScalarLoc(-0.5))), Tanh()),
        (-1.0, 1.0),
    ),
]


class NotABijection(eqx.Module):
    """An ``eqx.Module`` with the right methods but the wrong base class.

    This is the near miss worth refusing: it is a valid pytree and it answers to
    ``forward``/``inverse``, so nothing downstream of the constructor would complain
    about it.
    """

    def forward(self, value: Array) -> tuple[Array, Array]:
        return value, jnp.zeros_like(value)

    def inverse(self, value: Array) -> tuple[Array, Array]:
        return value, jnp.zeros_like(value)


#: Members that must be rejected by ``Chain.__check_init__``.
INVALID_CHAINS: list[tuple] = [
    # An empty chain has no member to take the shape and the convention of its
    # log-determinant from.
    (),
    ("not a bijection",),
    (ScalarAffine(), None),
    (ScalarAffine(), jnp.zeros(3)),
    (ScalarAffine(), NotABijection()),
    # A bare callable is not enough either.
    (lambda x: x,),
]


def chain_ids(cases: list[ChainCase]) -> list[str]:
    return [case.name for case in cases]


@pytest.fixture(scope="module", params=CHAINS, ids=chain_ids(CHAINS))
def chain_case(request: pytest.FixtureRequest) -> ChainCase:
    return request.param
