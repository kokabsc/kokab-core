# Copyright 2026 The Kokab-Core Authors
# SPDX-License-Identifier: Apache-2.0


from typing import Any

import equinox as eqx
import h5py
import jax
import numpy as np
from jax import numpy as jnp
from jaxtyping import Array, ArrayLike

from .. import constraints
from ..constraints import Constraint, strict_check
from ..serialization import read_dataset, write_dataset
from ..utils import as_nested_tuples, not_jax_tracer
from ._base import Bijection


def _as_static(bound: ArrayLike, name: str) -> Any:
    """``bound`` as nested tuples of Python numbers, refusing anything traced.

    A static field holds no array -- it lands in the treedef, where ``jit`` hashes and
    compares it -- so the bound is carried as the values it has, and those have to be
    known when the box is built.
    """
    if not not_jax_tracer(bound):
        raise ValueError(
            "a box is configuration, so its bounds are numbers and not something being"
            f" traced; got {name}={bound!r}"
        )
    return as_nested_tuples(np.asarray(bound).tolist())


class Box(Bijection):
    r"""``y = low + (high - low) * sigmoid(x)``, elementwise: the real line onto the
    open box ``(low, high)``.

    The bounds broadcast against the argument, so a scalar pair is one interval for
    every component and array-valued bounds are one interval per component of their
    shape. Either way the map is ``Sigmoid`` followed by the affine map that carries the
    unit interval onto the box, and its codomain is the open box -- the sigmoid never
    reaches either end, so a value on an end has no preimage and the density of a
    distribution squashed through this is ``-inf`` there and beyond, not NaN. And every
    value the open box does accept, one float32 ulp inside an end included, has a finite
    preimage: :meth:`inverse` reads the logit off the two distances to the ends and
    never off their quotient, which can round to exactly one.

    Why one class rather than that chain
    ------------------------------------
    The chain can be written by hand, and where it ends in a
    :class:`~kokab_core.bijections.ScalarAffine` that map has to be told
    ``domain=open_interval(0, 1)`` for the box to be the support at all -- a claim that
    is easy to leave out and silent when it is. What decides the matter, though, is that
    an affine map's ``loc`` and ``scale`` are parameters: leaves of the model that a fit
    walks, that ``adamw``'s decay shrinks on every step whether or not a gradient
    reaches them, and that a prior over the weights is asked about, so a box handed to a
    fit in that form drifts, and the population's support drifts with it.

    A box is not a parameter. It is the region the population is declared over, chosen
    before the fit and never moved by it, and so it is held here the way
    ``ScalarAffine`` holds a claimed domain: statically, as nested tuples of Python
    numbers rather than as arrays, rebuilt into arrays when they are computed with.
    Nothing here is a leaf -- there is nothing for ``trainable`` to select, a prior to
    weigh or an optimiser to touch -- and two boxes on the same bounds are one treedef
    and one compilation.

    That last claim reaches into the file. A box is written as its bounds, and it is
    written from the Python numbers it holds and not from the float32 array ``low`` and
    ``high`` hand out, because a box read back has to be *the same treedef* as one built
    in a script from the same numbers: ``log 3`` through float32 is ``log 3`` an ulp
    off, and a model read from a checkpoint whose box differed from a fresh one in that
    ulp could not be filtered, mapped or mixed with it.
    """

    #: The bounds as nested tuples of Python numbers, so that they are hashable and
    #: hold no array; see the class docstring for why they are static at all.
    _low: Any = eqx.field(static=True)
    _high: Any = eqx.field(static=True)

    def __init__(self, low: ArrayLike, high: ArrayLike) -> None:
        self._low = _as_static(low, "low")
        self._high = _as_static(high, "high")

    def __check_init__(self) -> None:
        low, high = self.low, self.high
        strict_check(constraints.real, low, "low")
        strict_check(constraints.real, high, "high")
        # Broadcast first, so that a pair of shapes that do not go together is refused
        # here rather than by the first value the map is handed.
        jnp.broadcast_shapes(jnp.shape(low), jnp.shape(high))
        if not bool(jnp.all(high > low)):
            raise ValueError(
                f"the box is empty in some component: low {low}, high {high}"
            )

    @property
    def low(self) -> Array:
        return jnp.asarray(self._low)

    @property
    def high(self) -> Array:
        return jnp.asarray(self._high)

    @property
    def codomain(self) -> Constraint:
        return constraints.open_interval(self.low, self.high)

    def _shape(self, shape: tuple[int, ...]) -> tuple[int, ...]:
        return jnp.broadcast_shapes(
            tuple(shape), jnp.shape(self.low), jnp.shape(self.high)
        )

    def forward_shape(self, shape: tuple[int, ...]) -> tuple[int, ...]:
        return self._shape(shape)

    def inverse_shape(self, shape: tuple[int, ...]) -> tuple[int, ...]:
        return self._shape(shape)

    def forward(self, value: Array) -> tuple[Array, Array]:
        # A value the bounds do not go with -- three components against a box over
        # four -- is refused as a shape and not left to the arithmetic, which reports
        # it as a type error from inside a subtraction.
        self._shape(jnp.shape(value))
        width = self.high - self.low
        y = self.low + width * jax.nn.sigmoid(value)
        # `Sigmoid`'s log-determinant plus the width the unit interval is stretched
        # by, written in `x` so that a saturated input stays finite.
        log_abs_det_jacobian = (
            jnp.log(width) - jax.nn.softplus(value) - jax.nn.softplus(-value)
        )
        return y, jnp.broadcast_to(log_abs_det_jacobian, jnp.shape(y))

    def inverse(self, value: Array) -> tuple[Array, Array]:
        self._shape(jnp.shape(value))
        width = self.high - self.low
        # The logit of `(value - low) / width` written as the two distances to the
        # ends, `log(value - low) - log(high - value)`, and never as that quotient: a
        # value one float32 ulp inside a bound is inside the open box and has a finite
        # preimage, but the quotient can round to exactly one -- `(0.99999994 + 1) / 2`
        # does, on `(-1, 1)` -- and `logit(1)` is the NaN that killed the
        # `gwtc_5_icar` fit of 2026-09-23 through a drawn neighbour on a tilt cosine.
        # Each distance is a difference of two floats the codomain orders strictly, so
        # it is positive whenever the value is in the box. `-log(u (1 - u))` in terms
        # of the value rather than of `x`, for the reason `Sigmoid.inverse` gives,
        # and the width divided back out.
        below = value - self.low
        above = self.high - value
        x = jnp.log(below) - jnp.log(above)
        log_abs_det_jacobian = jnp.log(width) - jnp.log(below) - jnp.log(above)
        return x, jnp.broadcast_to(log_abs_det_jacobian, jnp.shape(x))

    def _serialize(self, group: h5py.Group) -> None:
        # From the numbers and not from the properties, which are float32 arrays: see
        # the class docstring. `np.asarray` of Python floats is float64, exact.
        write_dataset(group, "low", np.asarray(self._low))
        write_dataset(group, "high", np.asarray(self._high))

    @classmethod
    def _deserialize(cls, group: h5py.Group, attrs: dict) -> "Box":
        return cls(low=read_dataset(group, "low"), high=read_dataset(group, "high"))
