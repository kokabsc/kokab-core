# Copyright 2026 The Kokab-Core Authors
# SPDX-License-Identifier: Apache-2.0


import dataclasses
from typing import Any, NamedTuple

import equinox as eqx
import h5py
import numpy as np
from jax import numpy as jnp
from jaxtyping import Array, ArrayLike

from .. import constraints
from ..constraints import Constraint, strict_check
from ..serialization import (
    read_constraint,
    read_dataset,
    write_constraint,
    write_dataset,
)
from ..utils import as_nested_tuples, not_jax_tracer
from ._base import Bijection


#: The domains an affine map can be claimed on: the ones whose image under it is a
#: constraint of the same family, so the codomain can be written down. Each is a
#: constraint on one number, which is what an elementwise map reads.
_AFFINE_DOMAINS = (
    type(constraints.real),
    constraints.greater_than,
    constraints.less_than,
    constraints.interval,
)


class _Claim(NamedTuple):
    """A constraint as static configuration: its class, and its bounds as nested tuples
    of Python numbers.

    A constraint holds its bounds as arrays, and an array is what a static field must
    not hold -- it is neither hashable nor something ``jit`` should see in a treedef,
    and ``equinox`` says so. So what the map carries is this, which two claims of the
    same domain compare equal as and hash alike, and the constraint is rebuilt from it
    when it is asked for.
    """

    kind: type[Constraint]
    bounds: tuple[tuple[str, Any], ...]

    @classmethod
    def of(cls, constraint: Constraint) -> "_Claim":
        bounds = []
        for field in dataclasses.fields(constraint):
            bound = getattr(constraint, field.name)
            if not not_jax_tracer(bound):
                raise ValueError(
                    "a domain is configuration, so its bounds are numbers and not"
                    f" something being traced; got {constraint!r}"
                )
            bounds.append((field.name, as_nested_tuples(np.asarray(bound).tolist())))
        return cls(type(constraint), tuple(bounds))

    @property
    def constraint(self) -> Constraint:
        if not self.bounds:
            return constraints.real
        return self.kind(**{name: jnp.asarray(bound) for name, bound in self.bounds})


def _reversed(scale: Array) -> bool:
    """Whether ``scale`` turns the line around, decided only where it can be.

    Under a tracer the sign is not known and a positive one is supposed, as NumPyro's
    ``AffineTransform`` supposes it; a half-line's end is then the one a positive scale
    gives, which is the claim a caller with a traced negative scale has to make some
    other way.
    """
    return not_jax_tracer(scale) and bool(jnp.all(scale < 0.0))


class ScalarAffine(Bijection):
    r"""``y = loc + scale * x``, elementwise.

    The parameters broadcast against the argument, so a scalar pair is one map applied
    to everything and array-valued parameters are one map per component of their shape.

    ``domain`` is what the map is claimed to be defined on, and it is the one thing an
    affine map cannot find out for itself. ``loc + scale * x`` is defined for every real
    ``x``, so on its own the map reports the real line at both ends -- and so does a
    chain ending in it, whatever came before: a ``Sigmoid`` followed by the affine map
    that carries the unit interval onto a box reports a support of the real line, which
    admits values the sigmoid's inverse has nothing to say about and the density then
    returns as NaN rather than as ``-inf``. Claiming the domain is what makes the
    codomain the image of it, so that a
    :class:`~kokab_core.distributions.TransformedDistribution` over such a chain has the box
    for its support, sends everything outside it to ``-inf``, and is masked by it
    wherever a support is read -- the check a catalogue goes through before a fit, and
    the likelihood's own. It is NumPyro's ``AffineTransform(domain=...)``, and like it
    is a statement about the values ``forward`` will be handed rather than something
    checked against the map before: only the caller knows that. A half-line or an
    interval is carried to one of the same kind, open or closed as it came, its ends
    swapped where ``scale`` is negative; the real line stays the real line. After a
    ``Sigmoid`` the claim to make is ``open_interval(0, 1)``: the sigmoid never reaches
    either end, and the closed ``unit_interval`` would admit an edge the logit sends to
    infinity.
    """

    loc: Array
    scale: Array
    #: What the map is defined on, by the caller's claim; the real line unless said.
    #: Static, so it is configuration rather than a parameter: its bounds are not leaves
    #: a fit could move or a prior would be asked about, and two maps claiming the
    #: same domain are one treedef. Kept as a ``_Claim`` and rebuilt by ``domain``,
    #: since a constraint's bounds are arrays and a static field holds none.
    _claim: _Claim = eqx.field(static=True)

    def __init__(
        self,
        loc: ArrayLike = 0.0,
        scale: ArrayLike = 1.0,
        domain: Constraint = constraints.real,
    ) -> None:
        self.loc = jnp.asarray(loc)
        self.scale = jnp.asarray(scale)
        if not isinstance(domain, _AFFINE_DOMAINS):
            raise ValueError(
                "the domain of an affine map is the real line, a half-line or an"
                " interval, whose image under it is one of the same; got"
                f" {domain!r}"
            )
        self._claim = _Claim.of(domain)

    @property
    def domain(self) -> Constraint:
        return self._claim.constraint

    def __check_init__(self) -> None:
        strict_check(constraints.real, self.loc, "loc")
        # A zero scale collapses the line to a point, which has no inverse at all.
        strict_check(constraints.nonzero, self.scale, "scale")
        # A half-line is carried to a half-line by a scale of one sign, and a scale
        # with both signs among its components carries it to nothing one constraint
        # names; an interval has no such trouble, its ends being sorted per component.
        if (
            isinstance(self.domain, (constraints.greater_than, constraints.less_than))
            and not_jax_tracer(self.scale)
            and not (bool(jnp.all(self.scale > 0.0)) or bool(jnp.all(self.scale < 0.0)))
        ):
            raise ValueError(
                f"a domain of {self.domain!r} is a half-line, which a scale of one"
                f" sign carries to a half-line; got a scale of both signs, {self.scale}"
            )

    @property
    def codomain(self) -> Constraint:
        domain = self.domain
        if isinstance(domain, constraints.interval):
            lower = self.loc + self.scale * domain.lower_bound
            upper = self.loc + self.scale * domain.upper_bound
            # Sorted per component, so a scale of either sign lands the right way
            # round, and traced or not, since nothing here asks which sign it was.
            return type(domain)(jnp.minimum(lower, upper), jnp.maximum(lower, upper))
        if isinstance(domain, constraints.greater_than):
            bound = self.loc + self.scale * domain.lower_bound
            if not _reversed(self.scale):
                return type(domain)(bound)
            if isinstance(domain, constraints.greater_than_eq):
                return constraints.less_than_eq(bound)
            return constraints.less_than(bound)
        if isinstance(domain, constraints.less_than):
            bound = self.loc + self.scale * domain.upper_bound
            if not _reversed(self.scale):
                return type(domain)(bound)
            if isinstance(domain, constraints.less_than_eq):
                return constraints.greater_than_eq(bound)
            return constraints.greater_than(bound)
        return domain

    def _shape(self, shape: tuple[int, ...]) -> tuple[int, ...]:
        return jnp.broadcast_shapes(
            tuple(shape), jnp.shape(self.loc), jnp.shape(self.scale)
        )

    def forward_shape(self, shape: tuple[int, ...]) -> tuple[int, ...]:
        return self._shape(shape)

    def inverse_shape(self, shape: tuple[int, ...]) -> tuple[int, ...]:
        return self._shape(shape)

    def forward(self, value: Array) -> tuple[Array, Array]:
        y = self.loc + self.scale * value
        log_scale = jnp.log(jnp.abs(self.scale))
        return y, jnp.broadcast_to(log_scale, jnp.shape(y))

    def inverse(self, value: Array) -> tuple[Array, Array]:
        x = (value - self.loc) / self.scale
        log_scale = jnp.log(jnp.abs(self.scale))
        return x, jnp.broadcast_to(-log_scale, jnp.shape(x))

    def _serialize(self, group: h5py.Group) -> None:
        write_dataset(group, "loc", self.loc)
        write_dataset(group, "scale", self.scale)
        # Only where one was made: a map on the real line is the map every file held
        # before a domain could be claimed, and an absent claim reads as that.
        if self._claim.bounds:
            write_constraint(group, "domain", self.domain)

    @classmethod
    def _deserialize(cls, group: h5py.Group, attrs: dict) -> "ScalarAffine":
        # A claim is written only where one was made, so a file without one -- every
        # file from before a map could claim a domain among them -- is the map on the
        # real line.
        domain = (
            read_constraint(group, "domain") if "domain" in group else constraints.real
        )
        return cls(
            loc=read_dataset(group, "loc"),
            scale=read_dataset(group, "scale"),
            domain=domain,
        )


class ScalarLoc(Bijection):
    r"""``y = loc + x``, elementwise; volume preserving, so its log-determinant is zero."""

    loc: Array = eqx.field(converter=jnp.asarray, default=0.0)

    def __check_init__(self) -> None:
        strict_check(constraints.real, self.loc, "loc")

    def forward_shape(self, shape: tuple[int, ...]) -> tuple[int, ...]:
        return jnp.broadcast_shapes(tuple(shape), jnp.shape(self.loc))

    def inverse_shape(self, shape: tuple[int, ...]) -> tuple[int, ...]:
        return jnp.broadcast_shapes(tuple(shape), jnp.shape(self.loc))

    def forward(self, value: Array) -> tuple[Array, Array]:
        y = self.loc + value
        return y, jnp.zeros_like(y)

    def inverse(self, value: Array) -> tuple[Array, Array]:
        x = value - self.loc
        return x, jnp.zeros_like(x)

    def _serialize(self, group: h5py.Group) -> None:
        write_dataset(group, "loc", self.loc)

    @classmethod
    def _deserialize(cls, group: h5py.Group, attrs: dict) -> "ScalarLoc":
        return cls(loc=read_dataset(group, "loc"))


class ScalarScale(Bijection):
    r"""``y = scale * x``, elementwise."""

    scale: Array = eqx.field(converter=jnp.asarray, default=1.0)

    def __check_init__(self) -> None:
        strict_check(constraints.nonzero, self.scale, "scale")

    def forward_shape(self, shape: tuple[int, ...]) -> tuple[int, ...]:
        return jnp.broadcast_shapes(tuple(shape), jnp.shape(self.scale))

    def inverse_shape(self, shape: tuple[int, ...]) -> tuple[int, ...]:
        return jnp.broadcast_shapes(tuple(shape), jnp.shape(self.scale))

    def forward(self, value: Array) -> tuple[Array, Array]:
        y = self.scale * value
        log_scale = jnp.log(jnp.abs(self.scale))
        return y, jnp.broadcast_to(log_scale, jnp.shape(y))

    def inverse(self, value: Array) -> tuple[Array, Array]:
        x = value / self.scale
        log_scale = jnp.log(jnp.abs(self.scale))
        return x, jnp.broadcast_to(-log_scale, jnp.shape(x))

    def _serialize(self, group: h5py.Group) -> None:
        write_dataset(group, "scale", self.scale)

    @classmethod
    def _deserialize(cls, group: h5py.Group, attrs: dict) -> "ScalarScale":
        return cls(scale=read_dataset(group, "scale"))
