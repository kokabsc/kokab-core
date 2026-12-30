# Copyright 2026 The Kokab-Core Authors
# SPDX-License-Identifier: Apache-2.0

# The design follows NumPyro's `numpyro.distributions.transforms`.
#
# Copyright Contributors to the Pyro project.
# SPDX-License-Identifier: Apache-2.0


import dataclasses
from typing import ClassVar

import h5py
from jaxtyping import Array

from .. import constraints
from ..constraints import Constraint
from ..serialization import Serializable


#: Every ``Bijection`` subclass, under the name a written group is tagged with. A group
#: on disk is parameters and a name, so reading one back is a lookup from that name to
#: the class that knows what the parameters mean.
_BIJECTIONS: dict[str, type["Bijection"]] = {}


class Bijection(Serializable):
    r"""A differentiable, invertible map.

    Both directions return the transformed value together with the natural logarithm of
    the absolute determinant of *their own* Jacobian, since the two are almost always
    needed together and the log-determinant is usually a by-product of the value. The
    two are therefore negatives of each other: ``forward(x)[1] ==
    -inverse(forward(x)[0])[1]``.

    Domain and codomain
    -------------------
    ``domain`` and ``codomain`` are the constraints the map takes values between, and
    their ``event_dim`` is what says how much of an argument is one point of it. An
    elementwise map has ``event_dim == 0`` in both, is broadcast against its argument,
    and returns one log-determinant per component; a
    map that mixes the components of a vector has ``event_dim == 1``, reads a whole
    vector at a time, and returns one log-determinant per vector. So the log-determinant
    always has the shape of the argument with ``domain.event_dim`` trailing axes
    dropped, and nothing has to be told which convention a bijection follows -- it is
    read off ``domain`` and ``codomain``.

    Everything is broadcast. A bijection accepts any shape ending in its event, however
    many batch axes are in front of it, and there is no ``vmap`` to apply.

    Shapes
    ------
    ``forward_shape`` and ``inverse_shape`` report the shape of the *value* each
    direction returns, given the shape of its argument and without building either one,
    so that a caller sizing itself against a bijection -- ``TransformedDistribution``
    reads its batch and event shapes through them -- can do so while it is being
    constructed. They default to the identity, and a bijection whose parameters widen
    its argument overrides them to say so.

    Serialization
    -------------
    A bijection is written as its class name and its parameters, and read back by
    resolving that name; :class:`~kokab_core.serialization.Serializable` is where that
    happens and where ``serialize`` and ``deserialize`` come from. A bijection of the
    caller's own joins in by implementing the two hooks there.
    """

    _REGISTRY: ClassVar[dict[str, type["Bijection"]]] = _BIJECTIONS
    _CLASS_ATTR: ClassVar[str] = "bijection"

    @property
    def domain(self) -> Constraint:
        r"""The values ``forward`` accepts and ``inverse`` returns."""
        return constraints.real

    @property
    def codomain(self) -> Constraint:
        r"""The values ``forward`` returns and ``inverse`` accepts."""
        return constraints.real

    @property
    def inv(self) -> "Bijection":
        r"""The same map with its two directions swapped."""
        return Inverse(self)

    def forward(self, value: Array) -> tuple[Array, Array]:
        r"""Returns ``f(value)`` and ``log |det J_f(value)|``."""
        raise NotImplementedError

    def inverse(self, value: Array) -> tuple[Array, Array]:
        r"""Returns ``f^-1(value)`` and ``log |det J_{f^-1}(value)|``."""
        raise NotImplementedError

    def forward_shape(self, shape: tuple[int, ...]) -> tuple[int, ...]:
        r"""The shape of ``forward(value)[0]`` for a ``value`` of shape ``shape``.

        Raises ``ValueError`` if the map is not defined on ``shape`` at all.
        """
        return tuple(shape)

    def inverse_shape(self, shape: tuple[int, ...]) -> tuple[int, ...]:
        r"""The shape of ``inverse(value)[0]`` for a ``value`` of shape ``shape``.

        Raises ``ValueError`` if the map is not defined on ``shape`` at all.
        """
        return tuple(shape)

    def _serialize(self, group: h5py.Group) -> None:
        r"""Writes nothing, which is the whole of what an unparameterised map is.

        ``Exp``, ``Sigmoid``, ``Softplus`` and ``Tanh`` carry no parameters at all, so
        the class name the group is already tagged with says everything about them and
        there is nothing left to write. Anything that does carry parameters has to say
        how they are written, and is refused here until it does -- an empty group would
        otherwise read back as the identity wearing its name.
        """
        if dataclasses.fields(self):
            raise NotImplementedError(
                f"{type(self).__name__} does not implement HDF5 serialization"
            )

    @classmethod
    def _deserialize(cls, group: h5py.Group, attrs: dict) -> "Bijection":
        r"""The bijection ``group`` holds, for the unparameterised case above."""
        if dataclasses.fields(cls):
            raise NotImplementedError(
                f"{cls.__name__} does not implement HDF5 deserialization"
            )
        return cls()


class Inverse(Bijection):
    r"""``bijection`` with its two directions swapped.

    Everything else swaps with them: the domain and the codomain, and the two shape
    methods. ``bijection.inv`` is how one of these is usually built, and inverting twice
    gives the original bijection back rather than another wrapper.
    """

    bijection: Bijection

    def __check_init__(self) -> None:
        if not isinstance(self.bijection, Bijection):
            raise ValueError(
                f"bijection must be a Bijection, got {type(self.bijection).__name__}"
            )

    @property
    def domain(self) -> Constraint:
        return self.bijection.codomain

    @property
    def codomain(self) -> Constraint:
        return self.bijection.domain

    @property
    def inv(self) -> Bijection:
        return self.bijection

    def forward(self, value: Array) -> tuple[Array, Array]:
        return self.bijection.inverse(value)

    def inverse(self, value: Array) -> tuple[Array, Array]:
        return self.bijection.forward(value)

    def forward_shape(self, shape: tuple[int, ...]) -> tuple[int, ...]:
        return self.bijection.inverse_shape(shape)

    def inverse_shape(self, shape: tuple[int, ...]) -> tuple[int, ...]:
        return self.bijection.forward_shape(shape)

    def _serialize(self, group: h5py.Group) -> None:
        self.bijection.serialize(group, "bijection")

    @classmethod
    def _deserialize(cls, group: h5py.Group, attrs: dict) -> "Inverse":
        return cls(Bijection.deserialize(group, "bijection"))
