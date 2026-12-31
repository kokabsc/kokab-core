# Copyright 2026 The Kokab-Core Authors
# SPDX-License-Identifier: Apache-2.0

# The design follows NumPyro's `ComposeTransform`.
#
# Copyright Contributors to the Pyro project.
# SPDX-License-Identifier: Apache-2.0


import equinox as eqx
import h5py
from jaxtyping import Array

from .. import constraints
from ..constraints import Constraint
from ..serialization import read_sequence, write_sequence
from ..utils import sum_rightmost
from ._base import Bijection


class Chain(Bijection):
    r"""The composition of several bijections, applied in the order they are given.

    ``forward`` runs ``bijections`` left to right, so ``Chain((f, g)).forward(x)`` is
    ``g(f(x))``, and ``inverse`` runs them right to left. The chain rule makes the
    log-determinant of the composition the sum of the members', which is the whole
    reason a flow can be stacked at all: each layer contributes its correction
    independently and nothing has to be recomputed for the composition.

    Members with different event dimensions may be mixed. The composition's own
    ``domain`` and ``codomain`` take the largest event any member needs, and each
    member's log-determinant is summed down to that before being added, so an
    elementwise map chained after a map over a whole vector contributes one number per
    event rather than being broadcast across it.

    The members are held as a plain tuple and composed with a Python loop rather than
    with ``jax.lax.scan``: ``scan`` steps along the leading axis of every leaf of its
    ``xs``, and a tuple is part of the pytree structure rather than an axis. The loop
    unrolls at trace time, which costs nothing because the number of members is static,
    and it leaves the chain free to mix classes.
    """

    bijections: tuple[Bijection, ...] = eqx.field(converter=tuple)

    def __check_init__(self) -> None:
        # An empty chain is mathematically the identity, but it has no member to take
        # the shape and the event dimension of its log-determinant from.
        if not self.bijections:
            raise ValueError("at least one bijection is required")
        for i, bijection in enumerate(self.bijections):
            if not isinstance(bijection, Bijection):
                raise ValueError(
                    f"bijections[{i}] must be a Bijection, got"
                    f" {type(bijection).__name__}"
                )

    @property
    def _event_dims(self) -> tuple[int, int]:
        r"""How many trailing axes the composition reduces, at each end.

        Threaded through the members rather than maximised over them: a member is
        entitled to widen the event -- a map over a whole vector does -- and every
        member after it then sees the wider one. The forward pass gives the codomain's,
        and running that back through the members gives the domain's, so that both ends
        agree on the shape of the one log-determinant the composition returns.
        """
        codomain_event_dim = self.bijections[0].domain.event_dim
        for bijection in self.bijections:
            codomain_event_dim = bijection.codomain.event_dim + max(
                codomain_event_dim - bijection.domain.event_dim, 0
            )
        domain_event_dim = codomain_event_dim
        for bijection in reversed(self.bijections):
            domain_event_dim = bijection.domain.event_dim + max(
                domain_event_dim - bijection.codomain.event_dim, 0
            )
        return domain_event_dim, codomain_event_dim

    @property
    def domain(self) -> Constraint:
        domain = self.bijections[0].domain
        extra = self._event_dims[0] - domain.event_dim
        if extra > 0:
            return constraints.independent(domain, extra)
        return domain

    @property
    def codomain(self) -> Constraint:
        codomain = self.bijections[-1].codomain
        extra = self._event_dims[1] - codomain.event_dim
        if extra > 0:
            return constraints.independent(codomain, extra)
        return codomain

    def forward_shape(self, shape: tuple[int, ...]) -> tuple[int, ...]:
        # Threaded through the members in order rather than broadcast against all of
        # them in one go: a member is entitled to refuse a shape -- a map over a whole
        # vector refuses anything that does not end in its event -- and it has to be
        # asked about what the member before it actually produced.
        for bijection in self.bijections:
            shape = bijection.forward_shape(shape)
        return tuple(shape)

    def inverse_shape(self, shape: tuple[int, ...]) -> tuple[int, ...]:
        for bijection in reversed(self.bijections):
            shape = bijection.inverse_shape(shape)
        return tuple(shape)

    def forward(self, value: Array) -> tuple[Array, Array]:
        event_dim = self.domain.event_dim
        log_abs_det_jacobian: Array | float = 0.0
        for bijection in self.bijections:
            value, log_abs_det_jacobian_i = bijection.forward(value)
            log_abs_det_jacobian = log_abs_det_jacobian + sum_rightmost(
                log_abs_det_jacobian_i, event_dim - bijection.domain.event_dim
            )
            event_dim = bijection.codomain.event_dim + (
                event_dim - bijection.domain.event_dim
            )
        return value, log_abs_det_jacobian  # pyright: ignore[reportReturnType]

    def inverse(self, value: Array) -> tuple[Array, Array]:
        event_dim = self.codomain.event_dim
        log_abs_det_jacobian: Array | float = 0.0
        for bijection in reversed(self.bijections):
            value, log_abs_det_jacobian_i = bijection.inverse(value)
            log_abs_det_jacobian = log_abs_det_jacobian + sum_rightmost(
                log_abs_det_jacobian_i, event_dim - bijection.codomain.event_dim
            )
            event_dim = bijection.domain.event_dim + (
                event_dim - bijection.codomain.event_dim
            )
        return value, log_abs_det_jacobian  # pyright: ignore[reportReturnType]

    def _serialize(self, group: h5py.Group) -> None:
        # Numbered subgroups rather than one group per name: the members are a
        # sequence, and two of them may well be the same class.
        write_sequence(
            group,
            "bijections",
            self.bijections,
            lambda bijection, parent, name: bijection.serialize(parent, name),
        )

    @classmethod
    def _deserialize(cls, group: h5py.Group, attrs: dict) -> "Chain":
        return cls(read_sequence(group, "bijections", Bijection.deserialize))
