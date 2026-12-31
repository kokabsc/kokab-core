# Copyright 2026 The Kokab-Core Authors
# SPDX-License-Identifier: Apache-2.0

# The design follows NumPyro's `numpyro.distributions.continuous.LogNormal`.
#
# Copyright Contributors to the Pyro project.
# SPDX-License-Identifier: Apache-2.0


from typing import cast

from jaxtyping import Array, ArrayLike

from ..bijections import Exp
from ._base import TransformedDistribution
from ._normal import Normal


class LogNormal(TransformedDistribution):
    r"""The law of :math:`e^z` for :math:`z \sim N(\mu, s^2)`,

    .. math::

        p(x) = \frac{1}{x s \sqrt{2 \pi}}
               \exp\left(-\frac{(\log x - \mu)^2}{2 s^2}\right), \qquad x > 0,

    ``loc`` :math:`\mu` and ``scale`` :math:`s` the normal's; the median is
    :math:`e^\mu`, the mode :math:`e^{\mu - s^2}`, the mean :math:`e^{\mu + s^2 / 2}`.
    It is NumPyro's arrangement -- a :class:`Normal` pushed through
    :class:`~kokab_core.bijections.Exp` -- and nothing of its own, so the inherited HDF5
    hooks read it back.

    It is here so that a belief about a positive number can be stated in that number.
    The package walks a lengthscale and an amplitude as their logs, and a normal on such
    a leaf is this law on the quantity itself -- the two are one density, written in two
    coordinates, the Jacobian :math:`1 / x` the only difference -- so
    ``TransformedDistribution(LogNormal(mu, s), Exp().inv)``, the pullback to the log
    leaf, is
    ``Normal(mu, s)`` to the bit. A study that states its amplitude's hyperprior as
    ``LogNormal(0.0, 1.0)`` on :math:`\sigma` and one that states it as ``Normal(0.0,
    1.0)`` on :math:`\log \sigma` have stated the same prior; what this class adds is
    the first way of saying it, the one that reads as a claim about :math:`\sigma`.
    """

    def __init__(self, loc: ArrayLike = 0.0, scale: ArrayLike = 1.0) -> None:
        super().__init__(Normal(loc, scale), Exp())

    @property
    def loc(self) -> Array:
        return cast(Normal, self.base_dist).loc

    @property
    def scale(self) -> Array:
        return cast(Normal, self.base_dist).scale
