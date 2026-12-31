# Copyright 2026 The Kokab-Core Authors
# SPDX-License-Identifier: Apache-2.0

# The design follows NumPyro's `numpyro.distributions.continuous.InverseGamma`.
#
# Copyright Contributors to the Pyro project.
# SPDX-License-Identifier: Apache-2.0


from typing import cast

from jaxtyping import Array, ArrayLike

from ..bijections import Power
from ._base import TransformedDistribution
from ._gamma import Gamma


class InverseGamma(TransformedDistribution):
    r"""The law of :math:`1 / g` for :math:`g \sim \mathrm{Gamma}(a, b)`,

    .. math::

        p(x) = \frac{b^a}{\Gamma(a)}\, x^{-a - 1} e^{-b / x}, \qquad x > 0,

    ``concentration`` :math:`a` and ``rate`` :math:`b` as the gamma's; the mode is
    :math:`b / (a + 1)`, the mean :math:`b / (a - 1)` for :math:`a > 1`. It is NumPyro's
    arrangement -- a :class:`Gamma` pushed through :class:`~kokab_core.bijections.Power`
    with exponent :math:`-1` -- and nothing of its own: ``log_prob`` is the gamma's at
    :math:`1 / x` with the change of variables paid, ``sample`` the reciprocal of a
    gamma draw, the support the positive half line, and the two fields the inherited
    HDF5 hooks read back.

    It is here as the law to put on a lengthscale. A lengthscale shorter than the
    spacing of the data is one the data cannot tell from zero, and for a Gaussian
    process written as a finite sum of random Fourier features -- the rates the package
    carried until 2026-11-26 -- it is also the regime where the sum is a sum of cosines
    and not a kernel. A normal on the log of the lengthscale -- what the package wrote
    until 2026-10-25 -- is a log-normal in the lengthscale, and a log-normal's tail at
    zero is :math:`e^{-(\log x)^2 / 2 s^2}`, which is slower than any power of
    :math:`x`: it says a short scale is unlikely and not that it is ruled out. This
    law's :math:`e^{-b / x}` vanishes at zero faster than any power, which is the
    belief, while the tail :math:`x^{-a - 1}` toward long scales is heavy -- a long
    scale says the population is a line in that coordinate, which is cheap to say and
    often true. That is the reading under which it is the recommended lengthscale prior
    for a Gaussian process (Stan's, after Betancourt's case study); it reaches the
    model's ``log_lengthscale`` leaf through ``TransformedDistribution(InverseGamma(a,
    b), Exp().inv)``, the law of the log with the Jacobian.
    """

    def __init__(self, concentration: ArrayLike, rate: ArrayLike = 1.0) -> None:
        super().__init__(Gamma(concentration, rate), Power(-1.0))

    @property
    def concentration(self) -> Array:
        return cast(Gamma, self.base_dist).concentration

    @property
    def rate(self) -> Array:
        return cast(Gamma, self.base_dist).rate
