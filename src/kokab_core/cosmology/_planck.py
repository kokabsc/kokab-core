# Copyright 2023 The Kokab-Core Authors
# SPDX-License-Identifier: Apache-2.0

r"""Concrete Planck cosmologies, the registry that names them, and the package default.

Each factory returns a flat :class:`~kokab_core.cosmology.Cosmology` with the radiation
density neglected, so :math:`\Omega_\Lambda = 1 - \Omega_m`. The names in
:data:`COSMOLOGY_REGISTRY` are the whole of the public vocabulary: anything that has to
carry a cosmology around carries one of these strings rather than the tabulated object,
because a name is hashable, writable to a file and readable back, and
:func:`get_cosmology` turns it into the object once and hands out the same one
thereafter.

The default is named by the ``KOKAB_CORE_DEFAULT_COSMOLOGY`` environment variable and
validated at import: a typo in it is a mistake about the whole session rather than about
one call, so it is better found before anything is built than at the first evaluation.
"""

import functools as ft
import os
from types import MappingProxyType
from typing import Final

from ._cosmology import Cosmology


def PLANCK_2013_Cosmology() -> Cosmology:
    r"""Planck 2013 cosmology, with :math:`\Omega_m` from astropy's ``Planck13``.

    Returns
    -------
    Cosmology
        A flat :math:`\Lambda\mathrm{CDM}` cosmology with :math:`H_0 = 67.77` km/s/Mpc
        and :math:`\Omega_m = 0.30712`.
    """
    h_0 = 67.77 * 1e3
    omega_m = 0.30712
    return Cosmology(h_0, omega_m, 0.0, 1.0 - omega_m)


def PLANCK_2015_Cosmology() -> Cosmology:
    r"""Planck 2015 cosmology.

    See Table 4 in `arXiv:1502.01589 <https://arxiv.org/abs/1502.01589>`__;
    :math:`\Omega_m` is taken from astropy's ``Planck15``.

    Returns
    -------
    Cosmology
        A flat :math:`\Lambda\mathrm{CDM}` cosmology with :math:`H_0 = 67.74` km/s/Mpc
        and :math:`\Omega_m = 0.3075`.
    """
    h_0 = 67.74 * 1e3
    omega_m = 0.3075
    return Cosmology(h_0, omega_m, 0.0, 1.0 - omega_m)


def PLANCK_2018_Cosmology() -> Cosmology:
    r"""Planck 2018 cosmology.

    See Table 1 in `arXiv:1807.06209 <https://arxiv.org/abs/1807.06209>`__.

    Returns
    -------
    Cosmology
        A flat :math:`\Lambda\mathrm{CDM}` cosmology with :math:`H_0 = 67.66` km/s/Mpc
        and :math:`\Omega_m = 0.30966`.
    """
    h_0 = 67.66 * 1e3
    omega_m = 0.30966
    return Cosmology(h_0, omega_m, 0.0, 1.0 - omega_m)


COSMOLOGY_REGISTRY: Final = MappingProxyType({
    "Planck13": PLANCK_2013_Cosmology,
    "Planck15": PLANCK_2015_Cosmology,
    "Planck18": PLANCK_2018_Cosmology,
})
"""The names a cosmology can be asked for by, and the factories behind them."""

DEFAULT_COSMOLOGY: Final[str] = os.environ.get(
    "KOKAB_CORE_DEFAULT_COSMOLOGY", "Planck15"
)
"""The name anything that does not say otherwise is written against."""

if DEFAULT_COSMOLOGY not in COSMOLOGY_REGISTRY:
    raise ValueError(
        f"Invalid or unavailable cosmology: KOKAB_CORE_DEFAULT_COSMOLOGY="
        f"{DEFAULT_COSMOLOGY}. Available options:"
        f" {list(COSMOLOGY_REGISTRY.keys())}"
    )


@ft.cache
def get_cosmology(name: str) -> Cosmology:
    """The cosmology called ``name``, built once and shared thereafter.

    Building one integrates comoving distance and comoving volume over a few thousand
    redshifts, which is worth doing once per name and never again: a
    :class:`~kokab_core.cosmology.Cosmology` is an immutable module, so there is
    nothing to be gained by handing out a fresh copy and a measurable amount to be lost.

    Parameters
    ----------
    name : str
        A key of :data:`COSMOLOGY_REGISTRY`.

    Returns
    -------
    Cosmology
        The tabulated cosmology of that name.

    Raises
    ------
    ValueError
        If ``name`` is not one of the registered cosmologies.
    """
    if name not in COSMOLOGY_REGISTRY:
        raise ValueError(
            f"there is no cosmology called {name!r}; the registered ones are"
            f" {list(COSMOLOGY_REGISTRY.keys())}"
        )
    return COSMOLOGY_REGISTRY[name]()


def default_cosmology() -> Cosmology:
    """The cosmology named by ``KOKAB_CORE_DEFAULT_COSMOLOGY``.

    The environment variable is validated once, at import; this is :func:`get_cosmology`
    of the name it settled on, and so is the same object every time.

    Returns
    -------
    Cosmology
        The default cosmology, ``Planck15`` unless overridden.
    """
    return get_cosmology(DEFAULT_COSMOLOGY)
