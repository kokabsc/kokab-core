# Copyright 2026 The Kokab-Core Authors
# SPDX-License-Identifier: Apache-2.0

"""What the priors ask of a :class:`~kokab_core.cosmology.Cosmology`, in NumPy.

The cosmology is tabulated on a redshift grid and interpolates by clamping, so a
redshift or a distance off the grid is refused here, where it would otherwise be read as
the grid's edge and nothing would say so.
"""

import numpy as np

from ...cosmology import Cosmology
from ..errors import InvalidDataError


def _f64(grid) -> np.ndarray:
    return np.asarray(grid, dtype=np.float64)


def _checked(cosmology: Cosmology, z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    z_max = float(cosmology.z[-1])
    bad = ~((z >= 0.0) & (z <= z_max))
    if bad.any():
        raise InvalidDataError(
            f"{int(bad.sum())} redshift(s) are outside [0, {z_max:g}] or not"
            " finite, where the cosmology is tabulated"
        )
    return z


def luminosity_distance(cosmology: Cosmology, z: np.ndarray) -> np.ndarray:
    r"""The luminosity distance :math:`D_L = (1+z) D_c`, in Mpc."""
    # The table's own interpolation, done in double precision: a sample keeps the digits
    # it was released with whatever precision JAX is run at.
    return np.interp(_checked(cosmology, z), _f64(cosmology.z), _f64(cosmology.DL))


def redshift(cosmology: Cosmology, luminosity_distance: np.ndarray) -> np.ndarray:
    r"""The redshift at a luminosity distance in Mpc, :math:`D_L` being monotone."""
    d_l = np.asarray(luminosity_distance, dtype=np.float64)
    z_max = float(cosmology.z[-1])
    bad = ~((d_l >= 0.0) & (d_l <= float(cosmology.DL[-1])))
    if bad.any():
        raise InvalidDataError(
            f"{int(bad.sum())} luminosity distance(s) are negative, not finite or"
            f" beyond z = {z_max:g}, where the cosmology is tabulated"
        )
    return np.interp(d_l, _f64(cosmology.DL), _f64(cosmology.z))


def dDLdz(cosmology: Cosmology, z: np.ndarray) -> np.ndarray:
    r""":math:`\mathrm{d}D_L/\mathrm{d}z`, in Mpc."""
    return np.asarray(cosmology.dDLdz(_checked(cosmology, z)), dtype=np.float64)


def log_dVc_dz(cosmology: Cosmology, z: np.ndarray) -> np.ndarray:
    r""":math:`\log(\mathrm{d}V_c/\mathrm{d}z)` over the whole sky, the volume in
    :math:`\mathrm{Gpc}^3`.
    """
    return np.asarray(cosmology.logdVcdz(_checked(cosmology, z)), dtype=np.float64)
