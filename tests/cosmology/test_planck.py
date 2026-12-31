# Copyright 2026 The Kokab-Core Authors
# SPDX-License-Identifier: Apache-2.0


import numpy as np
import pytest
from numpy.testing import assert_allclose

from kokab_core.cosmology import (
    Cosmology,
    COSMOLOGY_REGISTRY,
    DEFAULT_COSMOLOGY,
    default_cosmology,
    get_cosmology,
    PLANCK_2013_Cosmology,
    PLANCK_2015_Cosmology,
    PLANCK_2018_Cosmology,
)


#: The published numbers each factory claims, in the units its constructor takes.
PLANCK_PARAMETERS = {
    "Planck13": (67.77e3, 0.30712),
    "Planck15": (67.74e3, 0.3075),
    "Planck18": (67.66e3, 0.30966),
}


@pytest.mark.parametrize("name", sorted(COSMOLOGY_REGISTRY))
def test_each_registered_name_builds_what_it_says(name: str) -> None:
    """A flat cosmology with the published :math:`H_0` and :math:`\\Omega_m`."""
    h_0, omega_m = PLANCK_PARAMETERS[name]
    c = get_cosmology(name)

    assert_allclose(np.asarray(c.Ho), h_0, rtol=1e-12)
    assert_allclose(np.asarray(c.OmegaMatter), omega_m, rtol=1e-12)
    assert_allclose(np.asarray(c.OmegaRadiation), 0.0, atol=0.0)
    assert_allclose(np.asarray(c.OmegaLambda), 1.0 - omega_m, rtol=1e-12)
    # Flat: the curvature left over is nothing.
    assert_allclose(np.asarray(c.OmegaKappa), 0.0, atol=1e-12)


def test_the_factories_are_what_the_registry_holds() -> None:
    assert COSMOLOGY_REGISTRY["Planck13"] is PLANCK_2013_Cosmology
    assert COSMOLOGY_REGISTRY["Planck15"] is PLANCK_2015_Cosmology
    assert COSMOLOGY_REGISTRY["Planck18"] is PLANCK_2018_Cosmology


def test_the_registry_cannot_be_written_to() -> None:
    """A read-only mapping, so nothing can quietly redefine what a name means."""
    with pytest.raises(TypeError):
        COSMOLOGY_REGISTRY["Planck15"] = PLANCK_2018_Cosmology  # pyright: ignore


def test_a_name_is_built_once_and_shared() -> None:
    """The whole reason a rate carries a name rather than a table.

    Building one integrates a few thousand redshifts twice. If asking for it by name
    rebuilt it, every evaluation of every rate written against it would pay for that,
    and nothing would be gained: a cosmology is immutable, so there is nothing a fresh
    copy could offer.
    """
    assert get_cosmology("Planck15") is get_cosmology("Planck15")
    assert default_cosmology() is get_cosmology(DEFAULT_COSMOLOGY)


def test_the_default_is_a_registered_name() -> None:
    assert DEFAULT_COSMOLOGY in COSMOLOGY_REGISTRY
    assert isinstance(default_cosmology(), Cosmology)


def test_an_unregistered_name_is_refused() -> None:
    """By name and not by silently falling back, since the two disagree measurably."""
    with pytest.raises(ValueError, match="no cosmology called 'Planck99'"):
        get_cosmology("Planck99")


def test_the_three_are_actually_different() -> None:
    """Three successive measurements of the same universe, so they nearly agree.

    Nearly, but not to the precision anything here works at: half a megaparsec apart at
    :math:`z = 1` out of some thirty-four hundred, which is one part in seven thousand
    and several thousand times the ``float32`` resolution of the number. Far too small
    to notice by eye and far too large for a test written against one of them to pass
    against another, which is what makes naming the cosmology worth doing.
    """
    distances = [float(get_cosmology(name).z_to_Dc(1.0)) for name in PLANCK_PARAMETERS]

    assert len(set(distances)) == 3
    assert max(distances) - min(distances) > 0.5  # Mpc
