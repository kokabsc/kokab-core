# Copyright 2026 The Kokab-Core Authors
# SPDX-License-Identifier: Apache-2.0


import equinox as eqx
import jax
import numpy as np
import pytest
from jax import numpy as jnp
from numpy.testing import assert_allclose

from kokab_core.constants import SPEED_OF_LIGHT
from kokab_core.cosmology import Cosmology, default_cosmology


#: Planck15's parameters, written out here rather than read off the object, so that the
#: reference integral below is a statement about the cosmology and not a restatement of
#: it.
H0, OMEGA_M = 67.74e3, 0.3075
MAX_Z = 4.0

#: Redshifts the tests ask about. Well inside the grid, and spread over the range where
#: the expansion history actually changes shape.
Z_SAMPLES = np.array([0.01, 0.1, 0.5, 1.0, 2.0, 3.0, 3.9])


@pytest.fixture(scope="module")
def cosmo() -> Cosmology:
    return default_cosmology()


@pytest.fixture(scope="module")
def reference() -> tuple[np.ndarray, np.ndarray]:
    r"""Comoving distance on a two-million point ``float64`` grid.

    The class integrates :math:`c / H_0 E(z)` by trapezoid on a grid of four thousand
    redshifts in ``float32``. This is the same integral done five hundred times more
    finely and at twice the precision, which makes the comparison a test of the method
    rather than of the arithmetic: agreement to a part in :math:`10^5` says the grid the
    class chose is fine enough, and nothing else would.
    """
    omega_lambda = 1.0 - OMEGA_M
    z = np.linspace(0.0, MAX_Z, 2_000_001)
    e_of_z = np.sqrt(omega_lambda + OMEGA_M * (1.0 + z) ** 3)
    integrand = (SPEED_OF_LIGHT / H0) / e_of_z
    dc = np.concatenate([
        [0.0],
        np.cumsum(np.diff(z) * 0.5 * (integrand[:-1] + integrand[1:])),
    ])
    return z, dc


# ---------------------------------------------------------------------------
# The expansion history
# ---------------------------------------------------------------------------


def test_expansion_rate_is_one_today(cosmo: Cosmology) -> None:
    r""":math:`E(0) = 1` by definition, and by closure of the density parameters."""
    assert_allclose(np.asarray(cosmo.z_to_E(0.0)), 1.0, rtol=1e-6)


def test_curvature_closes(cosmo: Cosmology) -> None:
    r""":math:`\Omega_\kappa` is not a parameter but what is left of one."""
    total = (
        cosmo.OmegaMatter + cosmo.OmegaRadiation + cosmo.OmegaLambda + cosmo.OmegaKappa
    )
    assert_allclose(np.asarray(total), 1.0, rtol=1e-7)


def test_expansion_rate_is_the_written_sum() -> None:
    """Every density parameter enters at its own power of ``1 + z``.

    A cosmology with all four densities distinct, so that a term dropped or given the
    wrong exponent cannot hide behind another.
    """
    c = Cosmology(H0, 0.3, 0.1, 0.4)
    zp1 = 1.0 + Z_SAMPLES
    expected = np.sqrt(0.4 + 0.2 * zp1**2 + 0.3 * zp1**3 + 0.1 * zp1**4)

    assert_allclose(np.asarray(c.z_to_E(Z_SAMPLES)), expected, rtol=1e-6)


# ---------------------------------------------------------------------------
# Distances
# ---------------------------------------------------------------------------


def test_comoving_distance_matches_a_fine_reference(cosmo, reference) -> None:
    """The tabulated integral is the integral, to a part in a hundred thousand."""
    z_ref, dc_ref = reference
    expected = np.interp(Z_SAMPLES, z_ref, dc_ref)

    assert_allclose(np.asarray(cosmo.z_to_Dc(Z_SAMPLES)), expected, rtol=1e-5)


def test_comoving_distance_starts_at_zero_and_grows(cosmo: Cosmology) -> None:
    assert_allclose(np.asarray(cosmo.z_to_Dc(0.0)), 0.0, atol=1e-12)
    assert np.all(np.diff(np.asarray(cosmo.Dc)) > 0.0)


def test_dDcdz_is_the_slope_of_Dc(cosmo, reference) -> None:
    r""":math:`\mathrm{d}D_c/\mathrm{d}z` is written in closed form and the table is its
    integral, so the two are only consistent if the integration was done right.
    """
    z_ref, dc_ref = reference
    step = 1e-4
    slope = (
        np.interp(Z_SAMPLES + step, z_ref, dc_ref)
        - np.interp(Z_SAMPLES - step, z_ref, dc_ref)
    ) / (2.0 * step)

    assert_allclose(np.asarray(cosmo.dDcdz(Z_SAMPLES)), slope, rtol=1e-5)


def test_luminosity_distance_is_the_comoving_one_stretched(cosmo: Cosmology) -> None:
    expected = np.asarray(cosmo.z_to_Dc(Z_SAMPLES)) * (1.0 + Z_SAMPLES)

    assert_allclose(np.asarray(cosmo.z_to_DL(Z_SAMPLES)), expected, rtol=1e-5)


def test_dDLdz_is_the_slope_of_DL(cosmo: Cosmology) -> None:
    step = 1e-3
    slope = (
        np.asarray(cosmo.z_to_DL(Z_SAMPLES + step))
        - np.asarray(cosmo.z_to_DL(Z_SAMPLES - step))
    ) / (2.0 * step)

    assert_allclose(np.asarray(cosmo.dDLdz(Z_SAMPLES)), slope, rtol=1e-3)


def test_distance_inverts_back_to_redshift(cosmo: Cosmology) -> None:
    """:math:`D_L(z)` is monotone, so interpolating it backwards is an inverse."""
    round_tripped = cosmo.DL_to_z(cosmo.z_to_DL(Z_SAMPLES))

    assert_allclose(np.asarray(round_tripped), Z_SAMPLES, atol=1e-4)


# ---------------------------------------------------------------------------
# Volumes
# ---------------------------------------------------------------------------


def test_comoving_volume_is_the_sphere_it_should_be(cosmo: Cosmology) -> None:
    r"""Flat space has :math:`V_c = \frac{4}{3}\pi D_c^3`, in closed form.

    ``Vc`` is arrived at the long way round -- integrate
    :math:`\mathrm{d}D_c/\mathrm{d}z` for the distance, build :math:`4\pi D_c^2
    \mathrm{d}D_c/\mathrm{d}z` from it, and integrate that -- so agreeing with the
    sphere volume is a check on both integrations, on the :math:`4\pi` of solid angle,
    and on the nine decades between :math:`\mathrm{Mpc}^3` and :math:`\mathrm{Gpc}^3`.
    """
    dc = np.asarray(cosmo.Dc, dtype=np.float64)
    expected = 4.0 * np.pi / 3.0 * dc**3 / 1e9
    got = np.asarray(cosmo.Vc, dtype=np.float64)

    # Everywhere, in absolute terms: no point on the grid is off by a millionth of the
    # largest volume the grid holds.
    assert np.max(np.abs(got - expected)) < 1e-6 * float(cosmo.Vc[-1])
    # And in relative terms once there is any volume to speak of. The first few cells
    # are excluded deliberately; the test below is what says why. The tolerance is set
    # by `float32` accumulated over four thousand trapezoid steps, not by the method.
    away_from_zero = np.asarray(cosmo.z) >= 0.1
    assert_allclose(got[away_from_zero], expected[away_from_zero], rtol=1e-4)


def test_the_volume_of_the_first_cell_is_the_trapezoid_rules(cosmo: Cosmology) -> None:
    r"""Near :math:`z = 0` the volume is right to a fraction of a cubic parsec and wrong
    by half.

    :math:`\mathrm{d}V_c/\mathrm{d}z` vanishes quadratically at the origin, and a
    trapezoid across the first cell of a quadratic returns :math:`\mathrm{d}z^3/2` where
    the integral is :math:`\mathrm{d}z^3/3` -- half as much again, no matter how fine
    the grid is made. It is worth knowing rather than worth fixing: the error is three
    parts in :math:`10^{20}` of a cubic gigaparsec, it falls away as :math:`z` grows,
    and nothing reads ``Vc`` at a redshift where there is no volume.
    """
    dc = np.asarray(cosmo.Dc, dtype=np.float64)
    exact = 4.0 * np.pi / 3.0 * dc**3 / 1e9

    assert_allclose(float(cosmo.Vc[1]) / exact[1], 1.5, rtol=1e-3)


def test_dVcdz_is_the_log_exponentiated(cosmo: Cosmology) -> None:
    log_dvc = np.asarray(cosmo.logdVcdz(Z_SAMPLES))

    assert_allclose(np.asarray(cosmo.dVcdz(Z_SAMPLES)), np.exp(log_dvc), rtol=1e-6)


def test_dVcdz_is_the_shell_volume(cosmo: Cosmology) -> None:
    r""":math:`\mathrm{d}V_c/\mathrm{d}z = 4\pi D_c^2\, \mathrm{d}D_c/\mathrm{d}z`."""
    dc = np.asarray(cosmo.z_to_Dc(Z_SAMPLES), dtype=np.float64)
    ddcdz = np.asarray(cosmo.dDcdz(Z_SAMPLES), dtype=np.float64)
    expected = 4.0 * np.pi * dc**2 * ddcdz / 1e9

    assert_allclose(np.asarray(cosmo.dVcdz(Z_SAMPLES)), expected, rtol=1e-5)


def test_there_is_no_volume_at_zero_redshift(cosmo: Cosmology) -> None:
    """No distance means no shell, which is why a rate per unit redshift vanishes
    here.
    """
    assert np.isneginf(np.asarray(cosmo.logdVcdz(0.0)))
    assert_allclose(np.asarray(cosmo.dVcdz(0.0)), 0.0, atol=1e-12)


def test_dVcdz_takes_a_distance_to_avoid_looking_one_up(cosmo: Cosmology) -> None:
    """Passing ``Dc`` is what breaks the circularity in ``__init__``, so it must
    agree.
    """
    dc = cosmo.z_to_Dc(Z_SAMPLES)

    assert_allclose(
        np.asarray(cosmo.dVcdz(Z_SAMPLES, Dc=dc)),
        np.asarray(cosmo.dVcdz(Z_SAMPLES)),
        rtol=1e-6,
    )


# ---------------------------------------------------------------------------
# The grid, and its edges
# ---------------------------------------------------------------------------


def test_the_grid_covers_what_was_asked_for() -> None:
    c = Cosmology(H0, OMEGA_M, 0.0, 1.0 - OMEGA_M, max_z=2.0, dz=1e-2)
    z = np.asarray(c.z)

    assert z[0] == 0.0
    assert z[-1] >= 2.0
    assert_allclose(np.diff(z), 1e-2, rtol=1e-4)
    assert c.Dc.shape == z.shape == c.Vc.shape


def test_past_the_grid_the_distance_is_clamped(cosmo: Cosmology) -> None:
    """``jnp.interp`` holds the last value rather than extrapolating or complaining.

    This is why a rate density written against this table has to refuse a ``z_max``
    beyond it: past the end the comoving distance stops growing while ``dDcdz`` keeps
    shrinking, so the volume element *falls* where the real one rises, and nothing
    anywhere says so.
    """
    beyond = np.array([5.0, 8.0, 20.0])
    last = float(np.asarray(cosmo.Dc)[-1])

    assert_allclose(np.asarray(cosmo.z_to_Dc(beyond)), last, rtol=1e-6)
    volume = np.asarray(cosmo.dVcdz(beyond))
    assert np.all(np.diff(volume) < 0.0), "the clamping is no longer visible here"


def test_a_finer_grid_agrees_with_a_coarser_one(reference) -> None:
    """The grid spacing is a resolution knob and nothing more."""
    z_ref, dc_ref = reference
    expected = np.interp(Z_SAMPLES, z_ref, dc_ref)

    for dz in (1e-2, 1e-3, 1e-4):
        c = Cosmology(H0, OMEGA_M, 0.0, 1.0 - OMEGA_M, max_z=MAX_Z, dz=dz)
        assert_allclose(np.asarray(c.z_to_Dc(Z_SAMPLES)), expected, rtol=1e-4)


# ---------------------------------------------------------------------------
# As a JAX object
# ---------------------------------------------------------------------------


def test_lookups_are_jittable_and_differentiable(cosmo: Cosmology) -> None:
    """The whole point of tabulating is that what comes after is plain array code."""
    eager = np.asarray(cosmo.logdVcdz(Z_SAMPLES))
    compiled = np.asarray(eqx.filter_jit(cosmo.logdVcdz)(Z_SAMPLES))
    assert_allclose(compiled, eager, rtol=1e-6)

    closed_over = np.asarray(jax.jit(lambda z: cosmo.logdVcdz(z))(Z_SAMPLES))
    assert_allclose(closed_over, eager, rtol=1e-6)

    grad = jax.grad(lambda z: cosmo.z_to_Dc(z))(1.0)
    assert np.isfinite(np.asarray(grad))
    # Interpolating a table differentiates to its slope, which is the integrand.
    assert_allclose(np.asarray(grad), np.asarray(cosmo.dDcdz(1.0)), rtol=1e-3)


def test_broadcasting_over_any_leading_shape(cosmo: Cosmology) -> None:
    z = jnp.asarray(Z_SAMPLES).reshape(1, -1) * jnp.ones((3, 1))

    assert cosmo.z_to_Dc(z).shape == (3, len(Z_SAMPLES))
    assert cosmo.logdVcdz(z).shape == (3, len(Z_SAMPLES))
    assert cosmo.z_to_E(z).shape == (3, len(Z_SAMPLES))


def test_a_bound_method_cannot_go_through_bare_jit(cosmo: Cosmology) -> None:
    """``jax.jit`` of ``cosmo.method`` hashes the cosmology, and a table is not
    hashable.

    Not a defect but a consequence: the tabulated redshifts are ``jax.Array`` fields, so
    the module they belong to cannot be a hash key, and ``jax.jit`` of a bound method
    wants one. ``eqx.filter_jit``, or closing over the cosmology in a lambda, is the way
    round it -- and it is the reason a rate carries the *name* of a cosmology as a
    static field rather than the cosmology itself.
    """
    with pytest.raises(TypeError, match="unhashable"):
        jax.jit(cosmo.logdVcdz)(Z_SAMPLES)
