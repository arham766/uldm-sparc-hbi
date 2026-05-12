"""Smoke tests for the forward-model physics functions.

These are not full unit tests; they confirm that the implemented
scaling relations behave as expected under the standard Schive
normalisation. Run with `pytest tests/`.
"""
from __future__ import annotations

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np


def test_core_radius_m22_scaling():
    """r_c should scale as m22^-1 at fixed M_vir, alpha."""
    from forward_model import core_radius

    alpha = 0.5
    log10_Mvir = 11.0
    log10_mphi_a = -22.0  # m22 = 1
    log10_mphi_b = -23.0  # m22 = 0.1

    rc_a = float(core_radius(log10_mphi_a, log10_Mvir, alpha))
    rc_b = float(core_radius(log10_mphi_b, log10_Mvir, alpha))
    # If m22 is 10x smaller, r_c should be 10x larger (m22^-1).
    assert np.isclose(rc_b / rc_a, 10.0, rtol=1e-6)


def test_central_density_m22_scaling():
    """rho_c should scale as m22^-2 at fixed r_c (Schive normalisation)."""
    from forward_model import central_density

    r_c = 1.0  # kpc
    log10_mphi_a = -22.0  # m22 = 1
    log10_mphi_b = -23.0  # m22 = 0.1

    rho_a = float(central_density(log10_mphi_a, r_c))
    rho_b = float(central_density(log10_mphi_b, r_c))
    # If m22 is 10x smaller, rho_c should be 100x larger (m22^-2).
    assert np.isclose(rho_b / rho_a, 100.0, rtol=1e-6), (
        f"Got ratio {rho_b / rho_a}, expected 100.0. "
        "Check that central_density uses m22^-2, not m22^+2."
    )


def test_central_density_r_c_scaling():
    """rho_c should scale as r_c^-4 at fixed m22."""
    from forward_model import central_density

    log10_mphi = -22.0
    rho_a = float(central_density(log10_mphi, 1.0))
    rho_b = float(central_density(log10_mphi, 2.0))
    # Double r_c, expect rho_c to drop by 2^4 = 16.
    assert np.isclose(rho_a / rho_b, 16.0, rtol=1e-6)


def test_soliton_profile_normalisation():
    """rho_sol(0) should equal rho_c."""
    from forward_model import rho_soliton
    import jax.numpy as jnp

    rho_c = 1.0e7
    r_c = 1.0
    val_at_zero = float(rho_soliton(jnp.array(0.0), r_c, rho_c))
    assert np.isclose(val_at_zero, rho_c, rtol=1e-6)


def test_soliton_profile_falloff():
    """rho_sol(r_c) should equal rho_c / (1 + 0.091)^8."""
    from forward_model import rho_soliton
    import jax.numpy as jnp

    rho_c = 1.0e7
    r_c = 1.0
    expected = rho_c / (1.0 + 0.091) ** 8.0
    val_at_rc = float(rho_soliton(jnp.array(r_c), r_c, rho_c))
    assert np.isclose(val_at_rc, expected, rtol=1e-6)


def test_nfw_params_sanity():
    """Spot-check (r_200, r_s, rho_s) for a typical Milky-Way-mass halo."""
    from forward_model import nfw_params

    log10_Mvir = 12.0  # 10^12 M_sun
    c200 = 10.0
    r200, r_s, rho_s = nfw_params(log10_Mvir, c200)
    r200, r_s, rho_s = float(r200), float(r_s), float(rho_s)
    # r_200 should be of order 200 kpc for a 10^12 halo.
    assert 100.0 < r200 < 400.0
    # r_s = r_200 / c
    assert np.isclose(r_s, r200 / c200, rtol=1e-6)
    # rho_s should be positive and finite.
    assert np.isfinite(rho_s) and rho_s > 0.0


if __name__ == "__main__":
    test_core_radius_m22_scaling()
    test_central_density_m22_scaling()
    test_central_density_r_c_scaling()
    test_soliton_profile_normalisation()
    test_soliton_profile_falloff()
    test_nfw_params_sanity()
    print("All forward-model smoke tests passed.")
