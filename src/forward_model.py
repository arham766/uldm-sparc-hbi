"""Forward model for the composite soliton + regularised NFW halo.

This module implements the dark-matter rotation curve predicted by the
ultralight dark matter (ULDM) hypothesis: a soliton core at small radii
joined to a regularised Navarro-Frenk-White (NFW) profile in the outer
halo by a smooth logistic blend at a dynamically determined transition
radius.

References
----------
Schive, Chiueh & Broadhurst 2014, Nature Physics 10, 496 (arXiv:1406.6586)
    Soliton mass-radius and density relations from Schroedinger-Poisson
    cosmological simulations.
Navarro, Frenk & White 1996, ApJ 462, 563
    The dark-matter halo density profile (NFW).
Marsh 2016, Phys. Rep. 643, 1
    Review of ultralight axion / fuzzy dark matter phenomenology.

Convention
----------
The Schive normalisation is used throughout. With m22 = m_phi / 10^-22 eV
and M9 = M_halo / 10^9 M_sun, the soliton scaling relations are:

    r_c   proportional to  m22^-1  *  M9^-alpha
    rho_c proportional to  m22^-2  *  r_c^-4

where alpha is the core-halo coupling exponent (alpha = 1/3 corresponds
to the Schive 2014 prediction; alpha = 5/9 to the Padilla et al.
energy-matching prediction).

Computational notes
-------------------
JAX with float64. The radial integral for enclosed mass uses a
two-segment grid (log inner, linear outer) and the trapezoidal rule.
The transition radius is identified by a differentiable soft-argmin of
the log-density mismatch between soliton and NFW profiles, which keeps
the forward map smooth for HMC autodiff.

`build_batched_forward_model(batch)` returns a JIT-compiled, vmapped
callable that evaluates the model for all galaxies in a batch.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

try:
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from jax import jit, vmap
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "forward_model.py requires JAX. Install with: pip install 'jax[cuda12]'"
    ) from exc

from model_spec import (
    A_CORE_HALO,
    G_KPC_KMS2_PER_MSUN,
    GRID_LIN_POINTS,
    GRID_LOG_POINTS,
    INNER_RADIUS_FLOOR_KPC,
    NFW_REG_POWER,
    RHO_CRIT_MSUN_PER_KPC3,
    SOLITON_RHO_NORM,
    TRANSITION_RADIUS_CEIL_FACTOR,
    TRANSITION_RADIUS_FLOOR_KPC,
    TRANSITION_SHARPNESS_K,
    TRANSITION_SOFTMIN_BETA,
    TRANSITION_SOFTMIN_POINTS,
)

EPS = 1e-12  # numerical floor for divisions and logarithms


# ---------------------------------------------------------------------------
# Soliton scaling relations
# ---------------------------------------------------------------------------
def core_radius(
    log10_mphi: jnp.ndarray,
    log10_Mvir: jnp.ndarray,
    alpha: jnp.ndarray,
) -> jnp.ndarray:
    """Soliton core radius r_c [kpc].

    r_c = A_CORE_HALO * m22^-1 * (M_h/1e9 M_sun)^-alpha

    The exponent -1 on m22 is the standard Schive (p=1) convention.
    For Chavanis (p=2), substitute m22^-2 above.
    """
    m22 = 10.0 ** (log10_mphi + 22.0)
    m9 = 10.0 ** (log10_Mvir - 9.0)
    return A_CORE_HALO * (m22 ** -1.0) * (m9 ** (-alpha))


def central_density(
    log10_mphi: jnp.ndarray,
    r_c: jnp.ndarray,
) -> jnp.ndarray:
    """Soliton central density rho_c [M_sun / kpc^3].

    rho_c = SOLITON_RHO_NORM * m22^-2 * r_c^-4

    Standard Schive 2014 normalisation (supplementary equation 4).
    The negative m22 exponent reflects that lighter bosons have larger
    de Broglie wavelengths and therefore less dense soliton cores.
    """
    m22 = 10.0 ** (log10_mphi + 22.0)
    return SOLITON_RHO_NORM * (m22 ** -2.0) * (r_c ** -4.0)


def rho_soliton(
    r: jnp.ndarray,
    r_c: jnp.ndarray,
    rho_c: jnp.ndarray,
) -> jnp.ndarray:
    """Empirical soliton density profile from Schive 2014.

    rho_sol(r) = rho_c / [1 + 0.091 (r/r_c)^2]^8
    """
    return rho_c / (1.0 + 0.091 * (r / jnp.maximum(r_c, EPS)) ** 2.0) ** 8.0


# ---------------------------------------------------------------------------
# NFW halo
# ---------------------------------------------------------------------------
def nfw_params(
    log10_Mvir: jnp.ndarray,
    c200: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Return (r_200, r_s, rho_s) [kpc, kpc, M_sun/kpc^3]."""
    mvir = 10.0 ** log10_Mvir
    r200 = (
        (3.0 * mvir) / (4.0 * jnp.pi * 200.0 * RHO_CRIT_MSUN_PER_KPC3)
    ) ** (1.0 / 3.0)
    c200_safe = jnp.maximum(c200, 1e-4)
    r_s = r200 / c200_safe
    f_c = jnp.log1p(c200_safe) - c200_safe / (1.0 + c200_safe)
    rho_s = mvir / (4.0 * jnp.pi * r_s ** 3 * jnp.maximum(f_c, EPS))
    return r200, r_s, rho_s


def rho_nfw_raw(
    r: jnp.ndarray,
    r_s: jnp.ndarray,
    rho_s: jnp.ndarray,
) -> jnp.ndarray:
    """Standard NFW density: rho(r) = rho_s / [x (1+x)^2], x = r/r_s."""
    x = jnp.maximum(r / jnp.maximum(r_s, EPS), EPS)
    return rho_s / (x * (1.0 + x) ** 2.0)


# ---------------------------------------------------------------------------
# Soliton-to-NFW blend
# ---------------------------------------------------------------------------
def sigma_logistic(
    r: jnp.ndarray,
    r_eps: jnp.ndarray,
    k: float = TRANSITION_SHARPNESS_K,
) -> jnp.ndarray:
    """Logistic switch: 1 for r << r_eps, 0 for r >> r_eps."""
    return 1.0 / (1.0 + jnp.exp(k * (r - r_eps)))


def nfw_regularizer(
    r: jnp.ndarray,
    r_eps: jnp.ndarray,
    power: float = NFW_REG_POWER,
) -> jnp.ndarray:
    """Inner suppression of the NFW cusp.

    Returns 1 - exp(-(r/r_eps)^power); -> 0 as r->0, -> 1 for r >> r_eps.
    """
    scale = jnp.maximum(r_eps, TRANSITION_RADIUS_FLOOR_KPC)
    return 1.0 - jnp.exp(-((r / scale) ** power))


def rho_nfw_regularized(
    r: jnp.ndarray,
    r_s: jnp.ndarray,
    rho_s: jnp.ndarray,
    r_eps: jnp.ndarray,
) -> jnp.ndarray:
    """NFW density with the inner-cusp regulariser applied."""
    return nfw_regularizer(r, r_eps) * rho_nfw_raw(r, r_s, rho_s)


# ---------------------------------------------------------------------------
# Transition radius (differentiable soft-argmin)
# ---------------------------------------------------------------------------
def _log_density_mismatch(
    log_r: jnp.ndarray,
    log10_mphi: jnp.ndarray,
    log10_Mvir: jnp.ndarray,
    alpha: jnp.ndarray,
    c200: jnp.ndarray,
) -> jnp.ndarray:
    """log(rho_sol / rho_NFW) at a single radius. Zero at the handoff."""
    r = jnp.exp(log_r)
    r_c = core_radius(log10_mphi, log10_Mvir, alpha)
    rho_c = central_density(log10_mphi, r_c)
    _, r_s, rho_s = nfw_params(log10_Mvir, c200)
    rho_sol = rho_soliton(r, r_c, rho_c)
    rho_nfw = rho_nfw_raw(r, r_s, rho_s)
    return jnp.log(jnp.maximum(rho_sol, EPS)) - jnp.log(jnp.maximum(rho_nfw, EPS))


def transition_radius(
    log10_mphi: jnp.ndarray,
    log10_Mvir: jnp.ndarray,
    alpha: jnp.ndarray,
    c200: jnp.ndarray,
    r_data_max: jnp.ndarray,
) -> jnp.ndarray:
    """Smooth approximation to the soliton/NFW intersection radius.

    Evaluates |log(rho_sol/rho_NFW)| on a fixed log-r grid and returns a
    softmax-weighted mean of the grid positions, peaked at the
    minimum-mismatch radius. This preserves the dynamic-intersection
    idea while keeping the map differentiable for HMC.
    """
    r_c = core_radius(log10_mphi, log10_Mvir, alpha)
    _, r_s, _ = nfw_params(log10_Mvir, c200)
    r_lo = jnp.log(jnp.maximum(TRANSITION_RADIUS_FLOOR_KPC, INNER_RADIUS_FLOOR_KPC))
    r_hi_val = TRANSITION_RADIUS_CEIL_FACTOR * jnp.maximum(
        r_data_max, jnp.maximum(r_c, r_s)
    )
    r_hi = jnp.log(jnp.maximum(r_hi_val, jnp.exp(r_lo) * 10.0))

    grid = jnp.linspace(r_lo, r_hi, TRANSITION_SOFTMIN_POINTS)
    mismatch = jnp.abs(
        vmap(
            lambda x: _log_density_mismatch(x, log10_mphi, log10_Mvir, alpha, c200)
        )(grid)
    )
    weights = jax.nn.softmax(
        -TRANSITION_SOFTMIN_BETA * (mismatch - jnp.min(mismatch))
    )
    log_r_eps = jnp.sum(weights * grid)
    return jnp.exp(log_r_eps)


# ---------------------------------------------------------------------------
# Composite density and enclosed mass
# ---------------------------------------------------------------------------
def rho_composite(
    r: jnp.ndarray,
    log10_mphi: jnp.ndarray,
    alpha: jnp.ndarray,
    log10_Mvir: jnp.ndarray,
    c200: jnp.ndarray,
    r_eps: jnp.ndarray,
) -> jnp.ndarray:
    """Soliton + regularised NFW blended with the logistic switch."""
    r_c = core_radius(log10_mphi, log10_Mvir, alpha)
    rho_c = central_density(log10_mphi, r_c)
    _, r_s, rho_s = nfw_params(log10_Mvir, c200)
    rho_sol = rho_soliton(r, r_c, rho_c)
    rho_nfw_reg = rho_nfw_regularized(r, r_s, rho_s, r_eps)
    sig = sigma_logistic(r, r_eps)
    return sig * rho_sol + (1.0 - sig) * rho_nfw_reg


def integration_grid(r_data_max: jnp.ndarray) -> jnp.ndarray:
    """Two-segment integration grid (log inner, linear outer)."""
    r_min = INNER_RADIUS_FLOOR_KPC
    r_max = jnp.maximum(r_data_max * 1.5, r_min * 100.0)
    r_split = jnp.exp(0.5 * (jnp.log(r_min) + jnp.log(r_max)))
    log_part = jnp.exp(
        jnp.linspace(jnp.log(r_min), jnp.log(r_split), GRID_LOG_POINTS)
    )
    lin_part = jnp.linspace(r_split, r_max, GRID_LIN_POINTS + 1)[1:]
    return jnp.concatenate([log_part, lin_part], axis=0)


def cumulative_trapezoid(x: jnp.ndarray, y: jnp.ndarray) -> jnp.ndarray:
    """Cumulative trapezoidal integral, starting at zero."""
    dx = jnp.diff(x)
    trap = 0.5 * (y[:-1] + y[1:]) * dx
    csum = jnp.cumsum(trap)
    return jnp.concatenate([jnp.array([0.0], dtype=x.dtype), csum], axis=0)


def enclosed_mass_from_density(
    r_grid: jnp.ndarray,
    rho_grid: jnp.ndarray,
) -> jnp.ndarray:
    """M(r) = integral_0^r 4 pi r'^2 rho(r') dr'."""
    integrand = 4.0 * jnp.pi * (r_grid ** 2.0) * rho_grid
    return cumulative_trapezoid(r_grid, integrand)


# ---------------------------------------------------------------------------
# Dark-matter circular velocity
# ---------------------------------------------------------------------------
def dark_matter_velocity(
    rad: jnp.ndarray,
    log10_mphi: jnp.ndarray,
    alpha: jnp.ndarray,
    log10_Mvir: jnp.ndarray,
    c200: jnp.ndarray,
) -> jnp.ndarray:
    """V_DM(r) = sqrt(G M_enc(r) / r) interpolated to the observed radii."""
    r_data_max = jnp.max(rad)
    r_eps = transition_radius(log10_mphi, log10_Mvir, alpha, c200, r_data_max)
    r_grid = integration_grid(r_data_max)
    rho_dm = rho_composite(r_grid, log10_mphi, alpha, log10_Mvir, c200, r_eps)
    m_dm = enclosed_mass_from_density(r_grid, rho_dm)
    v_dm_grid = jnp.sqrt(
        jnp.maximum(
            G_KPC_KMS2_PER_MSUN * m_dm / jnp.maximum(r_grid, INNER_RADIUS_FLOOR_KPC),
            0.0,
        )
    )
    return jnp.interp(rad, r_grid, v_dm_grid)


# ---------------------------------------------------------------------------
# Total rotation curve and batched JIT wrapper
# ---------------------------------------------------------------------------
def total_velocity_squared(
    vgas: jnp.ndarray,
    vdisk: jnp.ndarray,
    vbul: jnp.ndarray,
    v_dm: jnp.ndarray,
    Upsilon_disk: jnp.ndarray,
    Upsilon_bul: jnp.ndarray,
) -> jnp.ndarray:
    """V^2_model = V^2_gas + Y_d V^2_disk + Y_b V^2_bul + V^2_DM."""
    return (
        vgas ** 2.0
        + Upsilon_disk * vdisk ** 2.0
        + Upsilon_bul * vbul ** 2.0
        + v_dm ** 2.0
    )


def v_model_single(
    rad: jnp.ndarray,
    vgas: jnp.ndarray,
    vdisk: jnp.ndarray,
    vbul: jnp.ndarray,
    *,
    log10_mphi: jnp.ndarray,
    alpha: jnp.ndarray,
    log10_Mvir: jnp.ndarray,
    c200: jnp.ndarray,
    Upsilon_disk: jnp.ndarray,
    Upsilon_bul: jnp.ndarray,
) -> jnp.ndarray:
    """Total predicted rotation curve V_model(r) for one galaxy."""
    v_dm = dark_matter_velocity(rad, log10_mphi, alpha, log10_Mvir, c200)
    v2 = total_velocity_squared(vgas, vdisk, vbul, v_dm, Upsilon_disk, Upsilon_bul)
    return jnp.sqrt(jnp.maximum(v2, 0.0))


def build_batched_forward_model(
    batch: dict[str, np.ndarray],
) -> Callable[..., jnp.ndarray]:
    """Return a JIT-compiled, vmapped forward model for a galaxy batch.

    Parameters
    ----------
    batch : dict
        Output of `data_loader.get_batch_arrays`. Must contain
        rad, vgas, vdisk, vbul, n_pts, n_max.

    Returns
    -------
    callable(log10_mphi, alpha, log10_Mvir, c200, Upsilon_disk, Upsilon_bul)
        Per-galaxy arguments are arrays of shape (N_gal,); the two global
        arguments are scalars. Returns predicted velocities of shape
        (N_gal, n_max), zero-padded at unused indices.
    """
    rad = jnp.asarray(batch["rad"], dtype=jnp.float64)
    vgas = jnp.asarray(batch["vgas"], dtype=jnp.float64)
    vdisk = jnp.asarray(batch["vdisk"], dtype=jnp.float64)
    vbul = jnp.asarray(batch["vbul"], dtype=jnp.float64)
    n_pts = jnp.asarray(batch["n_pts"], dtype=jnp.int32)
    n_max = int(batch["n_max"])

    def single_wrap(
        rad_i, vgas_i, vdisk_i, vbul_i, n_i,
        log10_mphi, alpha,
        log10_Mvir_i, c200_i, Upsilon_disk_i, Upsilon_bul_i,
    ):
        idx = jnp.arange(n_max)
        valid = idx < n_i
        rad_eff = jnp.where(valid, rad_i, 1e-3)
        vgas_eff = jnp.where(valid, vgas_i, 0.0)
        vdisk_eff = jnp.where(valid, vdisk_i, 0.0)
        vbul_eff = jnp.where(valid, vbul_i, 0.0)
        vmod = v_model_single(
            rad_eff, vgas_eff, vdisk_eff, vbul_eff,
            log10_mphi=log10_mphi,
            alpha=alpha,
            log10_Mvir=log10_Mvir_i,
            c200=c200_i,
            Upsilon_disk=Upsilon_disk_i,
            Upsilon_bul=Upsilon_bul_i,
        )
        return jnp.where(valid, vmod, 0.0)

    vmapped = vmap(
        single_wrap,
        in_axes=(0, 0, 0, 0, 0, None, None, 0, 0, 0, 0),
    )
    return jit(vmapped)
