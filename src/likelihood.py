"""Step 3 — revised likelihood and prior utilities.

This file is intentionally small and consistent with the revised Step 4 model.
It provides:
- the mass-concentration prior mean in log10 space
- exact masked Gaussian log-likelihood
- reduced chi^2 helpers
- prior summaries / bounds checks
"""

from __future__ import annotations

import numpy as np

try:
    import jax.numpy as jnp
    from jax.scipy.stats import norm as jax_norm
except ImportError as exc:  # pragma: no cover
    raise ImportError("likelihood.py requires JAX.") from exc

from model_spec import (
    ALPHA_MAX,
    ALPHA_MIN,
    LOG10_C200_SIGMA,
    LOG10_MPHI_MAX,
    LOG10_MPHI_MIN,
    LOG10_MVIR_MAX,
    LOG10_MVIR_MIN,
    LOG_UPS_BULGE_MU,
    LOG_UPS_BULGE_SIGMA,
    LOG_UPS_DISK_MU,
    LOG_UPS_DISK_SIGMA,
)


def mu_log10_c200(log10_Mvir: jnp.ndarray) -> jnp.ndarray:
    """Mass-concentration relation in log10 space.

    Dutton & Maccio-like mean relation, matching the earlier implementation.
    """
    return 0.905 - 0.101 * (log10_Mvir - 12.0)


# Alias used by the revised Step 4 loader.
mu_c200 = mu_log10_c200


def masked_gaussian_loglik(vobs: jnp.ndarray, vmod: jnp.ndarray, sigma: jnp.ndarray, mask: jnp.ndarray) -> jnp.ndarray:
    sigma_safe = jnp.maximum(sigma, 1e-6)
    logp = jax_norm.logpdf(vobs, loc=vmod, scale=sigma_safe)
    return jnp.sum(jnp.where(mask, logp, 0.0))


def reduced_chi2(vobs: np.ndarray, vmod: np.ndarray, sigma: np.ndarray, mask: np.ndarray, n_params: int) -> float:
    vobs_m = vobs[mask]
    vmod_m = vmod[mask]
    sigma_m = np.maximum(sigma[mask], 1e-6)
    chi2 = np.sum(((vobs_m - vmod_m) / sigma_m) ** 2)
    dof = max(int(vobs_m.size) - int(n_params), 1)
    return float(chi2 / dof)


def parameter_bounds_ok(log10_mphi: float, alpha: float, log10_Mvir: np.ndarray) -> bool:
    if not (LOG10_MPHI_MIN <= log10_mphi <= LOG10_MPHI_MAX):
        return False
    if not (ALPHA_MIN <= alpha <= ALPHA_MAX):
        return False
    if np.any((log10_Mvir < LOG10_MVIR_MIN) | (log10_Mvir > LOG10_MVIR_MAX)):
        return False
    return True


def prior_summary() -> dict[str, float]:
    return {
        "log10_mphi_min": LOG10_MPHI_MIN,
        "log10_mphi_max": LOG10_MPHI_MAX,
        "alpha_min": ALPHA_MIN,
        "alpha_max": ALPHA_MAX,
        "log10_mvir_min": LOG10_MVIR_MIN,
        "log10_mvir_max": LOG10_MVIR_MAX,
        "log10_c200_sigma": LOG10_C200_SIGMA,
        "log_ups_disk_mu": LOG_UPS_DISK_MU,
        "log_ups_disk_sigma": LOG_UPS_DISK_SIGMA,
        "log_ups_bulge_mu": LOG_UPS_BULGE_MU,
        "log_ups_bulge_sigma": LOG_UPS_BULGE_SIGMA,
    }
