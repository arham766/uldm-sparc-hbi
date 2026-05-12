"""Step 4 — Hierarchical Bayesian ULDM inference (Phase 1+2 update).

Changes from the previous version
----------------------------------

Phase 1: V_flat -> M_halo virial prior
    A soft Normal prior on log10_Mvir is derived from each galaxy's observed
    flat rotation velocity via the NFW virial relation.  This prevents the
    sampler from assigning physically implausible halo masses and directly
    breaks the alpha-mphi degeneracy:

        Mode A (high alpha, low mphi) requires very small core radii for
        massive-halo galaxies, which do not fit the observed rotation curves.

        Mode B (near-zero alpha, high mphi) predicts a nearly constant core
        radius ~1.2 kpc for ALL galaxies, which is disfavoured by massive
        galaxies whose inner-profile shapes do not show that feature.

    Implementation:
        mu_vflat_i = vflat_to_log10_mvir(vflat_i)   [NFW virial relation]
        numpyro.factor("vflat_prior",
            Normal(mu_vflat_i, VFLAT_MVIR_PRIOR_SIGMA).log_prob(log10_Mvir_i))

Phase 2: SMHM prior (Moster+2013)
    For galaxies with reliable stellar mass estimates (log10_Mstar > 9.0),
    an additional halo-mass constraint is applied from the Stellar-to-Halo
    Mass Relation.  The scatter is graded:
        log10_Mstar >= 9.5 : sigma = 0.20 dex  (Moster+2013 calibrated regime)
        9.0 <= * < 9.5     : sigma = 0.30 dex  (mild extrapolation)
        log10_Mstar < 9.0  : sigma = 0.50 dex  (effectively uninformative;
                                                  vflat prior dominates)

    The stellar mass is computed inside the model from the sampled Upsilon_disk
    and the pre-computed log10_L_disk (from SB profile integration in
    data_loader.py):
        log10_Mstar_i = log10(Upsilon_disk_i) + log10_L_disk_i

    Implementation:
        mu_smhm_i = smhm_moster13(log10_Mstar_i)
        numpyro.factor("smhm_prior",
            Normal(mu_smhm_i, sigma_smhm_i).log_prob(log10_Mvir_i))

Combined effect
    For every galaxy, log10_Mvir is now softly constrained from TWO independent
    directions.  The joint log-prior is the sum of both Normal log-probs.
    Because the two priors agree reasonably for well-behaved galaxies and
    both penalise the unphysical halo masses that Mode A and Mode B require
    in different subpopulations, the posterior becomes unimodal.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np

try:
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from jax import jit, random, vmap
    JAX_AVAILABLE = True
except ImportError:
    JAX_AVAILABLE = False
    import numpy as jnp  # type: ignore

try:
    import numpyro
    import numpyro.distributions as dist
    from numpyro.infer import MCMC, NUTS, Predictive, init_to_median
    NUMPYRO_AVAILABLE = True
except ImportError:
    NUMPYRO_AVAILABLE = False

try:
    import arviz as az
    ARVIZ_AVAILABLE = True
except ImportError:
    ARVIZ_AVAILABLE = False

from model_spec import (
    # ---- ULDM priors ----
    ALPHA_MAX, ALPHA_MIN,
    LOG10_MPHI_MAX, LOG10_MPHI_MIN,
    # ---- halo priors ----
    LOG10_C200_SIGMA,
    LOG10_MVIR_MAX, LOG10_MVIR_MIN,
    # ---- stellar priors ----
    LOG_UPS_BULGE_MU, LOG_UPS_BULGE_SIGMA,
    LOG_UPS_DISK_MU,  LOG_UPS_DISK_SIGMA,
    # ---- sampler ----
    SAMPLER_CONFIGS, SamplerConfig,
    # ---- Phase 1: vflat prior ----
    G_KPC_KMS2_PER_MSUN,
    RHO_CRIT_MSUN_PER_KPC3,
    VFLAT_C200_TYPICAL,
    VFLAT_MIN_KMS,
    VFLAT_MVIR_PRIOR_SIGMA,
    # ---- Phase 2: SMHM prior ----
    SMHM_BETA, SMHM_GAMMA, SMHM_LOG10_M1, SMHM_N,
    SMHM_MVIR_MAX_CLIP, SMHM_MVIR_MIN_CLIP,
    SMHM_MSTAR_MIN_THR, SMHM_MSTAR_HI_THR,
    SMHM_SIGMA_HI, SMHM_SIGMA_MID,
    # ---- helpers ----
    normalise_name_set, sample_manifest_filename,
)
from likelihood import mu_log10_c200

PILOT_GALAXIES = ["NGC0300", "NGC2403", "IC4202", "DDO154", "NGC2841"]


# ===========================================================================
# Phase 1 helper: V_flat -> expected log10(M_vir)
# ===========================================================================

def _vflat_to_log10_mvir_np(vflat_arr: np.ndarray) -> np.ndarray:
    """NumPy version used to pre-compute the prior mean array at run time.

    For each galaxy we compute the expected halo virial mass from its
    observed flat rotation velocity using the NFW virial relation:

        V_max / V_200 = sqrt(0.216 * c / f(c)),   f(c) = ln(1+c) - c/(1+c)

    At c200 = VFLAT_C200_TYPICAL = 10, V_max / V_200 ≈ 1.19.
    V_200 is then used to derive M_200 via the virial definition.
    """
    c  = float(VFLAT_C200_TYPICAL)
    fc = np.log(1.0 + c) - c / (1.0 + c)
    vmax_over_v200 = np.sqrt(0.216 * c / fc)   # ≈ 1.19

    vflat_safe = np.maximum(vflat_arr, float(VFLAT_MIN_KMS))
    v200 = vflat_safe / vmax_over_v200

    denom = G_KPC_KMS2_PER_MSUN * (4.0 / 3.0) * np.pi * 200.0 * RHO_CRIT_MSUN_PER_KPC3
    r200  = v200 / np.sqrt(denom)
    M200  = (4.0 / 3.0) * np.pi * 200.0 * RHO_CRIT_MSUN_PER_KPC3 * r200**3
    return np.clip(np.log10(np.maximum(M200, 1e8)), LOG10_MVIR_MIN, LOG10_MVIR_MAX)


# ===========================================================================
# Phase 2 helper: SMHM scatter array (computed in NumPy, passed as constant)
# ===========================================================================

def _smhm_sigma_array_np(log10_L_disk: np.ndarray, log10_ups_disk_mu: float) -> np.ndarray:
    """Return the SMHM prior scatter for each galaxy, evaluated at prior-mean Upsilon.

    Returns
    -------
    sigma : (n_gal,) float64 array
        SMHM_SIGMA_HI  (0.20 dex) for log10_Mstar >= 9.5  (well-calibrated)
        SMHM_SIGMA_MID (0.30 dex) for 9.0 <= log10_Mstar < 9.5 (mild extrapolation)
        np.inf for log10_Mstar < 9.0  (SMHM disabled; factor contributes 0 to log-prob)

    Setting sigma=inf for dwarfs disables the SMHM factor cleanly: the Normal
    log-prob approaches zero regardless of the Mvir value, so dwarfs are
    governed entirely by the V_flat prior (Phase 1).
    """
    ups_mu      = float(np.exp(log10_ups_disk_mu))
    log10_mstar = log10_L_disk + np.log10(ups_mu)

    sigma = np.where(
        log10_mstar >= SMHM_MSTAR_HI_THR,
        SMHM_SIGMA_HI,
        np.where(log10_mstar >= SMHM_MSTAR_MIN_THR, SMHM_SIGMA_MID, np.inf),
    )
    return sigma.astype(np.float64)


# ===========================================================================
# Dimension helper
# ===========================================================================

def total_dimension(n_gal: int, n_bulge: int, sample_alpha: bool = True) -> int:
    """Return the true number of sampled scalar parameters."""
    return (1 if sample_alpha else 0) + 1 + 3 * n_gal + n_bulge


# ===========================================================================
# Build the JIT-compiled forward model (unchanged from v1)
# ===========================================================================

def build_jax_forward_model(batch: dict[str, Any]):
    from forward_model import v_model_single

    rad_jax   = jnp.array(batch["rad"],   dtype=jnp.float64)
    vgas_jax  = jnp.array(batch["vgas"],  dtype=jnp.float64)
    vdisk_jax = jnp.array(batch["vdisk"], dtype=jnp.float64)
    vbul_jax  = jnp.array(batch["vbul"],  dtype=jnp.float64)
    n_pts_jax = jnp.array(batch["n_pts"], dtype=jnp.int32)
    n_max     = int(batch["n_max"])

    def single_wrapper(
        rad_i, vgas_i, vdisk_i, vbul_i, n_i,
        log10_mphi, alpha, log10_mvir_i, c200_i, ups_disk_i, ups_bul_i,
    ):
        idx      = jnp.arange(n_max)
        valid    = idx < n_i
        rad_eff  = jnp.where(valid, rad_i,   1e-3)
        vgas_eff = jnp.where(valid, vgas_i,  0.0)
        vdisk_eff= jnp.where(valid, vdisk_i, 0.0)
        vbul_eff = jnp.where(valid, vbul_i,  0.0)
        vmod = v_model_single(
            rad_eff, vgas_eff, vdisk_eff, vbul_eff,
            log10_mphi=log10_mphi, alpha=alpha,
            log10_Mvir=log10_mvir_i, c200=c200_i,
            Upsilon_disk=ups_disk_i, Upsilon_bul=ups_bul_i,
        )
        return jnp.where(valid, vmod, 0.0)

    vmapped = vmap(single_wrapper, in_axes=(0,0,0,0,0,None,None,0,0,0,0))
    if JAX_AVAILABLE:
        vmapped = jit(vmapped)

    def forward_model_call(log10_mphi, alpha, log10_mvir, c200, ups_disk, ups_bul):
        return vmapped(
            rad_jax, vgas_jax, vdisk_jax, vbul_jax, n_pts_jax,
            log10_mphi, alpha, log10_mvir, c200, ups_disk, ups_bul,
        )

    return forward_model_call


# ===========================================================================
# NumPyro model  (Phase 1+2)
# ===========================================================================

def make_uldm_model(
    forward_fn,
    n_gal:     int,
    bulge_idx: np.ndarray,
    *,
    # pre-computed prior-mean arrays (shape [n_gal])
    mu_log10_mvir_vflat: np.ndarray,   # Phase 1: V_flat prior mean
    smhm_sigma:          np.ndarray,   # Phase 2: per-galaxy SMHM scatter
    log10_L_disk:        np.ndarray,   # Phase 2: pre-computed log10(L_disk)
    # alpha settings
    alpha_min:   float,
    alpha_max:   float,
    fixed_alpha: float | None = None,
):
    """Build the NumPyro hierarchical model with Phase 1+2 halo-mass priors.

    Parameters
    ----------
    forward_fn           : JIT-compiled batched forward model
    n_gal                : number of galaxies
    bulge_idx            : indices (into the galaxy axis) of bulge galaxies
    mu_log10_mvir_vflat  : (n_gal,) prior mean for log10_Mvir from V_flat
    smhm_sigma           : (n_gal,) SMHM scatter per galaxy
    log10_L_disk         : (n_gal,) pre-computed log10(L_disk) from SB profiles
    alpha_min / alpha_max: prior bounds for the core-halo scaling exponent
    fixed_alpha          : if not None, alpha is fixed (sensitivity run)
    """
    bulge_idx_jax = jnp.asarray(bulge_idx, dtype=jnp.int32)
    n_bulge       = int(bulge_idx.size)
    sample_alpha  = (fixed_alpha is None)

    # Convert pre-computed arrays to JAX constants (shape [n_gal])
    mu_mvir_vflat_jax = jnp.asarray(mu_log10_mvir_vflat, dtype=jnp.float64)
    smhm_sigma_jax    = jnp.asarray(smhm_sigma,          dtype=jnp.float64)
    log10_L_disk_jax  = jnp.asarray(log10_L_disk,        dtype=jnp.float64)

    # ------------------------------------------------------------------ #
    # ---- SMHM Moster+2013 inside JAX (differentiable) ----              #
    # ------------------------------------------------------------------ #
    # Moster+2013 gives the FORWARD relation (Eq. 2 of Moster+2013):      #
    #                                                                     #
    #   M_*(M_h) = M_h * 2N / [(M_h/M1)^-beta + (M_h/M1)^gamma]            #
    #                                                                     #
    # For a prior on log10(M_h) given observed log10(M_*), we need the    #
    # INVERSE relation M_h(M_*).  The previous implementation substituted #
    # M_* for M_h in the ratio, which is algebraically incorrect and gave #
    # M_h values ~1.5-2 dex too high for SPARC-mass galaxies (pushing the #
    # prior centers to 13-14.5 log M_sun for galaxies whose data prefer   #
    # 11-12 dex).  That was the bug.                                      #
    #                                                                     #
    # Correct approach: precompute the forward M*(M_h) relation on a      #
    # dense grid in log10(M_h), then invert by interpolation.  This is a  #
    # monotonic relation (Moster is monotonically increasing over the     #
    # relevant range), so linear interpolation with jnp.interp is robust  #
    # and differentiable.  The grid is built once at Python build time    #
    # and embedded in the JAX computation graph as constants.             #
    # ------------------------------------------------------------------ #
    _moster_logmh_grid = np.linspace(
        SMHM_MVIR_MIN_CLIP - 1.0,   # pad slightly for interp safety
        SMHM_MVIR_MAX_CLIP + 1.0,
        4096,
    ).astype(np.float64)
    # Forward Moster: log10(M*) as a function of log10(M_h)
    _moster_r_grid   = 10.0 ** (_moster_logmh_grid - SMHM_LOG10_M1)
    _moster_ratio_grid = (
        2.0 * SMHM_N
        / (_moster_r_grid ** (-SMHM_BETA) + _moster_r_grid ** SMHM_GAMMA)
    )
    _moster_logmstar_grid = _moster_logmh_grid + np.log10(_moster_ratio_grid)
    # Promote to jax arrays.  Note: jnp.interp requires xp to be strictly
    # increasing, which is the case here because M*(M_h) is monotonic.
    _MOSTER_LOGMSTAR_GRID_JAX = jnp.asarray(_moster_logmstar_grid,
                                             dtype=jnp.float64)
    _MOSTER_LOGMH_GRID_JAX    = jnp.asarray(_moster_logmh_grid,
                                             dtype=jnp.float64)

    def _smhm_mu(log10_mstar_i: jnp.ndarray) -> jnp.ndarray:
        """Invert Moster+2013: return log10(M_h) predicted from observed log10(M*).

        Uses linear interpolation of the precomputed forward table.  JAX's
        jnp.interp is differentiable w.r.t. the query, which is what we need
        for HMC gradients.  Clipped to [SMHM_MVIR_MIN_CLIP, SMHM_MVIR_MAX_CLIP]
        for numerical safety on extreme stellar masses.
        """
        log10_mh = jnp.interp(
            log10_mstar_i,
            _MOSTER_LOGMSTAR_GRID_JAX,
            _MOSTER_LOGMH_GRID_JAX,
        )
        return jnp.clip(log10_mh, SMHM_MVIR_MIN_CLIP, SMHM_MVIR_MAX_CLIP)

    def model(vobs: jnp.ndarray, errv: jnp.ndarray, mask: jnp.ndarray):

        # ------------------------------------------------------------------ #
        #  Global ULDM parameters                                             #
        # ------------------------------------------------------------------ #
        log10_mphi = numpyro.sample(
            "log10_mphi",
            dist.Uniform(LOG10_MPHI_MIN, LOG10_MPHI_MAX),
        )

        if sample_alpha:
            alpha = numpyro.sample(
                "alpha",
                dist.Uniform(alpha_min, alpha_max),
            )
        else:
            alpha = jnp.asarray(float(fixed_alpha), dtype=vobs.dtype)
            numpyro.deterministic("alpha", alpha)

        # ------------------------------------------------------------------ #
        #  Per-galaxy halo and stellar parameters                             #
        # ------------------------------------------------------------------ #
        with numpyro.plate("galaxies", n_gal):

            # ---- halo mass: now sampled from a base Uniform then updated ----
            # We still sample log10_Mvir from a Uniform base so HMC can explore
            # freely, and then ADD the prior log-probs as factor terms.
            log10_Mvir = numpyro.sample(
                "log10_Mvir",
                dist.Uniform(LOG10_MVIR_MIN, LOG10_MVIR_MAX),
            )

            # ---- Phase 1: V_flat -> M_halo virial prior ----
            # log10_Mvir ~ Normal(mu_vflat_i, VFLAT_MVIR_PRIOR_SIGMA)
            # soft: allows scatter, but prevents extreme halo mass assignments
            numpyro.factor(
                "vflat_prior",
                dist.Normal(mu_mvir_vflat_jax, VFLAT_MVIR_PRIOR_SIGMA).log_prob(log10_Mvir),
            )

            # ---- halo concentration (unchanged) ----
            log10_c200 = numpyro.sample(
                "log10_c200",
                dist.Normal(mu_log10_c200(log10_Mvir), LOG10_C200_SIGMA),
            )

            # ---- disk stellar mass-to-light ratio ----
            log_Ups_disk = numpyro.sample(
                "log_Ups_disk",
                dist.Normal(LOG_UPS_DISK_MU, LOG_UPS_DISK_SIGMA),
            )

        c200     = 10.0 ** log10_c200
        ups_disk = jnp.exp(log_Ups_disk)

        # ------------------------------------------------------------------ #
        #  Phase 2: SMHM prior                                                #
        # Note: applied OUTSIDE the plate so we can use vmap over the galaxy  #
        # dimension cleanly via a vectorised factor term.                      #
        # ------------------------------------------------------------------ #
        # Stellar mass from sampled Upsilon_disk and pre-computed L_disk
        log10_Mstar = log_Ups_disk + log10_L_disk_jax   # log10(Upsilon * L_disk)

        # SMHM predicted halo mass (vectorised over all galaxies)
        mu_smhm = vmap(_smhm_mu)(log10_Mstar)

        # Soft prior: Normal(mu_smhm_i, smhm_sigma_i) on log10_Mvir
        # smhm_sigma_jax[i] = inf for dwarfs (log10_Mstar < 9.0):
        #   log_prob = -0.5*((Mvir - mu)/inf)^2 - log(sqrt(2*pi)*inf) -> -inf + inf = nan
        # We guard against this by masking out inf-sigma galaxies explicitly.
        # For finite-sigma galaxies: adds a meaningful constraint.
        sigma_finite = jnp.where(jnp.isinf(smhm_sigma_jax),
                                  1e6,          # effectively flat: ~0 contribution
                                  smhm_sigma_jax)
        smhm_logp = dist.Normal(mu_smhm, sigma_finite).log_prob(log10_Mvir)
        # Zero out contribution for inf-sigma (dwarf) galaxies
        smhm_logp = jnp.where(jnp.isinf(smhm_sigma_jax), 0.0, smhm_logp)
        numpyro.factor("smhm_prior", jnp.sum(smhm_logp))

        # ------------------------------------------------------------------ #
        #  Bulge mass-to-light ratios (only for bulge galaxies)               #
        # ------------------------------------------------------------------ #
        if n_bulge > 0:
            with numpyro.plate("bulge_galaxies", n_bulge):
                log_Ups_bul = numpyro.sample(
                    "log_Ups_bul",
                    dist.Normal(LOG_UPS_BULGE_MU, LOG_UPS_BULGE_SIGMA),
                )
            ups_bul = (
                jnp.zeros((n_gal,), dtype=vobs.dtype)
                .at[bulge_idx_jax]
                .set(jnp.exp(log_Ups_bul))
            )
        else:
            log_Ups_bul = jnp.zeros((0,), dtype=vobs.dtype)
            ups_bul     = jnp.zeros((n_gal,), dtype=vobs.dtype)

        # ------------------------------------------------------------------ #
        #  Rotation-curve likelihood                                           #
        # ------------------------------------------------------------------ #
        v_model = forward_fn(log10_mphi, alpha, log10_Mvir, c200, ups_disk, ups_bul)
        sigma   = jnp.maximum(errv, 1e-6)
        logp    = dist.Normal(v_model, sigma).log_prob(vobs)
        numpyro.factor("obs_logp", jnp.sum(jnp.where(mask, logp, 0.0)))

        # ------------------------------------------------------------------ #
        #  Deterministic output quantities                                     #
        # ------------------------------------------------------------------ #
        numpyro.deterministic("c200",         c200)
        numpyro.deterministic("Upsilon_disk", ups_disk)
        numpyro.deterministic("log10_Mstar",  log10_Mstar)   # NEW: useful for diagnostics
        numpyro.deterministic("mu_smhm",      mu_smhm)       # NEW: useful for diagnostics
        if n_bulge > 0:
            numpyro.deterministic("Upsilon_bul", jnp.exp(log_Ups_bul))

    return model


# ===========================================================================
# Subset selection helpers
# ===========================================================================

def _pick_subset(sparc: dict[str, Any], run_mode: str) -> dict[str, Any]:
    if run_mode == "pilot":
        return {n: sparc[n] for n in PILOT_GALAXIES if n in sparc}
    if run_mode == "pilot20":
        names = sorted(sparc)[:20]
        return {n: sparc[n] for n in names}
    return sparc


def _apply_exclusions(sparc: dict[str, Any], exclude_names: Iterable[str] | None) -> dict[str, Any]:
    excluded = normalise_name_set(list(exclude_names or []))
    if not excluded:
        return sparc
    return {name: g for name, g in sparc.items() if name not in excluded}


# ===========================================================================
# Metadata helper
# ===========================================================================

def _metadata_dict(
    batch: dict[str, Any],
    n_bulge: int,
    cfg: SamplerConfig,
    chain_method: str,
    elapsed_s: float,
    mcmc: "MCMC",
    *,
    alpha_min: float,
    alpha_max: float,
    fixed_alpha: float | None,
    excluded_names: list[str],
) -> dict[str, Any]:
    extra      = mcmc.get_extra_fields()
    divergences = int(np.asarray(extra.get("diverging", np.array([]))).sum()) if extra else 0
    sample_alpha = (fixed_alpha is None)
    return {
        "n_gal":          int(batch["n_gal"]),
        "n_bulge":        int(n_bulge),
        "dimension":      int(total_dimension(int(batch["n_gal"]), int(n_bulge), sample_alpha)),
        "n_warmup":       int(cfg.n_warmup),
        "n_samples":      int(cfg.n_samples),
        "n_chains":       int(cfg.n_chains),
        "chain_method":   chain_method,
        "target_accept":  float(cfg.target_accept),
        "max_tree_depth": int(cfg.max_tree_depth),
        "wall_time_s":    float(elapsed_s),
        "divergences":    divergences,
        "alpha_min":      float(alpha_min),
        "alpha_max":      float(alpha_max),
        "fixed_alpha":    None if fixed_alpha is None else float(fixed_alpha),
        "excluded_names": excluded_names,
        "names":          list(batch["names"]),
        "phase1_active":  True,
        "phase2_active":  True,
    }


# ===========================================================================
# Main inference runner
# ===========================================================================

def run_inference(
    batch:          dict[str, Any],
    sparc_dict:     dict[str, Any],
    cfg:            SamplerConfig,
    run_label:      str,
    output_dir:     str,
    *,
    alpha_max_override: float | None = None,
    fixed_alpha:        float | None = None,
    excluded_names:     list[str]    | None = None,
):
    if not (JAX_AVAILABLE and NUMPYRO_AVAILABLE):
        raise RuntimeError("JAX and NumPyro are required for inference.")

    alpha_min = float(ALPHA_MIN)
    alpha_max = float(alpha_max_override if alpha_max_override is not None else ALPHA_MAX)
    if fixed_alpha is not None and not (alpha_min <= fixed_alpha <= max(alpha_max, fixed_alpha)):
        print("WARNING: fixed_alpha lies outside prior bounds; proceeding anyway (sensitivity run).")

    n_gal  = int(batch["n_gal"])
    names  = list(batch["names"])
    sample_alpha = (fixed_alpha is None)

    has_bulge = np.asarray([bool(sparc_dict[n]["has_bulge"]) for n in names], dtype=bool)
    bulge_idx = np.flatnonzero(has_bulge)
    n_bulge   = int(bulge_idx.size)

    # ---- Phase 1: pre-compute V_flat prior means ----
    vflat_arr           = batch["vflat"].astype(np.float64)
    mu_log10_mvir_vflat = _vflat_to_log10_mvir_np(vflat_arr)

    # ---- Phase 2: pre-compute SMHM scatter ----
    log10_L_disk_arr = batch["log10_L_disk"].astype(np.float64)
    smhm_sigma_arr   = _smhm_sigma_array_np(log10_L_disk_arr, LOG_UPS_DISK_MU)

    # ---- chain count (method decided below, after the chain-health promotion) ----
    available_devices = int(jax.local_device_count())
    requested_chains  = int(cfg.n_chains)

    print("\n" + "=" * 72)
    print(f"ULDM-SPARC HIERARCHICAL INFERENCE — {run_label.upper()} (Phase 1+2)")
    print("=" * 72)
    print(f"  Galaxies            : {n_gal}")
    print(f"  Bulge galaxies      : {n_bulge}")
    print(f"  Sampled dimension   : {total_dimension(n_gal, n_bulge, sample_alpha)}")
    print(f"  Warmup / samples    : {cfg.n_warmup} / {cfg.n_samples}")
    print(f"  Requested chains    : {requested_chains}  (available devices: {available_devices})")
    print(f"  Target accept       : {cfg.target_accept}")
    print(f"  Max tree depth      : {cfg.max_tree_depth}")
    if fixed_alpha is None:
        print(f"  Alpha prior         : Uniform({alpha_min}, {alpha_max})")
    else:
        print(f"  Fixed alpha         : {fixed_alpha}  (sensitivity run)")
    print(f"  Phase 1 (vflat)     : sigma = {VFLAT_MVIR_PRIOR_SIGMA} dex")
    print(f"  Phase 2 (SMHM)      : sigma = {SMHM_SIGMA_HI}/{SMHM_SIGMA_MID}/inf dex "
          f"(HI/MID mass; dwarfs log10_Mstar<{SMHM_MSTAR_MIN_THR:.1f} disabled)")
    if excluded_names:
        print(f"  Excluded galaxies   : {excluded_names}")
    print(f"  V_flat range        : {vflat_arr.min():.1f} – {vflat_arr.max():.1f} km/s")
    print(f"  Mvir prior range    : {mu_log10_mvir_vflat.min():.2f} – {mu_log10_mvir_vflat.max():.2f} dex")
    print(f"  Output dir          : {output_dir}")

    vobs = jnp.array(batch["vobs"], dtype=jnp.float64)
    errv = jnp.array(batch["errv"], dtype=jnp.float64)
    mask = jnp.array(batch["mask"], dtype=jnp.bool_)

    # ---- build and warm-up forward model ----
    print("\n  Building JIT-compiled forward model ...", end=" ", flush=True)
    t0          = time.time()
    forward_fn  = build_jax_forward_model(batch)
    warm_vmod   = forward_fn(
        jnp.array(-22.0),
        jnp.array(1.0 / 3.0 if fixed_alpha is None else fixed_alpha),
        jnp.ones((n_gal,), dtype=jnp.float64) * 11.0,
        jnp.ones((n_gal,), dtype=jnp.float64) * 10.0,
        jnp.ones((n_gal,), dtype=jnp.float64) * 0.5,
        jnp.zeros((n_gal,), dtype=jnp.float64),
    )
    jax.block_until_ready(warm_vmod)
    print(f"done ({time.time() - t0:.1f}s)")

    # ---- build model ----
    model = make_uldm_model(
        forward_fn,
        n_gal,
        bulge_idx,
        mu_log10_mvir_vflat = mu_log10_mvir_vflat,
        smhm_sigma          = smhm_sigma_arr,
        log10_L_disk        = log10_L_disk_arr,
        alpha_min           = alpha_min,
        alpha_max           = alpha_max,
        fixed_alpha         = fixed_alpha,
    )

    # ---- NUTS sampler ----
    # CHAIN-HEALTH IMPROVEMENTS (applied after observing chain-freezing in pilot20
    # fixed-alpha runs where one of two chains collapsed step-size to ~1e-7 or
    # hugged a prior boundary):
    #   1. init_strategy=init_to_median  — start chains at prior medians rather than
    #      the default init_to_uniform, which can drop a chain into a pathological
    #      region where NUTS dual-averaging collapses step size to near-zero.
    #   2. At least 4 chains are requested by default so that individual chain
    #      collapses can be diagnosed and excluded without losing the run. The CLI
    #      can still request fewer via cfg.n_chains.
    kernel = NUTS(
        model,
        target_accept_prob = float(cfg.target_accept),
        max_tree_depth     = int(cfg.max_tree_depth),
        init_strategy      = init_to_median(num_samples=50),
        # Dense mass matrix for the two global ULDM params: helps HMC navigate
        # the alpha-mphi correlation that the priors partially resolve but do
        # not eliminate entirely.
        # NumPyro requires a list here (not None). When alpha is fixed there is
        # only one global ULDM param (log10_mphi), so no 2x2 dense block is
        # needed — use [] to fall back to the diagonal mass matrix.
        dense_mass = [("log10_mphi", "alpha")] if sample_alpha else [],
    )
    # ---- chain count + method (decided here, after init_strategy is configured) ----
    # Policy:
    #   * On multi-GPU (available_devices >= 2): use exactly `available_devices` chains
    #     in PARALLEL (pmap, one chain per GPU). Maximizes wall-time benefit.
    #   * On single-GPU or CPU: promote the default 2-chain request to 4 SEQUENTIAL
    #     chains for chain-collapse robustness (see init_to_median fix).
    #   * If the user explicitly requested >= 4 chains, honour that and use parallel
    #     up to the number of available devices, otherwise sequential.
    if available_devices >= 2 and requested_chains == 2:
        # User asked for the 2-chain default; use 1-per-GPU parallel instead
        requested_chains = available_devices
        chain_method = "parallel"
        print(f"  [chain-health] using {requested_chains} parallel chains "
              f"(1 per GPU) across {available_devices} GPUs")
    elif available_devices == 1 and requested_chains == 2:
        # Single device: promote to 4 sequential chains for robustness
        requested_chains = 4
        chain_method = "sequential"
        print(f"  [chain-health] promoted n_chains 2 -> 4 (sequential) for robustness")
    else:
        # User explicitly set n_chains; honour it.
        chain_method = "parallel" if available_devices >= requested_chains else "sequential"
    print(f"  Chains              : {requested_chains}  ({chain_method})")
    mcmc = MCMC(
        kernel,
        num_warmup   = int(cfg.n_warmup),
        num_samples  = int(cfg.n_samples),
        num_chains   = requested_chains,
        chain_method = chain_method,
        progress_bar = True,
    )

    print("\n  Starting NUTS sampler ...")
    print("  " + "─" * 60)
    t_start = time.time()
    mcmc.run(random.PRNGKey(42), vobs, errv, mask)
    elapsed = time.time() - t_start
    print("  " + "─" * 60)
    print(f"  Sampling complete.  Wall time: {elapsed / 60.0:.2f} min")

    # ---- save ----
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    flat_samples    = mcmc.get_samples(group_by_chain=False)
    grouped_samples = mcmc.get_samples(group_by_chain=True)

    out_stem = f"samples_{run_label}_phase12"
    if fixed_alpha is not None:
        out_stem += f"_fixedalpha_{str(fixed_alpha).replace('.', 'p')}"
    elif alpha_max_override is not None:
        out_stem += f"_amax_{str(alpha_max).replace('.', 'p')}"
    if excluded_names:
        out_stem += "_excluded"

    np.savez(
        os.path.join(output_dir, f"{out_stem}.npz"),
        **{k: np.asarray(v) for k, v in flat_samples.items()},
        **{f"grouped__{k}": np.asarray(v) for k, v in grouped_samples.items()},
        galaxy_names          = np.asarray(names),
        mu_log10_mvir_vflat   = mu_log10_mvir_vflat,
        smhm_sigma            = smhm_sigma_arr,
        log10_L_disk          = log10_L_disk_arr,
        vflat                 = vflat_arr,
    )

    metadata = _metadata_dict(
        batch, n_bulge, cfg, chain_method, elapsed, mcmc,
        alpha_min=alpha_min, alpha_max=alpha_max,
        fixed_alpha=fixed_alpha, excluded_names=list(excluded_names or []),
    )
    Path(output_dir, f"run_metadata_{run_label}_phase12.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    return mcmc, flat_samples, metadata


# ===========================================================================
# Diagnostics
# ===========================================================================

def print_diagnostics(mcmc: "MCMC"):
    print("\n" + "=" * 72)
    print("CONVERGENCE DIAGNOSTICS")
    print("=" * 72)
    extra       = mcmc.get_extra_fields()
    divergences = int(np.asarray(extra.get("diverging", np.array([]))).sum()) if extra else 0
    print(f"\nNumber of divergences: {divergences}")

    if ARVIZ_AVAILABLE:
        idata          = az.from_numpyro(mcmc)
        global_summary = az.summary(idata, var_names=["log10_mphi", "alpha"],
                                    round_to=4, kind="all")
        print("\nGlobal-parameter diagnostics:")
        print(global_summary.to_string())
    else:
        samples = mcmc.get_samples()
        for key in ["log10_mphi", "alpha"]:
            if key in samples:
                x = np.asarray(samples[key]).reshape(-1)
                print(f"  {key}: mean={x.mean():.4f}, std={x.std():.4f}")

    if divergences > 0:
        print("\nWARNING: divergences detected. Treat this run with caution.")
    else:
        print("\nNo divergences.  Check r_hat and ESS to assess convergence.")


# ===========================================================================
# Test mode
# ===========================================================================

def run_test(table1_path: str, rotmod_dir: str, exclude_names: list[str] | None = None):
    from data_loader import get_batch_arrays, load_sparc

    sparc  = load_sparc(table1_path, rotmod_dir, verbose=False, exclude_names=exclude_names)
    subset = _pick_subset(sparc, "pilot")
    batch  = get_batch_arrays(subset)
    names  = list(batch["names"])

    bulge_idx = np.flatnonzero(np.asarray(
        [bool(subset[n]["has_bulge"]) for n in names], dtype=bool
    ))
    n_gal, n_bulge = int(batch["n_gal"]), int(bulge_idx.size)

    # Phase 1+2 arrays
    vflat_arr           = batch["vflat"].astype(np.float64)
    log10_L_disk_arr    = batch["log10_L_disk"].astype(np.float64)
    mu_log10_mvir_vflat = _vflat_to_log10_mvir_np(vflat_arr)
    smhm_sigma_arr      = _smhm_sigma_array_np(log10_L_disk_arr, LOG_UPS_DISK_MU)

    print(f"Pilot subset: n_gal={n_gal}, n_bulge={n_bulge}, "
          f"dim={total_dimension(n_gal, n_bulge)}")
    print(f"V_flat   : {vflat_arr.min():.1f} – {vflat_arr.max():.1f} km/s")
    print(f"log10_L  : {log10_L_disk_arr.min():.2f} – {log10_L_disk_arr.max():.2f}")
    print(f"Mvir(vflat): {mu_log10_mvir_vflat.min():.2f} – {mu_log10_mvir_vflat.max():.2f}")
    print(f"SMHM sigma : {smhm_sigma_arr.min():.2f} – {smhm_sigma_arr.max():.2f}")

    forward_fn = build_jax_forward_model(batch)
    vmod = forward_fn(
        jnp.array(-22.0), jnp.array(1.0 / 3.0),
        jnp.ones((n_gal,), dtype=jnp.float64) * 11.0,
        jnp.ones((n_gal,), dtype=jnp.float64) * 10.0,
        jnp.ones((n_gal,), dtype=jnp.float64) * 0.5,
        jnp.zeros((n_gal,), dtype=jnp.float64),
    )
    jax.block_until_ready(vmod)
    print(f"Forward model OK: shape={tuple(vmod.shape)}, "
          f"finite={bool(np.isfinite(np.asarray(vmod)).all())}")

    if NUMPYRO_AVAILABLE:
        model = make_uldm_model(
            forward_fn, n_gal, bulge_idx,
            mu_log10_mvir_vflat = mu_log10_mvir_vflat,
            smhm_sigma          = smhm_sigma_arr,
            log10_L_disk        = log10_L_disk_arr,
            alpha_min=ALPHA_MIN, alpha_max=ALPHA_MAX,
        )
        pp = Predictive(model, num_samples=4)
        pp_samples = pp(
            random.PRNGKey(0),
            jnp.array(batch["vobs"], dtype=jnp.float64),
            jnp.array(batch["errv"], dtype=jnp.float64),
            jnp.array(batch["mask"], dtype=jnp.bool_),
        )
        keys = sorted(k for k in pp_samples if not k.startswith("obs_"))
        print(f"Prior-predictive OK: sites={keys}")

    print("\nTest mode complete.  Phase 1+2 priors are active.")


# ===========================================================================
# CLI entry point
# ===========================================================================

def main():
    parser = argparse.ArgumentParser(
        description="ULDM-SPARC Step 4 — Phase 1+2 hierarchical model"
    )
    parser.add_argument("--test",   action="store_true")
    parser.add_argument("--run",    choices=sorted(SAMPLER_CONFIGS.keys()))
    parser.add_argument("--galaxy_txt",  default="galaxy sample profile.txt")
    parser.add_argument("--rotmod_dir",  default="Rotmod_LTG")
    parser.add_argument("--output_dir",  default="Results")
    parser.add_argument("--exclude_names",     nargs="*", default=[])
    parser.add_argument("--alpha_max_override", type=float, default=None)
    parser.add_argument("--fixed_alpha",        type=float, default=None)
    args = parser.parse_args()

    if args.test:
        run_test(args.galaxy_txt, args.rotmod_dir, exclude_names=args.exclude_names)
        return

    if args.run is None:
        parser.print_help()
        return

    from data_loader import get_batch_arrays, load_sparc

    manifest_path = sample_manifest_filename(args.output_dir)
    print("Loading SPARC data ...", end=" ", flush=True)
    sparc = load_sparc(
        args.galaxy_txt, args.rotmod_dir,
        verbose=False, manifest_path=manifest_path,
        exclude_names=args.exclude_names,
    )
    sparc_run = _pick_subset(sparc, args.run)
    print(f"done ({len(sparc_run)} galaxies for '{args.run}').")

    batch = get_batch_arrays(sparc_run)
    cfg   = SAMPLER_CONFIGS[args.run]

    mcmc, _, metadata = run_inference(
        batch, sparc_run, cfg, args.run, args.output_dir,
        alpha_max_override = args.alpha_max_override,
        fixed_alpha        = args.fixed_alpha,
        excluded_names     = args.exclude_names,
    )
    print_diagnostics(mcmc)

    if metadata["divergences"] > 0 and args.run == "full":
        print("\nRecommendation: run pilot/pilot20 first to stabilise before re-running full.")


if __name__ == "__main__":
    main()
