"""Parallel Tempering (Replica Exchange Monte Carlo) sampler for ULDM-SPARC.

Purpose
-------
The free-alpha hierarchical posterior p(alpha, log10_mphi | data) is bimodal:
  Mode A: alpha ~ 1.5, log10_mphi ~ -23     (mass-dependent soliton)
  Mode B: alpha ~ 1.1, log10_mphi ~ -24.9   (near-mass-independent soliton)

Standard NUTS/HMC chains get stuck in one mode because the two modes are
separated by a deep likelihood barrier that gradient-based samplers cannot
cross. Parallel tempering runs K replicas at different "temperatures" T_k,

    p_k(theta) propto p(theta | data)^beta_k ,     beta_0 = 1, beta_{K-1} << 1

Hot replicas (beta << 1) flatten the posterior enough that the two modes
merge and a chain can move freely between them; adjacent replicas swap
states periodically via a Metropolis-Hastings accept/reject step. The
beta=1 chain ends up visiting both modes with the correct posterior weights.

Implementation design (verified 2026-04 against TFP docs and NumPyro source)
-----------------------------------------------------------------------------
The TFP ReplicaExchangeMC kernel imposes three non-negotiable shape
requirements, each one a potential source of silent failure:

1. **State as a single flat tensor.** The canonical example and NumPyro's
   own `contrib.tfp.mcmc.TFPKernel` wrapper both flatten the parameter
   pytree to a single vector via `jax.flatten_util.ravel_pytree`. We pass
   an initial `(D,)` vector to `sample_chain`; REMC broadcasts this to
   `(n_temps, D)` internally.

2. **Batch-safe `target_log_prob_fn`.** REMC calls the log-prob with a
   batched state of shape `(n_temps, D)` and expects `(n_temps,)` back.
   Our raw NumPyro-derived log-prob only accepts unbatched input, so we
   wrap it with `jax.vmap` to map along the leading replica axis.

3. **Inner kernel `step_size` of shape `[n_temps, 1]`.** A scalar step
   size triggers internal broadcasting errors inside
   `SimpleStepSizeAdaptation.bootstrap_results`. Canonical rule of thumb
   (from the TFP bimodal example): `step = base / sqrt(beta)`, reshaped
   to `[n_temps, 1]`.

This pattern was verified against:
  * TFP canonical bimodal example (MixtureSameFamily with ReplicaExchangeMC)
    https://www.tensorflow.org/probability/api_docs/python/tfp/substrates/jax/mcmc/ReplicaExchangeMC
  * NumPyro contrib source
    https://num.pyro.ai/en/stable/_modules/numpyro/contrib/tfp/mcmc.html

The forward model, priors, and NumPyro model (`numpyro_model_final.py`) are
UNCHANGED — REMC handles the replica axis entirely inside the PT kernel, so
our model only ever sees a single parameter dict.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

try:
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from jax import random
    from jax.flatten_util import ravel_pytree
    JAX_OK = True
except ImportError:
    JAX_OK = False

try:
    import tensorflow_probability.substrates.jax as tfp
    TFP_OK = True
except ImportError:
    TFP_OK = False

try:
    import numpyro
    from numpyro.infer.util import initialize_model
    NUMPYRO_OK = True
except ImportError:
    NUMPYRO_OK = False

try:
    import arviz as az
    ARVIZ_OK = True
except ImportError:
    ARVIZ_OK = False

from model_spec import (
    ALPHA_MIN, ALPHA_MAX,
    LOG10_MPHI_MIN, LOG10_MPHI_MAX,
    LOG10_MVIR_MIN, LOG10_MVIR_MAX,
    LOG10_C200_SIGMA,
    LOG_UPS_DISK_MU, LOG_UPS_DISK_SIGMA,
    LOG_UPS_BULGE_MU, LOG_UPS_BULGE_SIGMA,
    SAMPLER_CONFIGS,
    normalise_name_set,
    sample_manifest_filename,
)


# ---------------------------------------------------------------------------
# Temperature ladder
# ---------------------------------------------------------------------------

def build_temperature_ladder(n_temps: int = 8, beta_min: float = 0.01) -> np.ndarray:
    """Geometric inverse-temperature ladder from 1.0 down to `beta_min`.

    Geometric spacing is the standard rule of thumb; it gives roughly uniform
    swap acceptance rates across adjacent replicas for smooth posteriors.
    For our ~100-nat mode barrier, 8 replicas with beta_min=0.01 (T=100)
    leaves a residual barrier of ~1 nat at the hottest replica — easily
    crossable by HMC.
    """
    return np.geomspace(1.0, beta_min, n_temps, dtype=np.float64)


# ---------------------------------------------------------------------------
# Log-density extractor (scalar-input, paired with jax.vmap for batching)
# ---------------------------------------------------------------------------

def build_logdensity_from_numpyro(
    model_fn,
    model_args: tuple,
) -> tuple:
    """Extract a flat-vector log-density from a NumPyro model.

    Returns
    -------
    flat_init       : (D,) array, a valid unconstrained starting point
    logdensity_fn   : callable(flat: (D,)) -> scalar  (unbatched)
    unravel_fn      : callable(flat: (D,)) -> dict    (for post-processing)
    constrain_fn    : callable(dict_unconstrained) -> dict_constrained
    """
    rng_key = random.PRNGKey(0)

    # ParamInfo namedtuple .z is the dict of unconstrained latent sites.
    # DO NOT ravel the whole namedtuple — its .potential_energy scalar and
    # .z_grad dict would corrupt the flat shape (causing D=2*true_D+1).
    init_info, potential_fn, constrain_fn, _ = initialize_model(
        rng_key, model_fn, model_args=model_args, dynamic_args=False,
    )
    init_dict = dict(init_info.z)

    flat_init, unravel_fn = ravel_pytree(init_dict)

    def logdensity_fn(flat: jnp.ndarray) -> jnp.ndarray:
        """Scalar log-density at an unbatched unconstrained point."""
        return -potential_fn(unravel_fn(flat))

    return flat_init, logdensity_fn, unravel_fn, constrain_fn


# ---------------------------------------------------------------------------
# Parallel Tempering runner
# ---------------------------------------------------------------------------

def run_parallel_tempering(
    batch: dict[str, Any],
    sparc_dict: dict[str, Any],
    run_label: str,
    output_dir: str,
    *,
    n_temps: int = 8,
    beta_min: float = 0.01,
    n_warmup: int = 500,
    n_samples: int = 1000,
    base_step_size: float = 0.01,
    n_leapfrog: int = 10,
    alpha_max_override: float | None = None,
    fixed_alpha: float | None = None,
    excluded_names: list[str] | None = None,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Sample the ULDM hierarchical posterior with Parallel Tempering.

    Returns (metadata_dict, named_samples_dict).
    """
    if not (JAX_OK and TFP_OK and NUMPYRO_OK):
        missing = []
        if not JAX_OK: missing.append("jax")
        if not TFP_OK: missing.append("tensorflow-probability")
        if not NUMPYRO_OK: missing.append("numpyro")
        raise RuntimeError(f"Missing required packages: {missing}")

    # Late import to avoid circular dependency at module load time
    from numpyro_model_final import (
        build_jax_forward_model, make_uldm_model,
        _vflat_to_log10_mvir_np, _smhm_sigma_array_np,
    )

    # ---- Resolve alpha prior bounds ----
    alpha_min = float(ALPHA_MIN)
    alpha_max = float(alpha_max_override if alpha_max_override is not None
                     else ALPHA_MAX)

    n_gal   = int(batch["n_gal"])
    names   = list(batch["names"])
    has_bulge = np.array([bool(sparc_dict[n]["has_bulge"]) for n in names])
    bulge_idx = np.flatnonzero(has_bulge)
    n_bulge   = int(bulge_idx.size)

    # ---- Phase 1 + Phase 2 pre-computed prior arrays ----
    vflat_arr           = batch["vflat"].astype(np.float64)
    log10_L_disk_arr    = batch["log10_L_disk"].astype(np.float64)
    mu_log10_mvir_vflat = _vflat_to_log10_mvir_np(vflat_arr)
    smhm_sigma_arr      = _smhm_sigma_array_np(log10_L_disk_arr, LOG_UPS_DISK_MU)

    # ---- Build the forward model (JIT-compile via a warmup call) ----
    print("  Building JIT-compiled forward model ...", end=" ", flush=True)
    t0 = time.time()
    forward_fn = build_jax_forward_model(batch)
    _ = jax.block_until_ready(forward_fn(
        jnp.array(-22.0), jnp.array(1.0 / 3.0),
        jnp.ones(n_gal) * 11.0, jnp.ones(n_gal) * 10.0,
        jnp.ones(n_gal) * 0.5, jnp.zeros(n_gal),
    ))
    print(f"done ({time.time() - t0:.1f}s)")

    # ---- Build the NumPyro model ----
    model = make_uldm_model(
        forward_fn, n_gal, bulge_idx,
        mu_log10_mvir_vflat = mu_log10_mvir_vflat,
        smhm_sigma          = smhm_sigma_arr,
        log10_L_disk        = log10_L_disk_arr,
        alpha_min           = alpha_min,
        alpha_max           = alpha_max,
        fixed_alpha         = fixed_alpha,
    )

    vobs = jnp.array(batch["vobs"], dtype=jnp.float64)
    errv = jnp.array(batch["errv"], dtype=jnp.float64)
    mask = jnp.array(batch["mask"], dtype=jnp.bool_)
    model_args = (vobs, errv, mask)

    # ---- Extract flat log-density ----
    print("  Extracting log-density function from NumPyro model ...",
          end=" ", flush=True)
    flat_init, logp_scalar, unravel_fn, constrain_fn = \
        build_logdensity_from_numpyro(model, model_args)
    D = int(flat_init.size)
    print(f"done (D={D})")

    # ---- Temperature ladder ----
    betas = build_temperature_ladder(n_temps, beta_min)
    print(f"\n  Temperature ladder ({n_temps} replicas):")
    for i, b in enumerate(betas):
        tag = "  <- TARGET (beta=1)" if i == 0 else ""
        print(f"    Replica {i}: beta={b:.4f}  T={1/b:7.1f}{tag}")

    # ---- Step sizes: shape [n_temps, 1] is REQUIRED by TFP ----
    # Rule of thumb from TFP canonical example: step = base / sqrt(beta).
    # Hotter replicas need larger steps to explore their flatter posterior.
    betas_jax  = jnp.asarray(betas, dtype=jnp.float64)
    step_sizes = (base_step_size / jnp.sqrt(betas_jax))[:, None]   # [K, 1]
    print(f"\n  Step sizes ([n_temps,1] for TFP broadcast): "
          f"{np.asarray(step_sizes[:, 0]).round(4)}")
    print(f"  Leapfrog steps: {n_leapfrog}")
    print(f"  Warmup: {n_warmup}  |  Samples: {n_samples}")

    # ---- Batch-safe log-prob (TFP passes [n_temps, D], expects [n_temps]) ----
    logp_batched = jax.vmap(logp_scalar)

    # ---- Inner HMC kernel factory (one kernel per replica) ----
    def make_kernel_fn(target_log_prob_fn):
        return tfp.mcmc.HamiltonianMonteCarlo(
            target_log_prob_fn=target_log_prob_fn,
            step_size=step_sizes,          # shape [n_temps, 1]
            num_leapfrog_steps=int(n_leapfrog),
        )

    # ---- ReplicaExchangeMC (no SimpleStepSizeAdaptation wrapper) ----
    # SimpleStepSizeAdaptation assumes an HMC-direct kernel result structure
    # and cannot traverse into REMC's nested `inner_results` to find step_size.
    # (See: TFPInternalError "ReplicaExchangeMCKernelResults has no step_size"
    #  — a known incompatibility. The canonical TFP bimodal example avoids
    #  adaptation entirely and relies on fixed geometric step sizes.)
    #
    # Instead, we use the rule `step_k = base / sqrt(beta_k)` which gives
    # sensible per-replica step sizes for Normal-ish posteriors. If swap
    # acceptance rates come out <0.15 or >0.70, tune `base_step_size`.
    remc = tfp.mcmc.ReplicaExchangeMC(
        target_log_prob_fn   = logp_batched,
        inverse_temperatures = betas_jax,
        make_kernel_fn       = make_kernel_fn,
    )

    # ---- sample_chain compiled once ----
    @jax.jit
    def run_chain(rng_key, initial_state):
        return tfp.mcmc.sample_chain(
            num_results       = int(n_samples),
            current_state     = initial_state,
            kernel            = remc,
            num_burnin_steps  = int(n_warmup),
            trace_fn          = lambda _, pkr: pkr,
            seed              = rng_key,        # TFP-on-JAX requires PRNGKey
        )

    print("\n  Starting Parallel Tempering sampler ...")
    print("  " + "─" * 60)

    rng_key = random.PRNGKey(42)
    # Pass a SINGLE flat vector; REMC broadcasts to [n_temps, D] internally.
    initial_state = flat_init

    t_start = time.time()
    samples_flat, trace = run_chain(rng_key, initial_state)
    jax.block_until_ready(samples_flat)
    elapsed = time.time() - t_start

    print("  " + "─" * 60)
    print(f"  PT sampling complete. Wall time: {elapsed/60.:.2f} min")

    # ---- Reconstruct named samples from flat array ----
    # samples_flat has shape (n_samples, D) — samples from the beta=1 chain.
    samples_np = np.asarray(samples_flat)
    if samples_np.ndim != 2 or samples_np.shape[1] != D:
        raise RuntimeError(
            f"Unexpected samples shape from REMC: {samples_np.shape}; "
            f"expected ({n_samples}, {D})."
        )
    named_samples = _unravel_to_named(samples_np, unravel_fn)

    # ---- Swap acceptance diagnostics ----
    swap_info = _extract_swap_rates(trace, n_temps)

    # ---- Global-parameter summary ----
    diagnostics: dict[str, dict[str, float]] = {}
    for key in ("log10_mphi", "alpha"):
        if key in named_samples:
            x = named_samples[key].reshape(-1)
            diagnostics[key] = {
                "mean":      float(x.mean()),
                "std":       float(x.std()),
                "hdi_3":     float(np.percentile(x, 3)),
                "hdi_97":    float(np.percentile(x, 97)),
                "n_samples": int(x.size),
            }

    # ---- Mode identification ----
    mode_info = _classify_modes(named_samples)

    # ---- Save results ----
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    out_stem = f"samples_{run_label}_pt"
    if fixed_alpha is not None:
        out_stem += f"_fixedalpha_{str(fixed_alpha).replace('.','p')}"
    if excluded_names:
        out_stem += "_excluded"

    save_dict: dict[str, np.ndarray] = dict(named_samples)
    save_dict["galaxy_names"]         = np.asarray(names)
    save_dict["inverse_temperatures"] = np.asarray(betas)
    save_dict["vflat"]                = vflat_arr
    save_dict["mu_log10_mvir_vflat"]  = mu_log10_mvir_vflat
    save_dict["smhm_sigma"]           = smhm_sigma_arr
    save_dict["log10_L_disk"]         = log10_L_disk_arr
    np.savez(os.path.join(output_dir, f"{out_stem}.npz"), **save_dict)

    metadata: dict[str, Any] = {
        "sampler":          "parallel_tempering",
        "n_gal":            n_gal,
        "n_bulge":          n_bulge,
        "dimension":        D,
        "n_temps":          int(n_temps),
        "beta_min":         float(beta_min),
        "betas":            [float(b) for b in betas],
        "n_warmup":         int(n_warmup),
        "n_samples":        int(n_samples),
        "base_step_size":   float(base_step_size),
        "n_leapfrog":       int(n_leapfrog),
        "wall_time_s":      float(elapsed),
        "alpha_min":        alpha_min,
        "alpha_max":        alpha_max,
        "fixed_alpha":      None if fixed_alpha is None else float(fixed_alpha),
        "excluded_names":   list(excluded_names or []),
        "names":            names,
        "diagnostics":      diagnostics,
        "mode_info":        mode_info,
        "swap_info":        swap_info,
        "phase1_active":    True,
        "phase2_active":    True,
        "claim_enabled":    "free_alpha_data_driven_constraint",
    }
    Path(output_dir, f"run_metadata_{run_label}_pt.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8",
    )

    _print_summary(diagnostics, swap_info, mode_info)

    return metadata, named_samples


# ---------------------------------------------------------------------------
# Post-processing helpers
# ---------------------------------------------------------------------------

def _unravel_to_named(
    samples_flat: np.ndarray,
    unravel_fn,
) -> dict[str, np.ndarray]:
    """Turn a (n_samples, D) flat array into a dict of per-site arrays.

    We vmap `unravel_fn` over the sample axis. `ravel_pytree`'s unravel
    function is pure and pytree-safe under vmap.
    """
    unravel_batched = jax.vmap(unravel_fn)
    stacked = unravel_batched(jnp.asarray(samples_flat))
    return {k: np.asarray(v) for k, v in stacked.items()}


def _extract_swap_rates(trace, n_temps: int) -> dict[str, float]:
    """Extract adjacent-swap acceptance rates from the TFP trace, best-effort.

    With no SimpleStepSizeAdaptation wrapper, `trace` is the
    ReplicaExchangeMCKernelResults directly, which exposes
    `is_swap_accepted_adjacent` of shape [n_iter, n_temps - 1].
    """
    info: dict[str, float] = {}
    try:
        inner = trace
        # If some other wrapper ever gets re-introduced, descend one level.
        if hasattr(inner, "inner_results") and not hasattr(inner, "is_swap_accepted_adjacent"):
            inner = inner.inner_results
        if hasattr(inner, "is_swap_accepted_adjacent"):
            swaps = np.asarray(inner.is_swap_accepted_adjacent)
            for i in range(n_temps - 1):
                info[f"swap_{i}_{i+1}"] = float(swaps[..., i].mean())
        else:
            info["_extract_error"] = (
                f"no is_swap_accepted_adjacent on {type(inner).__name__}"
            )
    except Exception as e:
        info["_extract_error"] = f"{type(e).__name__}: {e}"
    return info


def _classify_modes(named: dict[str, np.ndarray]) -> dict[str, float]:
    """Classify draws into Mode A (alpha>0.5) vs Mode B (alpha<=0.5)."""
    info: dict[str, float] = {}
    if "alpha" not in named:
        return info
    a = named["alpha"].reshape(-1)
    mA = float((a > 0.5).mean())
    mB = float((a <= 0.5).mean())
    info["mode_A_fraction"] = mA
    info["mode_B_fraction"] = mB
    if mA > 0 and mB > 0:
        info["log_bayes_factor_A_over_B"] = float(np.log(mA / mB))
    return info


def _print_summary(
    diagnostics: dict[str, dict[str, float]],
    swap_info:   dict[str, float],
    mode_info:   dict[str, float],
) -> None:
    print("\n  GLOBAL PARAMETER SUMMARY (beta=1 chain):")
    for key, d in diagnostics.items():
        print(f"    {key}: mean={d['mean']:+.4f}  sd={d['std']:.4f}  "
              f"HDI=[{d['hdi_3']:+.3f}, {d['hdi_97']:+.3f}]")

    if "mode_A_fraction" in mode_info:
        mA = mode_info["mode_A_fraction"] * 100
        mB = mode_info["mode_B_fraction"] * 100
        print(f"\n  MODE WEIGHTS:")
        print(f"    Mode A (alpha > 0.5): {mA:.1f}%")
        print(f"    Mode B (alpha <= 0.5): {mB:.1f}%")
        if "log_bayes_factor_A_over_B" in mode_info:
            lbf = mode_info["log_bayes_factor_A_over_B"]
            which = "A" if lbf > 0 else "B"
            print(f"    ln(Bayes factor A/B) = {lbf:+.2f}  -> Mode {which} preferred")

    valid = [(k, v) for k, v in swap_info.items() if not k.startswith("_")]
    if valid:
        print(f"\n  SWAP ACCEPTANCE RATES (adjacent replicas):")
        for k, v in valid:
            status = "OK" if 0.15 <= v <= 0.70 else ("LOW" if v < 0.15 else "HIGH")
            print(f"    {k}: {v:.3f}  [{status}]")
        avg = float(np.mean([v for _, v in valid]))
        print(f"    mean swap rate = {avg:.3f}")
        if avg < 0.15:
            print("    WARNING: mean swap rate is low — consider more replicas "
                  "or a shallower ladder (larger beta_min).")
        elif avg > 0.70:
            print("    NOTE: swap rates are high — you could reduce n_temps.")
    elif swap_info.get("_extract_error"):
        print(f"\n  (swap rates unavailable: {swap_info['_extract_error']})")


# ---------------------------------------------------------------------------
# External diagnostics printer (called by orchestrator)
# ---------------------------------------------------------------------------

def print_pt_diagnostics(metadata: dict, named_samples: dict) -> None:
    """Standalone diagnostics summary for the orchestrator to call."""
    print("\n" + "=" * 72)
    print("PARALLEL TEMPERING DIAGNOSTICS")
    print("=" * 72)

    mi = metadata.get("mode_info", {})
    if "mode_A_fraction" in mi:
        print(f"\nMode A (alpha > 0.5):  {mi['mode_A_fraction']*100:5.1f}%")
        print(f"Mode B (alpha <= 0.5): {mi['mode_B_fraction']*100:5.1f}%")
        if "log_bayes_factor_A_over_B" in mi:
            lbf = mi["log_bayes_factor_A_over_B"]
            print(f"ln(Bayes factor A/B) = {lbf:+.2f}")
            if abs(lbf) < 1.0:
                print("  -> Inconclusive (both modes roughly equally supported)")
            else:
                tag = "STRONG" if abs(lbf) >= 2.3 else "WEAK"
                which = "A" if lbf > 0 else "B"
                print(f"  -> {tag} evidence for Mode {which}")

    print(f"\nWall time  : {metadata.get('wall_time_s', 0.0)/60.:.1f} min")
    print(f"Replicas   : {metadata.get('n_temps')}")
    betas = metadata.get("betas", [])
    if betas:
        print(f"beta range : {betas[-1]:.4f} … 1.0")

    si = metadata.get("swap_info", {})
    valid_swaps = [v for k, v in si.items() if not k.startswith("_")]
    if valid_swaps:
        avg = float(np.mean(valid_swaps))
        status = "OK" if 0.15 <= avg <= 0.70 else "TUNE"
        print(f"Mean swap  : {avg:.3f}  ({status})")
