"""Pipeline orchestrator for ULDM-SPARC Steps 1-4 (Phase 1+2).

One-command end-to-end runner:

    python orchestrator.py --run full --galaxy_txt galaxy.txt --rotmod_dir Rotmod_LTG

Steps executed
--------------
1. Load SPARC data, apply cuts, write sample manifest
2. Forward-model sanity check (checks Phase 1+2 arrays are populated)
3. Likelihood sanity check
4. Full hierarchical NUTS inference with Phase 1+2 priors
5. Write orchestrator_report.json / .md

Phase 1+2 information is printed in both the report and the run metadata.
"""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

try:
    import jax
    import jax.numpy as jnp
    JAX_AVAILABLE = True
except ImportError:
    JAX_AVAILABLE = False
    import numpy as jnp  # type: ignore

from data_loader   import get_batch_arrays, load_sparc
from forward_model import build_batched_forward_model
from likelihood    import masked_gaussian_loglik
from model_spec    import (
    SAMPLER_CONFIGS, VFLAT_MVIR_PRIOR_SIGMA,
    SMHM_SIGMA_HI, SMHM_SIGMA_LO, SMHM_SIGMA_MID,
    normalise_name_set, sample_manifest_filename,
)
import numpyro_model_final as step4

FIDUCIAL_LOG10_MPHI = -22.0
FIDUCIAL_ALPHA      = 1.0 / 3.0
FIDUCIAL_LOG10_MVIR = 11.0
FIDUCIAL_C200       = 10.0
FIDUCIAL_UPS_DISK   = 0.5
FIDUCIAL_UPS_BUL    = 0.7


# ---------------------------------------------------------------------------
# Rotmod directory resolver (handles zip files)
# ---------------------------------------------------------------------------

def _resolve_rotmod_dir(rotmod_arg: str, output_dir: Path) -> Path:
    candidate = Path(rotmod_arg)
    if candidate.exists() and candidate.is_dir():
        return candidate
    if candidate.exists() and candidate.suffix.lower() == ".zip":
        zip_path = candidate
    else:
        search_dirs = [
            candidate.parent if str(candidate.parent) != "." else Path.cwd(),
            Path("/mnt/data"),
        ]
        zip_path = None
        for base in search_dirs:
            if not base.exists():
                continue
            matches = sorted(base.glob(candidate.name + "*.zip"))
            if matches:
                zip_path = matches[0]
                break
        if zip_path is None:
            raise FileNotFoundError(
                f"Could not find rotmod directory or matching zip for: {rotmod_arg}"
            )
    extract_root = output_dir / "_extracted_inputs" / zip_path.stem.replace(" ", "_")
    marker = extract_root / ".done"
    if not marker.exists():
        extract_root.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_root)
        marker.write_text("ok", encoding="utf-8")

    dat_files = sorted(extract_root.rglob("*_rotmod.dat"))
    if not dat_files:
        raise FileNotFoundError(f"No *_rotmod.dat files found after extracting {zip_path}")
    common_parent = dat_files[0].parent
    if all(p.parent == common_parent for p in dat_files):
        return common_parent
    return extract_root


# ---------------------------------------------------------------------------
# Subset helper (mirrors numpyro_model_final)
# ---------------------------------------------------------------------------

def _pick_subset(sparc: dict[str, Any], run_mode: str) -> dict[str, Any]:
    if run_mode == "pilot":
        return {n: sparc[n] for n in step4.PILOT_GALAXIES if n in sparc}
    if run_mode == "pilot20":
        return {n: sparc[n] for n in sorted(sparc)[:20]}
    return sparc


# ---------------------------------------------------------------------------
# Step 1 summary
# ---------------------------------------------------------------------------

def _step1_summary(sparc: dict[str, Any], batch: dict[str, Any]) -> dict[str, Any]:
    names      = batch["names"]
    bulge_names = [n for n in names if bool(sparc[n]["has_bulge"])]
    vflat       = batch["vflat"]
    log10_L     = batch["log10_L_disk"]
    return {
        "n_gal":        int(batch["n_gal"]),
        "n_bulge":      int(len(bulge_names)),
        "n_max":        int(batch["n_max"]),
        "names":        list(names),
        "bulge_names":  bulge_names,
        "mean_n_pts":   float(np.mean(batch["n_pts"])),
        "max_r_kpc":    float(np.max(batch["rad"][batch["mask"]])),
        # Phase 1+2 summaries
        "vflat_min_kms":    float(vflat.min()),
        "vflat_max_kms":    float(vflat.max()),
        "log10_L_disk_min": float(log10_L.min()),
        "log10_L_disk_max": float(log10_L.max()),
    }


# ---------------------------------------------------------------------------
# Steps 2+3 sanity
# ---------------------------------------------------------------------------

def _step2_step3_sanity(
    batch:      dict[str, Any],
    sparc:      dict[str, Any],
    fixed_alpha: float | None,
) -> dict[str, Any]:
    if not JAX_AVAILABLE:
        return {"forward_model_finite": False, "loglik_finite": False,
                "message": "JAX not available."}

    n_gal  = int(batch["n_gal"])
    names  = list(batch["names"])
    ups_bul = np.array([
        FIDUCIAL_UPS_BUL if bool(sparc[n]["has_bulge"]) else 0.0 for n in names
    ], dtype=np.float64)

    forward_fn = build_batched_forward_model(batch)
    vmod = forward_fn(
        jnp.array(batch["rad"],   dtype=jnp.float64),
        jnp.array(batch["vgas"],  dtype=jnp.float64),
        jnp.array(batch["vdisk"], dtype=jnp.float64),
        jnp.array(batch["vbul"],  dtype=jnp.float64),
        jnp.array(batch["n_pts"], dtype=jnp.int32),
        jnp.array(FIDUCIAL_LOG10_MPHI, dtype=jnp.float64),
        jnp.array(FIDUCIAL_ALPHA if fixed_alpha is None else fixed_alpha, dtype=jnp.float64),
        jnp.ones((n_gal,), dtype=jnp.float64) * FIDUCIAL_LOG10_MVIR,
        jnp.ones((n_gal,), dtype=jnp.float64) * FIDUCIAL_C200,
        jnp.ones((n_gal,), dtype=jnp.float64) * FIDUCIAL_UPS_DISK,
        jnp.array(ups_bul, dtype=jnp.float64),
    )
    if JAX_AVAILABLE:
        jax.block_until_ready(vmod)

    vmod_np = np.asarray(vmod)
    finite  = bool(np.isfinite(vmod_np).all())
    loglik  = float(masked_gaussian_loglik(
        jnp.array(batch["vobs"], dtype=jnp.float64),
        jnp.array(vmod_np,       dtype=jnp.float64),
        jnp.array(batch["errv"], dtype=jnp.float64),
        jnp.array(batch["mask"], dtype=jnp.bool_),
    ))

    # Phase 1+2 sanity checks
    vflat_arr   = batch["vflat"]
    mu_mvir     = step4._vflat_to_log10_mvir_np(vflat_arr)
    smhm_sigma  = step4._smhm_sigma_array_np(batch["log10_L_disk"], -0.693)

    return {
        "forward_model_shape":   list(vmod_np.shape),
        "forward_model_finite":  finite,
        "forward_model_min":     float(np.min(vmod_np[batch["mask"]])),
        "forward_model_max":     float(np.max(vmod_np[batch["mask"]])),
        "loglik_finite":         bool(np.isfinite(loglik)),
        "fiducial_loglik":       loglik,
        # Phase 1
        "phase1_mvir_prior_range": [float(mu_mvir.min()), float(mu_mvir.max())],
        "phase1_sigma_dex":        float(VFLAT_MVIR_PRIOR_SIGMA),
        # Phase 2
        "phase2_smhm_sigma_range": [float(smhm_sigma.min()), float(smhm_sigma.max())],
        "phase2_n_hi_sig":   int((smhm_sigma == SMHM_SIGMA_HI).sum()),
        "phase2_n_mid_sig":  int((smhm_sigma == SMHM_SIGMA_MID).sum()),
        "phase2_n_lo_sig":   int((smhm_sigma == SMHM_SIGMA_LO).sum()),
    }


# ---------------------------------------------------------------------------
# Report writer
# ---------------------------------------------------------------------------

def _write_report(output_dir: Path, report: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "orchestrator_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    s2s3 = report.get("step2_step3", {})
    lines = [
        "# ULDM-SPARC Orchestrator Report (Phase 1+2)",
        "",
        f"- Run mode: `{report['run_mode']}`",
        f"- Excluded galaxies: `{report['excluded_names']}`",
        f"- Step 1 selected galaxies: `{report['step1']['n_gal']}`",
        f"- Step 1 bulge galaxies: `{report['step1']['n_bulge']}`",
        f"- Step 1 V_flat range: `{report['step1']['vflat_min_kms']:.1f} – "
        f"{report['step1']['vflat_max_kms']:.1f} km/s`",
        f"- Phase 1 Mvir prior range: `{s2s3.get('phase1_mvir_prior_range', 'N/A')}`",
        f"- Phase 2 SMHM sigma counts (HI/MID/LO): "
        f"`{s2s3.get('phase2_n_hi_sig','?')} / {s2s3.get('phase2_n_mid_sig','?')} / "
        f"{s2s3.get('phase2_n_lo_sig','?')}`",
        f"- Step 2 forward-model finite: `{s2s3.get('forward_model_finite')}`",
        f"- Step 3 fiducial log-likelihood finite: `{s2s3.get('loglik_finite')}`",
    ]
    if "step4" in report:
        s4 = report["step4"]
        lines += [
            f"- Step 4 divergences: `{s4.get('divergences')}`",
            f"- Step 4 wall time (min): `{s4.get('wall_time_s', 0)/60:.1f}`",
            f"- Phase 1 active: `{s4.get('phase1_active')}`",
            f"- Phase 2 active: `{s4.get('phase2_active')}`",
        ]
    (output_dir / "orchestrator_report.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="ULDM-SPARC pipeline orchestrator (Phase 1+2)"
    )
    parser.add_argument("--run", choices=["test", *sorted(SAMPLER_CONFIGS.keys())],
                        default="full")
    parser.add_argument("--galaxy_txt",          default="galaxy sample profile.txt")
    parser.add_argument("--rotmod_dir",          default="Rotmod_LTG")
    parser.add_argument("--output_dir",          default="Results")
    parser.add_argument("--exclude_names",       nargs="*", default=[])
    parser.add_argument("--alpha_max_override",  type=float, default=None)
    parser.add_argument("--fixed_alpha",         type=float, default=None)
    parser.add_argument("--skip_step4",          action="store_true")
    # ── Parallel Tempering flags ───────────────────────────────────────────
    parser.add_argument(
        "--sampler", choices=["nuts", "pt"], default="nuts",
        help=(
            "Inference engine for Step 4. "
            "'nuts' = standard NUTS (default, fast but gets stuck in bimodal posteriors). "
            "'pt' = Parallel Tempering (slower but correctly samples BOTH modes of the "
            "free-alpha posterior, directly enabling the paper's claim of a data-driven "
            "constraint on the core-halo scaling exponent alpha)."
        ),
    )
    parser.add_argument(
        "--pt_n_temps", type=int, default=8,
        help="Number of temperature replicas for PT (default 8).",
    )
    parser.add_argument(
        "--pt_beta_min", type=float, default=0.01,
        help="Lowest inverse temperature for PT (default 0.01 = T=100).",
    )
    parser.add_argument(
        "--pt_n_warmup", type=int, default=500,
        help="PT warmup steps (default 500).",
    )
    parser.add_argument(
        "--pt_n_samples", type=int, default=1000,
        help="PT posterior samples (default 1000).",
    )
    parser.add_argument(
        "--pt_step_size", type=float, default=0.01,
        help="Base HMC step size for PT at beta=1 (default 0.01).",
    )
    parser.add_argument(
        "--pt_n_leapfrog", type=int, default=10,
        help="HMC leapfrog steps per PT proposal (default 10).",
    )
    args = parser.parse_args()

    output_dir    = Path(args.output_dir)
    excluded_names = sorted(normalise_name_set(args.exclude_names))
    manifest_path  = sample_manifest_filename(output_dir)
    rotmod_dir     = _resolve_rotmod_dir(args.rotmod_dir, output_dir)

    print("=" * 72)
    print("ULDM-SPARC ORCHESTRATOR  (Phase 1+2)")
    print("=" * 72)

    print("[1/4] Loading SPARC data ...")
    sparc     = load_sparc(
        args.galaxy_txt, str(rotmod_dir),
        verbose=True, manifest_path=manifest_path,
        exclude_names=excluded_names,
    )
    sparc_run = _pick_subset(sparc, args.run if args.run != "test" else "pilot")
    batch     = get_batch_arrays(sparc_run)
    step1     = _step1_summary(sparc_run, batch)
    print(f"      {step1['n_gal']} galaxies  ({step1['n_bulge']} with bulges)")
    print(f"      V_flat: {step1['vflat_min_kms']:.1f} – {step1['vflat_max_kms']:.1f} km/s")

    print("[2/4] Running Step 2 forward-model sanity check ...")
    print("[3/4] Running Step 3 likelihood sanity check ...")
    s2s3 = _step2_step3_sanity(batch, sparc_run, args.fixed_alpha)
    print(f"      Forward model finite: {s2s3['forward_model_finite']},  "
          f"logL finite: {s2s3['loglik_finite']}")
    print(f"      Phase 1 Mvir prior range: {s2s3['phase1_mvir_prior_range']}")
    print(f"      Phase 2 SMHM sigma counts (HI/MID/LO): "
          f"{s2s3['phase2_n_hi_sig']} / {s2s3['phase2_n_mid_sig']} / {s2s3['phase2_n_lo_sig']}")

    report: dict[str, Any] = {
        "run_mode":      args.run,
        "excluded_names": excluded_names,
        "manifest_path": str(manifest_path),
        "step1":  step1,
        "step2_step3": s2s3,
    }

    if args.skip_step4:
        print("[4/4] Step 4 skipped.")
        _write_report(output_dir, report)
        print(f"Reports written to {output_dir}")
        return

    print(f"[4/4] Running Step 4  (sampler={args.sampler}) ...")

    if args.run == "test":
        step4.run_test(args.galaxy_txt, str(rotmod_dir), exclude_names=excluded_names)
        report["step4"] = {"mode": "test", "status": "completed"}

    elif args.sampler == "pt":
        # ── Parallel Tempering path ────────────────────────────────────────
        print()
        print("  Using PARALLEL TEMPERING sampler.")
        print("  This directly implements the paper's claim of a data-driven")
        print("  constraint on the core-halo scaling exponent alpha.")
        print("  Both Mode A (alpha~1.5) and Mode B (alpha~0) will be sampled")
        print("  with correct posterior weights.")
        print()
        from pt_sampler import run_parallel_tempering, print_pt_diagnostics
        metadata, named_samples = run_parallel_tempering(
            batch, sparc_run,
            run_label   = args.run,
            output_dir  = str(output_dir),
            n_temps     = args.pt_n_temps,
            beta_min    = args.pt_beta_min,
            n_warmup    = args.pt_n_warmup,
            n_samples   = args.pt_n_samples,
            base_step_size = args.pt_step_size,
            n_leapfrog  = args.pt_n_leapfrog,
            alpha_max_override = args.alpha_max_override,
            fixed_alpha = args.fixed_alpha,
            excluded_names = excluded_names,
        )
        print_pt_diagnostics(metadata, named_samples)
        report["step4"] = metadata

    else:
        # ── Standard NUTS path (default) ───────────────────────────────────
        cfg = SAMPLER_CONFIGS[args.run]
        mcmc, _, metadata = step4.run_inference(
            batch, sparc_run, cfg, args.run, str(output_dir),
            alpha_max_override = args.alpha_max_override,
            fixed_alpha        = args.fixed_alpha,
            excluded_names     = excluded_names,
        )
        step4.print_diagnostics(mcmc)
        report["step4"] = metadata

    _write_report(output_dir, report)
    print(f"\nReports written to {output_dir}")


if __name__ == "__main__":
    main()
