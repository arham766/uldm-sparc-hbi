# Pipeline Architecture

This document describes the data flow through the pipeline, the inputs
and outputs of each file, and the call sequence for a full inference run.

---

## High-level data flow

```
                       +-----------------+
                       |  SPARC database |
                       |  (Rotmod_LTG/   |
                       |   175 .dat      |
                       |   files +       |
                       |   Table 1)      |
                       +--------+--------+
                                |
                                |  read raw files
                                v
                       +-----------------+
                       |  data_loader.py |
                       |                 |
                       |  - parse files  |
                       |  - quality cuts |
                       |  - build tensor |
                       |    batch        |
                       +--------+--------+
                                |
                                |  batch dict (106 galaxies x n_max points)
                                v
+------------------+   +-----------------+   +------------------+
|  forward_model.py|   |  likelihood.py  |   |  model_spec.py   |
|                  |   |                 |   |                  |
|  - soliton       |   |  - masked       |   |  - constants     |
|  - NFW           |   |    Gaussian     |   |  - priors        |
|  - blend         |   |    log-lik      |   |  - sampler       |
|  - integrate     |   |  - c-M relation |   |    configs       |
|  - V(r)          |   |                 |   |                  |
+--------+---------+   +--------+--------+   +--------+---------+
         |                      |                     |
         +----------------------+---------------------+
                                |
                                v
                       +--------------------------+
                       |  numpyro_model_final.py  |
                       |                          |
                       |  - priors                |
                       |  - hierarchical struct.  |
                       |  - forward-model wrapper |
                       |  - likelihood wrapper    |
                       |  - NUTS driver           |
                       +-------+----------+-------+
                               |          |
                               v          v
                       +------------+  +-----------+
                       |  GPU 0     |  |  GPU 1    |
                       |  chain 0   |  |  chain 1  |
                       +-----+------+  +-----+-----+
                             |               |
                             +-------+-------+
                                     |
                                     v
                +-------------------------------+
                |  samples_full*.npz            |
                |  orchestrator_report.json     |
                |  run_metadata.json            |
                +---------------+---------------+
                                |
                +---------------+---------------+
                |                               |
                v                               v
      +-------------------+         +-------------------+
      | posterior_        |         |  build_robustness |
      | predictive.py     |         |  _package.py      |
      |                   |         |  (post-analysis)  |
      |  per-galaxy chi^2 |         |                   |
      +-------------------+         +-------------------+
```

---

## Per-file specification

### `orchestrator.py`

**Role:** top-level entry point invoked from the command line.

**Inputs:**
- Command-line arguments (`--run`, `--output_dir`, `--exclude_names`,
  `--fixed_alpha`, etc.)
- `galaxy sample profile.txt` (SPARC Table 1 metadata)
- `Rotmod_LTG/*.dat` (175 SPARC rotation-curve files)

**Operations:**
1. Parse CLI arguments
2. Load SPARC data and apply quality cuts via `data_loader.load_sparc`
3. Build padded tensor batch via `data_loader.get_batch_arrays`
4. Construct the JIT forward model via `forward_model.build_batched_forward_model`
5. Run sanity checks: forward model and log-likelihood are finite at a
   reference parameter draw
6. Compute Phase 1 and Phase 2 prior tier counts
7. Hand off to `numpyro_model_final.run_inference`
8. Write final summary JSON

**Outputs (per run, to `--output_dir`):**
- `samples_full*.npz`
- `orchestrator_report.json` / `.md`
- `run_metadata_full_phase12*.json`
- `sample_manifest_sparc_strict_v5_phase12.json`

---

### `data_loader.py`

**Role:** parse SPARC files, apply quality cuts, build clean tensors.

**Inputs:**
- `galaxy sample profile.txt`: machine-readable Table 1 with distance,
  inclination, luminosity, quality flag per galaxy
- `Rotmod_LTG/<name>_rotmod.dat`: per-galaxy 6-column table with rad,
  V_obs, errV, V_gas, V_disk, V_bul

**Top-level functions:**
- `load_table1(path) -> DataFrame` reads the master metadata
- `load_rotmod_file(path) -> dict` reads one galaxy's rotation curve
- `load_sparc(...) -> dict` loads all files, applies cuts, returns
  the per-galaxy records plus a manifest of accepted/rejected galaxies
- `get_batch_arrays(sparc) -> dict` builds the padded (N_gal, n_max)
  tensor arrays used by the forward model

**Quality cuts applied:**
- Inclination greater than or equal to 30 degrees
- At least 10 radial measurements
- Mean velocity error less than 10 km/s
- Quality flag better than 3

**Outputs:**
- A Python dict with keys `rad`, `vobs`, `errv`, `vgas`, `vdisk`, `vbul`,
  `n_pts`, `n_max`, plus per-galaxy metadata
- A `sample_manifest_*.json` recording which galaxies were accepted
  and the reasons each rejected galaxy was excluded

---

### `forward_model.py`

**Role:** the dark-matter physics.

**Inputs (to `build_batched_forward_model`):**
- The batch dict from `data_loader.get_batch_arrays`

**Returns:**
- A JIT-compiled vmapped callable taking
  `(log10_mphi, alpha, log10_Mvir, c200, Upsilon_disk, Upsilon_bul)`
- Where the two global arguments are scalars and the four per-galaxy
  arguments are arrays of shape `(N_gal,)`

**The function does, for each galaxy in parallel:**
1. Compute soliton core radius `r_c` from `(m_phi, M_vir, alpha)`
2. Compute soliton central density `rho_c` from `(m_phi, r_c)`
3. Compute soliton density profile on a 576-point radial integration grid
4. Compute NFW outer-halo density on the same grid
5. Find the dynamic transition radius `r_eps` via soft-argmin
6. Blend soliton and regularised NFW with a logistic function
7. Integrate `M(r) = integral 4 pi r^2 rho(r) dr` cumulatively
8. Compute `V_DM(r) = sqrt(G M(r) / r)`
9. Add baryonic contribution: `V_model^2 = V_gas^2 + Y_d V_disk^2 + Y_b V_bul^2 + V_DM^2`
10. Return `V_model` interpolated to the observed radii

**Output:** array of shape `(N_gal, n_max)` of predicted velocities.

---

### `likelihood.py`

**Role:** masked Gaussian likelihood and the concentration-mass relation.

**Top-level functions:**
- `masked_gaussian_loglik(vobs, vmod, sigma, mask)`: returns
  `-0.5 * sum_valid [(vobs - vmod)^2 / sigma^2]` plus a normalization.
  The mask selects real data points; padded indices contribute zero.
- `mu_log10_c200(log10_Mvir)`: Dutton & Maccio (2014) mean concentration
  as a function of halo mass; used as the prior centre on log10(c_200).
- `reduced_chi2`: post-hoc per-galaxy chi-squared, for diagnostics only.

---

### `model_spec.py`

**Role:** single source of truth for every constant in the pipeline.

**Defines:**
- Physical constants: `G_KPC_KMS2_PER_MSUN`, `RHO_CRIT_MSUN_PER_KPC3`,
  Hubble constant, etc.
- Soliton-NFW model parameters: `A_CORE_HALO`, `SOLITON_RHO_NORM`,
  `NFW_REG_POWER`, `TRANSITION_SHARPNESS_K`, etc.
- Integration-grid sizes: `GRID_LOG_POINTS = 256`, `GRID_LIN_POINTS = 320`
- Prior settings: `ALPHA_MIN`, `ALPHA_MAX`, `LOG10_MPHI_MIN`,
  `LOG10_MPHI_MAX`, `PHASE1_SIGMA`, `SMHM_SIGMA_HI`, `SMHM_SIGMA_MID`,
  `SMHM_MSTAR_HI_THR`, etc.
- Sampler configurations (`SAMPLER_CONFIGS` dict) for the named runs:
  `test`, `pilot`, `pilot_pt`, `full`, etc.
- Galaxy-name normalization helpers and the SPARC sample manifest path

---

### `numpyro_model_final.py`

**Role:** the hierarchical Bayesian model and the NUTS sampler driver.

**Key top-level functions:**
- `make_uldm_model(batch, sample_alpha, fixed_alpha, alpha_max, ...)`:
  the NumPyro model. Declares priors on log_mphi, alpha, log_Mvir,
  c_200, Upsilon_disk, Upsilon_bul; computes the SMHM Phase 2 log-factor;
  calls the forward model; declares the masked Gaussian likelihood.
- `run_inference(sparc, batch, cfg, ..., output_dir)`: builds the model,
  configures NUTS, runs the sampler, prints diagnostics, saves output.

**Sampler configuration (the `full` config):**
- 2 chains (1 per GPU when 2 GPUs are available)
- 1000 warmup samples
- 2000 post-warmup samples
- Target acceptance probability 0.95
- Max tree depth 11
- Dense mass matrix on the global block `(log_mphi, alpha)`
- `chain_method = 'parallel'` when devices are available, else `'sequential'`

**Outputs written to `--output_dir`:**
- `samples_full*.npz` containing:
  - Flat arrays: `alpha[4000]`, `log10_mphi[4000]`,
    `log10_Mvir[4000, N_gal]`, `c200[4000, N_gal]`,
    `Upsilon_disk[4000, N_gal]`, `Upsilon_bul[4000, N_bulge]`
  - Grouped arrays (chains kept separate, for r-hat):
    `grouped__alpha[2, 2000]`, `grouped__log10_mphi[2, 2000]`,
    and `grouped__*` for the per-galaxy parameters
  - Metadata: `galaxy_names`, `bulge_mask`, sample manifest

---

### `posterior_predictive.py`

**Role:** post-MCMC per-galaxy fit-quality analysis.

**Inputs:**
- A saved posterior `.npz` from a finished run
- The SPARC batch for the same galaxies

**Operations:**
- For each galaxy, compute V_model at the observed radii for each
  posterior sample
- Compute residuals (V_obs - V_model) and chi-squared per galaxy
- Aggregate into per-galaxy summary tables

**Outputs:**
- A CSV of per-galaxy reduced chi-squared
- A "bad-fit" list (chi^2_nu greater than a threshold)
- Per-galaxy fit-curve panels if requested

---

### `pt_sampler.py`

**Role:** parallel-tempering sampler for posteriors NUTS cannot
adequately explore (e.g., genuinely multi-modal cases).

**Not used for the headline production runs.** Available as a backup for
follow-up work, e.g., investigating bimodality under alternative
convention choices.

---

### `grid_sensitivity.py`

**Role:** test that the chosen integration-grid resolution
(`GRID_LOG_POINTS = 256`, `GRID_LIN_POINTS = 320`) is adequate.
Compares log-likelihood and predicted velocities at several grid
resolutions to confirm convergence.

---

## End-to-end call sequence for one inference run

```
user> python src/orchestrator.py --run full --output_dir Results/baseline
```

1. `orchestrator.main()` parses CLI args
2. `data_loader.load_sparc(...)` reads 175 SPARC files, applies cuts,
   returns 106 selected galaxies plus a rejection manifest
3. `data_loader.get_batch_arrays(...)` pads each galaxy to n_max = 25
   columns and stacks into shape (106, 25) tensors
4. `forward_model.build_batched_forward_model(batch)` JIT-compiles the
   forward model
5. Step 2 sanity check: evaluate the forward model at a reference
   parameter draw, confirm output is finite
6. Step 3 sanity check: evaluate the masked Gaussian log-likelihood at
   that draw, confirm it is finite
7. `numpyro_model_final.run_inference(...)` is called:
   - `make_uldm_model(...)` builds the NumPyro model
   - NUTS warmup runs (1000 samples per chain), tunes step size and
     mass matrix
   - NUTS sampling runs (2000 samples per chain), produces 4000
     post-warmup samples
   - `print_diagnostics(mcmc)` computes r-hat, ESS, divergences, prints
     summary table
   - Samples written to `.npz`; orchestrator report written to JSON
8. `orchestrator._write_report(...)` writes the final orchestrator
   summary

Total elapsed wall time on 2x RTX 4090: 19 minutes.

---

## Output artifact specification

### `samples_full*.npz`

NumPy `savez_compressed` archive with keys (for the free-alpha run):

| Key | Shape | Dtype | Description |
|-----|-------|-------|-------------|
| `alpha` | (4000,) | float64 | Flat posterior samples of alpha |
| `log10_mphi` | (4000,) | float64 | Flat posterior samples of log10(m_phi/eV) |
| `log10_Mvir` | (4000, 106) | float64 | Per-galaxy log10(M_vir/M_sun) |
| `c200` | (4000, 106) | float64 | Per-galaxy concentration |
| `Upsilon_disk` | (4000, 106) | float64 | Per-galaxy disk M/L |
| `Upsilon_bul` | (4000, 26) | float64 | Per-bulge bulge M/L |
| `grouped__alpha` | (2, 2000) | float64 | Per-chain alpha samples (for r-hat) |
| `grouped__log10_mphi` | (2, 2000) | float64 | Per-chain log_mphi |
| `grouped__log10_Mvir` | (2, 2000, 106) | float64 | Per-chain M_vir |
| `galaxy_names` | (106,) | object | Galaxy name strings, indexed alphabetically |
| `bulge_names` | (26,) | object | Subset with bulge components |

Disk size: about 50 MB compressed.

### `orchestrator_report.json`

A nested dict with four sections:

```json
{
  "step1": { ... data summary ... },
  "step2_step3": { ... forward-model / likelihood sanity checks ... },
  "step4": {
    "n_chains": 2,
    "n_warmup": 1000,
    "n_samples": 2000,
    "target_accept": 0.95,
    "max_tree_depth": 11,
    "divergences": 0,
    "wall_time_s": 1146.3,
    "dimension": 346
  },
  "summary": { ... overall pass/fail ... }
}
```

---

## Parameter dimensionality

For a run with N galaxies and N_bulge of them carrying a bulge component:

```
dim = 2 (global: log_mphi, alpha)
    + 3 * N (per-galaxy: log_Mvir, log_c200, log_Upsilon_disk)
    + N_bulge (per-bulge: log_Upsilon_bul)
```

For N = 106, N_bulge = 26:
`dim = 2 + 318 + 26 = 346`

For the fixed-alpha runs alpha is not sampled, giving dimension 345.

---

## Hardware-specific notes

### Single-GPU operation

By default the pipeline requests 2 chains. On a single GPU the chain
method is `'sequential'` (chains run one after another). Wall time
doubles to about 38 minutes. Memory requirement is unchanged.

### Multi-GPU operation

Set `CUDA_VISIBLE_DEVICES=0,1` before running. The chain method becomes
`'parallel'` and the two chains run on separate GPUs simultaneously.

### CPU operation

JAX will silently fall back to CPU if no GPU is available. Wall time
becomes about 12 days per run. Not recommended for production use.
