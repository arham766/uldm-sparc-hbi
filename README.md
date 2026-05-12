# ULDM-SPARC: Hierarchical Bayesian Inference of Ultralight Dark Matter Parameters

A JAX/NumPyro pipeline for inferring the ultralight dark matter (ULDM)
boson mass and the soliton-halo coupling exponent from the SPARC
rotation-curve database.

The model places a soliton core (Schive et al. 2014) at small radii
inside a regularised Navarro-Frenk-White (NFW) outer halo and fits 106
SPARC galaxies jointly under a 346-dimensional hierarchical Bayesian
posterior with NUTS.

---

## Quick start

```bash
git clone <repository-url>
cd uldm-sparc
pip install -r requirements.txt
# place SPARC Rotmod_LTG/ and galaxy sample profile.txt in this directory
python src/orchestrator.py --run full --output_dir Results/baseline
```

A single inference run takes about 20 minutes on 2x RTX 4090. Output is
a posterior `.npz` file plus diagnostic JSON.

---

## What this pipeline does

For each of 106 SPARC galaxies, we infer four per-galaxy halo parameters
(virial mass, concentration, disk mass-to-light ratio, and bulge
mass-to-light ratio when applicable) together with two global ULDM
parameters (boson mass m_phi and coupling exponent alpha). The 346 total
parameters are sampled jointly by NUTS under priors that combine:

- A virial-velocity-based Phase 1 prior on M_vir
- A stellar-to-halo-mass relation (SMHM) Phase 2 prior on M_vir
- A Dutton & Maccio concentration-mass prior on c_200
- Log-normal mass-to-light priors centered on stellar-population-synthesis
  values
- A masked Gaussian likelihood comparing predicted to observed rotation
  curves at each galaxy's measured radii

The forward model is implemented as a single JIT-compiled JAX function
that runs all 106 galaxies in parallel.

---

## Architecture

```
                              orchestrator.py
                              (CLI entry point)
                                     |
       --------------------------------------------------
       |              |              |                  |
       v              v              v                  v
   data_loader   forward_model   likelihood        model_spec
   (SPARC I/O)   (DM physics)    (chi-squared)     (constants)
                       |
                       v
              numpyro_model_final.py
              (Bayesian model + NUTS)
                       |
                       v
                samples_full.npz
                orchestrator_report.json
                run_metadata.json
                       |
                       v
              posterior_predictive.py
              (per-galaxy chi-squared)
              pt_sampler.py (optional)
              (parallel tempering)
```

See `docs/ARCHITECTURE.md` for the full diagram with input/output
specifications per file.

---

## File inventory

| File | Lines | Role |
|------|-------|------|
| `src/data_loader.py` | 395 | Read SPARC files, apply quality cuts, build tensor batches |
| `src/model_spec.py` | 172 | All physical constants, prior settings, sampler configurations |
| `src/forward_model.py` | 360 | Soliton + regularised NFW density and velocity profiles |
| `src/likelihood.py` | 86 | Masked Gaussian likelihood and concentration-mass relation |
| `src/numpyro_model_final.py` | 847 | Hierarchical Bayesian model + NUTS driver |
| `src/orchestrator.py` | 390 | Top-level "run an inference end-to-end" entry point |
| `src/posterior_predictive.py` | 143 | Per-galaxy chi-squared from saved posterior samples |
| `src/pt_sampler.py` | 529 | Optional parallel-tempering sampler for multi-mode posteriors |
| `src/grid_sensitivity.py` | 133 | Numerical grid-resolution sensitivity test |
| Total | ~3,055 | |

---

## Convention used

The Schive (p=1) normalisation is used throughout. With
m22 = m_phi / 10^-22 eV and M9 = M_halo / 10^9 M_sun:

```
r_c   ~  m22^-1  *  M9^-alpha
rho_c ~  m22^-2  *  r_c^-4
```

Implemented in `forward_model.py`:
- `core_radius()` at line 92: m22^-1
- `central_density()` at line 110: m22^-2

The optional Chavanis (p=2) convention test uses m22^-2 in `core_radius()`
instead. The `pt_sampler.py` module supports running this variant.

---

## Reproducing the published runs

See `docs/REPRODUCIBILITY.md` for the exact commands and configurations
used to produce the runs reported in the paper. The minimum suite
consists of four production runs plus three robustness tests:

```bash
# Production: free-alpha baseline
python src/orchestrator.py --run full --output_dir Results/free_alpha

# Production: fixed-alpha anchors
python src/orchestrator.py --run full --output_dir Results/alpha_1_3 --fixed_alpha 0.3333
python src/orchestrator.py --run full --output_dir Results/alpha_1_2 --fixed_alpha 0.5
python src/orchestrator.py --run full --output_dir Results/alpha_1_0 --fixed_alpha 1.0

# Robustness: drop the highest-leverage galaxy
python src/orchestrator.py --run full --output_dir Results/drop_UGC06787 \
    --exclude_names UGC06787

# Robustness: drop the top-3 highest-leverage galaxies
python src/orchestrator.py --run full --output_dir Results/drop_top3 \
    --exclude_names UGC06787 IC2574 ESO563-G021

# Robustness: widened SMHM prior
# Edit model_spec.py: set SMHM_SIGMA_HI = 0.30 (default is 0.20), then:
python src/orchestrator.py --run full --output_dir Results/smhm_030
```

Total wall time on 2x RTX 4090: about 2 hours 20 minutes.

---

## Requirements

- Python 3.10 or later
- JAX 0.6.x with CUDA support (for GPU; CPU also supported but slow)
- NumPyro 0.19.x
- NumPy, SciPy, pandas
- ArviZ for diagnostics
- Matplotlib for plotting

GPU hardware: any modern CUDA-capable card with at least 8 GB VRAM
will work. The published runs used 2x NVIDIA RTX 4090. On CPU the
same inference takes about 12 days.

---

## Convergence criteria

A run is considered converged only when all of the following hold for
both global parameters (log10_mphi and alpha):

- Split-chain r-hat below 1.01
- Bulk ESS above 1000
- Tail ESS above 1000
- Zero divergent transitions

If any criterion fails, the run is flagged and its posterior is not
interpreted as a scientific result. See `docs/DIAGNOSTICS.md`.

---

## Repository layout

```
uldm-sparc/
|-- README.md                 (this file)
|-- LICENSE                   (BSD-3)
|-- requirements.txt
|-- CHANGELOG.md
|-- docs/
|   |-- ARCHITECTURE.md       (full pipeline diagram with I/O specs)
|   |-- PHYSICS.md            (forward-model derivation)
|   |-- DIAGNOSTICS.md        (convergence criteria)
|   |-- REPRODUCIBILITY.md    (exact commands for published runs)
|-- src/
|   |-- data_loader.py
|   |-- model_spec.py
|   |-- forward_model.py
|   |-- likelihood.py
|   |-- numpyro_model_final.py
|   |-- orchestrator.py
|   |-- posterior_predictive.py
|   |-- pt_sampler.py
|   |-- grid_sensitivity.py
|-- tests/
|   |-- test_forward_model.py (unit tests for the physics functions)
|-- examples/
    |-- baseline_run.sh       (the headline production run)
    |-- robustness_suite.sh   (the three minimum robustness tests)
```

---

## Data

This repository does not include the SPARC database itself, which is
distributed by its authors. To run the pipeline you need:

- `Rotmod_LTG/`: directory of 175 SPARC rotation-curve files
  (per-galaxy `.dat` text files)
- `galaxy sample profile.txt`: the SPARC Table 1 master metadata file

Both are available from:
- http://astroweb.cwru.edu/SPARC/
- https://zenodo.org/records/16284118

Place them in the repository root before running.

---

## Citation

If you use this pipeline in your work, please cite the accompanying paper.
A BibTeX entry will be added on submission.

---

## License

BSD-3-Clause. See `LICENSE`.

---

## Authors

- Md Shahrier Islam Arham (pipeline, inference, validation)
- Prasun Panthi (physics, theoretical derivation, scientific analysis)

EDLAB Research Group, 2026.

---

## Acknowledgments

This work uses the SPARC database (Lelli, McGaugh & Schombert 2016,
AJ 152, 157). The forward model is built on the soliton solution
described in Schive, Chiueh & Broadhurst 2014 (Nature Physics 10, 496)
and the NFW halo profile from Navarro, Frenk & White 1996 (ApJ 462, 563).
