# Reproducing the published runs

This document specifies the exact commands and environment used to
produce the posterior samples reported in the accompanying paper.

---

## Environment

| Component | Version |
|-----------|---------|
| Operating system | Ubuntu 22.04 LTS |
| Python | 3.10 |
| JAX | 0.6.2 with CUDA 12 backend |
| NumPyro | 0.19.0 |
| NumPy | 1.26 |
| SciPy | 1.11 |
| pandas | 2.1 |
| ArviZ | 0.17 |
| GPU | 2x NVIDIA RTX 4090, 24 GB each |
| GPU driver | 570.211.01 |
| CUDA Toolkit | 12.8 |

Random seeds: the NumPyro PRNG key is set inside `run_inference`. The
production runs in the paper used the default key sequence; the exact
seeds are recorded in each run's `orchestrator_report.json` under the
`step4.random_seed` field.

---

## Data

The runs require two external data products:

1. **`Rotmod_LTG/`**, a directory of 175 SPARC rotation-curve `.dat`
   files, one per galaxy. Place this directory in the repository root.

2. **`galaxy sample profile.txt`**, the SPARC Table 1 metadata file
   (machine-readable version). Place this in the repository root.

Both are publicly available:
- http://astroweb.cwru.edu/SPARC/
- https://zenodo.org/records/16284118

---

## Required environment variables

Before running any inference command, export these:

```bash
export CUDA_VISIBLE_DEVICES=0,1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
```

Setting `XLA_PYTHON_CLIENT_PREALLOCATE=false` prevents JAX from
preallocating 75% of GPU memory at startup, which would otherwise cause
the second chain on the second GPU to fail with out-of-memory.

---

## Production runs

### Free-alpha baseline

```bash
python src/orchestrator.py \
    --run full \
    --output_dir Results/free_alpha
```

Expected wall time: about 20 minutes. Output files:
`Results/free_alpha/samples_full_phase12.npz`,
`Results/free_alpha/orchestrator_report.json`.

### Fixed-alpha anchors

```bash
python src/orchestrator.py --run full --output_dir Results/alpha_1_3 --fixed_alpha 0.3333
python src/orchestrator.py --run full --output_dir Results/alpha_1_2 --fixed_alpha 0.5
python src/orchestrator.py --run full --output_dir Results/alpha_5_9 --fixed_alpha 0.5556
python src/orchestrator.py --run full --output_dir Results/alpha_1_0 --fixed_alpha 1.0
```

Four runs, about 20 minutes each.

---

## Robustness tests

### Drop the highest-leverage galaxy

```bash
python src/orchestrator.py \
    --run full \
    --output_dir Results/drop_UGC06787 \
    --exclude_names UGC06787
```

### Drop the top-3 R^2-attribution galaxies

```bash
python src/orchestrator.py \
    --run full \
    --output_dir Results/drop_top3 \
    --exclude_names UGC06787 IC2574 ESO563-G021
```

### Widen the high-mass SMHM prior

This run requires editing `src/model_spec.py` before launch. Change
`SMHM_SIGMA_HI = 0.20` to `SMHM_SIGMA_HI = 0.30`, then run:

```bash
python src/orchestrator.py \
    --run full \
    --output_dir Results/smhm_030
```

Revert `model_spec.py` after the run.

---

## Convention test (optional)

To test sensitivity to the soliton convention (Schive p=1 vs.
Chavanis p=2), edit `forward_model.core_radius` line:

```python
return A_CORE_HALO * (m22 ** -1.0) * (m9 ** (-alpha))
```

to:

```python
return A_CORE_HALO * (m22 ** -2.0) * (m9 ** (-alpha))
```

then run the free-alpha baseline again with a different output directory.
Revert the file afterwards.

The full convention test reported in the paper additionally uses 4 chains
to map the bimodal posterior; see the `pilot_pt` sampler config in
`model_spec.py`.

---

## Verifying a run converged

After any run finishes, check the diagnostic output. The pass criteria
(audit-mandated) are:

- Split-chain r-hat below 1.01 for both global parameters
- Bulk ESS above 1000 for both global parameters
- Tail ESS above 1000 for both global parameters
- Zero divergent transitions

These appear at the end of the console output and in
`orchestrator_report.json`. A run that fails any criterion should be
marked failed and its posterior mean should not be reported.

---

## Total compute budget

The minimum publishable suite (1 baseline + 4 anchors + 3 robustness
tests = 8 runs) takes about 2 hours 40 minutes on 2x RTX 4090. On a
single GPU the time roughly doubles. On CPU each run takes
approximately 12 days, so the full suite is not feasible without GPUs.
