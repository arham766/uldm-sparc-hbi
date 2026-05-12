# Convergence diagnostics

This document describes the three convergence criteria used to decide
whether a posterior produced by this pipeline is trustworthy enough to
report as a scientific result.

A run must satisfy **all three** criteria. If any one fails, the run is
flagged failed and its posterior should not be interpreted.

---

## Criterion 1: r-hat (Gelman-Rubin)

The split-chain r-hat statistic compares the variance between chains to
the variance within chains. For a fully converged sampler with many
chains exploring the same posterior region, r-hat approaches 1. Values
above 1.01 indicate the chains are exploring different parts of
parameter space.

**Threshold: r-hat < 1.01 for both `log10_mphi` and `alpha`.**

Implementation: standard formula from Gelman et al. (2013, *Bayesian
Data Analysis*, 3rd ed.).

```
B = (N / (M-1)) * sum_m (chain_mean_m - grand_mean)^2
W = mean_m of within-chain variances
var_hat = (N-1)/N * W + B/N
r_hat = sqrt(var_hat / W)
```

The "split-chain" variant treats each chain as two half-chains for a
stricter test.

---

## Criterion 2: ESS_bulk and ESS_tail (Vehtari et al. 2021)

Effective sample size (ESS) corrects for autocorrelation. 4000 raw
posterior samples may be only a few hundred independent samples after
accounting for serial correlation in the chains.

**ESS_bulk** measures how well the *centre* of the posterior is sampled.
Computed via the Geyer initial-monotone autocorrelation truncation.

**ESS_tail** measures how well the *tails* of the posterior are sampled.
Computed by applying ESS_bulk to indicator variables for the 5th and
95th percentiles, then taking the minimum.

**Threshold: ESS_bulk > 1000 and ESS_tail > 1000 for both globals.**

This threshold follows the Vehtari et al. (2021) recommendation; below
1000, posterior tail estimates are unreliable.

---

## Criterion 3: Divergent transitions

NUTS leapfrog integration uses adaptive step-size selection. If the
Hamiltonian energy changes by more than a threshold during a single
leapfrog step, the integrator has hit a region of high curvature where
its geometric assumptions break down. NUTS reports this as a *divergent
transition*.

**Threshold: zero divergent transitions across all chains.**

Even a single divergence indicates the sampler may be missing a region
of the posterior (typically a narrow ridge or pinched mode). For
hierarchical models with strongly correlated parameters, divergences
are diagnostic of either model misspecification or insufficient warmup.

---

## What "failed convergence" means

If a run violates any threshold, the diagnostic line at the end of the
run output is flagged. For example:

```
=== CONVERGENCE DIAGNOSTICS ===
log10_mphi:   r_hat = 1.30   ESS_bulk = 29    [FAIL]
alpha:        r_hat = NaN    ESS_bulk = NaN   [N/A (fixed)]
Divergences:  0 [OK]
=> OVERALL: FAIL
```

For such a run, the posterior summary is recorded in the output `.npz`
but the numerical mean and standard deviation should not be quoted in
the manuscript. The standard practice is to either:

1. Increase warmup, increase chain count, or reparameterise the model
   and rerun; or
2. Report the run as a failed sensitivity test and not interpret its
   shift versus baseline.

---

## Example: the top-3-drop run reported in the paper

Diagnostics from the May 2026 top-3 R^2-attribution drop:

```
log10_mphi:   r_hat = 1.39    ESS_bulk = 4.4    [FAIL]
alpha:        r_hat = 1.42    ESS_bulk = 4.1    [FAIL]
Divergences:  0
=> OVERALL: FAIL
```

The paper reports this run as a failed convergence and does not
interpret its posterior mean. The qualitative meaning is that the
top-3 galaxies carry sufficient leverage that removing them leaves the
inference under-constrained, but the specific numerical shift is not
reported because it is not a reliable posterior estimate.

---

## How the pipeline reports diagnostics

Each run produces three diagnostic outputs:

1. **Console output** at the end of the run: a small table with r-hat,
   ESS_bulk, ESS_tail, and divergence count for the global parameters.

2. **`orchestrator_report.json`**: machine-readable diagnostics under
   the `step4` section. Useful for automated post-processing.

3. **Per-parameter diagnostics** computed post hoc from the saved
   `.npz` by `build_robustness_package.py`: full r-hat and ESS tables
   for every parameter, written to a CSV.

The three should agree. If `build_robustness_package.py` computes
different numbers than the run-time diagnostics, the saved `.npz` is
the source of truth.
