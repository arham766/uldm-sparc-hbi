# Physics of the forward model

This document describes the dark-matter density profile, velocity
prediction, and scaling relations used by the pipeline. It is intended
as a companion to the code, not a self-contained derivation.

---

## The composite ULDM halo

We model the dark-matter density profile in a galaxy as a soliton core
at small radii joined to a regularised NFW outer halo at large radii,
with a smooth logistic blend in between:

```
rho_DM(r) = sigma(r; r_eps) * rho_sol(r) + [1 - sigma(r; r_eps)] * rho_NFW_reg(r)
```

where `sigma(r; r_eps) = 1 / (1 + exp[k (r - r_eps)])` is a logistic
switch centred at the transition radius `r_eps`. For `r << r_eps`,
`sigma -> 1` and the soliton dominates; for `r >> r_eps`, `sigma -> 0`
and the NFW dominates.

---

## Soliton profile

The empirical Schive 2014 soliton density profile is:

```
rho_sol(r) = rho_c / [1 + 0.091 (r/r_c)^2]^8
```

The constants 0.091 and 8 are fits to the numerical ground-state
solution of the Schroedinger-Poisson system. They are fixed for all
galaxies and all parameter draws.

The two scale parameters are:

- **`r_c`** (the soliton core radius), set by
  ```
  r_c = A_CORE_HALO * m22^-1 * M9^-alpha
  ```
  with `m22 = m_phi / 10^-22 eV` and `M9 = M_halo / 10^9 M_sun`. The
  `-1` exponent on `m22` is the Schive (p=1) convention; in the
  Chavanis (p=2) convention this becomes `-2`. The `alpha` exponent is
  inferred jointly with `m_phi` from the data.

- **`rho_c`** (the soliton central density), set by
  ```
  rho_c = SOLITON_RHO_NORM * m22^-2 * r_c^-4
  ```
  This is the standard Schive 2014 normalisation (supplementary
  equation 4). The negative `m22` exponent reflects that lighter
  bosons have larger de Broglie wavelengths and hence less dense
  soliton cores.

For the values of `A_CORE_HALO` and `SOLITON_RHO_NORM`, see
`model_spec.py`. They are unit-converted from Schive 2014's
M_sun / pc^3 (with m_B in 10^-23 eV) into the M_sun / kpc^3 (with
m22 in 10^-22 eV) convention used here.

---

## NFW outer halo

The standard NFW density profile is:

```
rho_NFW(r) = rho_s / [(r/r_s) * (1 + r/r_s)^2]
```

with the characteristic scale `r_s` and characteristic density `rho_s`
determined by the halo virial mass `M_vir` and concentration `c_200`:

```
r_200 = [3 M_vir / (4 pi 200 rho_crit)]^(1/3)
r_s   = r_200 / c_200
rho_s = M_vir / [4 pi r_s^3 (ln(1+c) - c/(1+c))]
```

The raw NFW profile has a cusp at `r -> 0` (`rho` diverges as `1/r`),
which is unphysical inside the soliton core. We apply a regulariser:

```
rho_NFW_reg(r) = [1 - exp(-(r/r_eps)^power)] * rho_NFW(r)
```

which suppresses the NFW inside the transition radius and leaves it
unchanged outside.

---

## Transition radius

The transition radius `r_eps` is determined dynamically per galaxy and
per parameter draw by finding where soliton and NFW densities match in
log-space:

```
r_eps such that log(rho_sol(r_eps)) = log(rho_NFW(r_eps))
```

A direct root-find is not differentiable, so the implementation uses a
soft-argmin: we evaluate `|log(rho_sol/rho_NFW)|` on a fixed log-radius
grid and return the softmax-weighted mean of the grid positions. The
softmax temperature `TRANSITION_SOFTMIN_BETA` is high enough that the
soft-argmin is sharp, but not so high that the gradient becomes
ill-conditioned for HMC.

---

## Enclosed mass and rotation curve

The dark-matter enclosed-mass profile is:

```
M_enc(r) = integral_0^r 4 pi r'^2 rho_DM(r') dr'
```

computed cumulatively on the same radial grid by the trapezoidal rule.
The dark-matter circular velocity follows:

```
V_DM(r) = sqrt(G M_enc(r) / r)
```

The total predicted rotation curve combines the dark-matter contribution
with the SPARC-provided baryonic components:

```
V_model^2(r) = V_gas^2(r) + Y_disk * V_disk^2(r) + Y_bul * V_bul^2(r) + V_DM^2(r)
```

where `Y_disk` and `Y_bul` are the disk and bulge mass-to-light ratios
in solar units (free per-galaxy parameters with log-normal priors).

---

## Scaling relations under the standard normalisation

Under the implemented scalings:

```
r_c   ~  m22^-1  *  M9^-alpha
rho_c ~  m22^-2  *  r_c^-4
```

it is useful to compute derived quantities along the
(`log10_mphi`, `alpha`) degeneracy direction at fixed M9:

```
M_c ~ rho_c * r_c^3 ~ m22^-2 * r_c^-4 * r_c^3 = m22^-2 * r_c^-1
    ~ m22^-2 * (m22^-1 M9^-alpha)^-1
    ~ m22^-1 * M9^alpha

V_c^2 ~ rho_c * r_c^2 ~ m22^-2 * r_c^-4 * r_c^2 = m22^-2 * r_c^-2
      ~ m22^-2 * (m22^-1 M9^-alpha)^-2
      ~ m22^0 * M9^(2 alpha)
```

So **`V_c^2` has no `m_phi` dependence under the standard scaling**.
Whatever degeneracy direction the data prefer in
(`log10_mphi`, `alpha`) space must be driven by some other quantity, or
by interplay among the baryonic priors, the SMHM constraint, and the
NFW outer halo. The scientific interpretation of the inferred
degeneracy structure is the subject of the accompanying paper.

---

## Numerical considerations

- **Float64 throughout.** Default JAX is float32; we enable float64 in
  `forward_model.py` at import time.
- **Integration grid: 256 log-spaced + 320 linearly-spaced points** per
  galaxy. Adequacy verified by `grid_sensitivity.py`.
- **Soft-argmin grid: 192 points** in log-radius for the transition-radius
  search. Adequacy verified empirically by sensitivity at several grid
  resolutions.
- **Masking.** Galaxies have between 10 and approximately 50 radial
  measurements. The batch is padded to `n_max = 25` (or whatever the
  maximum is for the included galaxies). The masked Gaussian likelihood
  excludes padded indices from the chi-squared sum.
