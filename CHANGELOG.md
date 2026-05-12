# Changelog

## [1.0.0] - 2026-05-12

### Fixed
- **Soliton central-density exponent on m22.** The function
  `forward_model.central_density` previously implemented
  `rho_c = SOLITON_RHO_NORM * m22**(+2) * r_c**(-4)`. The standard
  Schive 2014 normalisation (supplementary equation 4) is
  `rho_c proportional to m22**(-2) * r_c**(-4)`. The exponent has been
  corrected from `+2.0` to `-2.0`.

  The earlier `+2` form was internally self-consistent and produced
  converged posteriors, but the inferred boson-mass numerical value was
  not directly comparable to the published Schive normalisation. The
  scientific implication of the correction is that the predicted alpha
  vs. log(m_phi) ridge slope under V_c^2 invariance changes from
  approximately -1.39 to approximately 0 under the corrected scaling.

  Affected functions:
  - `central_density` (line 110 of `forward_model.py`)
  - All downstream functions that call `central_density`:
    `_log_density_mismatch`, `rho_composite`, `dark_matter_velocity`,
    `v_model_single`, `build_batched_forward_model`

  Diagnostic implications:
  - Posteriors saved before this fix are not directly comparable to
    posteriors produced after this fix. Any such "pre-fix" runs should
    be re-executed.
  - The free-alpha posterior may sit at the m_phi prior boundary
    under the corrected normalisation; users may need to widen the
    `LOG10_MPHI_MAX` prior bound in `model_spec.py`.

## [0.x] - prior to 2026-05-12

- Production runs of April and May 2026 used the pre-fix forward model.
  Those runs are not bundled with this release and are not used to
  produce the figures or tables in the accompanying paper.
