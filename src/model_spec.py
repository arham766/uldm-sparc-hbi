"""Shared specification for the ULDM-SPARC pipeline (Phase 1+2 update).

Single source of truth for all steps 1-4.

Phase 1 addition: V_flat -> M_halo virial prior
    Every galaxy's halo mass is now softly constrained by its observed flat
    rotation velocity via the NFW virial relation. This prevents the sampler
    from assigning unphysical M_halo values and directly breaks the alpha-mphi
    degeneracy: Mode A (high alpha, low mphi) requires low M_halo for dwarfs
    but V_flat forces M_halo to be higher, making Mode A soliton cores
    unmeasurably small and therefore penalised by the rotation-curve likelihood.

Phase 2 addition: Stellar-to-Halo Mass Relation (SMHM) prior
    For galaxies with reliable stellar mass estimates (log10_Mstar > 9.0),
    the Moster+2013 SMHM relation provides an independent M_halo constraint.
    For dwarfs (log10_Mstar < 9.0) the scatter is widened to 0.50 dex,
    making it effectively uninformative so the V_flat prior dominates.
    The disk luminosity L_disk is pre-computed from the SPARC SB profiles
    in data_loader.py and passed through the batch arrays.

Alpha prior:
    Widened to Uniform(0, 1.5) so the posterior is not truncated.
    The --alpha_max_override flag allows further widening if needed.
"""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path

# ---------------------------------------------------------------------------
# Data / sample-selection
# ---------------------------------------------------------------------------
DATA_FILE_GLOB        = "*_rotmod.dat"
SAMPLE_NAME           = "sparc_strict_v5_phase12"
MIN_INCLINATION_DEG   = 30.0
EXCLUDE_QUALITY_FLAG  = 3
MIN_DATA_POINTS       = 10
MAX_MEAN_ERRV         = 10.0
BULGE_VELOCITY_THRESHOLD = 0.0

# ---------------------------------------------------------------------------
# Physical constants  (kpc / km s^-1 / M_sun units throughout)
# ---------------------------------------------------------------------------
G_KPC_KMS2_PER_MSUN   = 4.3009e-6    # kpc km^2 s^-2 M_sun^-1
RHO_CRIT_MSUN_PER_KPC3 = 1.358e2     # M_sun kpc^-3  (z = 0)

# Soliton normalisation (Schive+2014)
SOLITON_RHO_NORM  = 1.9e7            # M_sun kpc^-3 (central density prefactor)
A_CORE_HALO       = 1.6              # kpc (core-halo normalization)

# ---------------------------------------------------------------------------
# ULDM particle mass prior
# ---------------------------------------------------------------------------
LOG10_MPHI_MIN = -25.0
LOG10_MPHI_MAX = -19.0

# ---------------------------------------------------------------------------
# Core-halo scaling exponent prior
# ---------------------------------------------------------------------------
ALPHA_MIN = 0.0
ALPHA_MAX = 1.5   # widened from 1.0; use --alpha_max_override 2.0 if posterior hits ceiling

# ---------------------------------------------------------------------------
# Halo parameter priors
# ---------------------------------------------------------------------------
LOG10_MVIR_MIN   = 8.0
LOG10_MVIR_MAX   = 14.5
LOG10_C200_SIGMA = 0.11   # scatter around Dutton & Maccio concentration-mass relation

# Stellar mass-to-light ratio priors (log-Normal)
LOG_UPS_DISK_MU    = -0.6931471805599453    # ln(0.5)  ->  median Upsilon_disk = 0.5
LOG_UPS_DISK_SIGMA = 0.20                   # wider than v1 to allow data to constrain
LOG_UPS_BULGE_MU   = -0.35667494393873245   # ln(0.7)  ->  median Upsilon_bulge = 0.7
LOG_UPS_BULGE_SIGMA = 0.15

# ---------------------------------------------------------------------------
# Phase 1: V_flat -> M_halo NFW virial prior
# ---------------------------------------------------------------------------
# Derived via: V_max/V_200 = sqrt(0.216 * c200 / f(c200)) for typical c200 = 10
# f(c) = ln(1+c) - c/(1+c)
# Scatter accounts for halo-to-halo variance in c200 and V_max/V_flat ratio.
VFLAT_MVIR_PRIOR_SIGMA  = 0.35   # dex   (Klypin+2011: ~0.25 dex; we use 0.35 to be conservative)
VFLAT_C200_TYPICAL      = 10.0   # used only to set the V_max/V_200 conversion factor
VFLAT_MIN_KMS           = 5.0    # floor on V_flat to avoid log(0)

# ---------------------------------------------------------------------------
# Phase 2: Stellar-to-Halo Mass Relation (Moster+2013, z=0)
# ---------------------------------------------------------------------------
SMHM_LOG10_M1   = 11.590   # characteristic stellar mass [M_sun]
SMHM_N          = 0.0351   # normalisation
SMHM_BETA       = 1.376    # faint-end slope
SMHM_GAMMA      = 0.608    # massive-end slope

# The SMHM is only applied for galaxies with log10(M_star) >= SMHM_MSTAR_MIN_THR.
# Below this threshold the Moster+2013 relation extrapolates far outside its
# calibration range and the predicted Mvir is unphysically high (e.g. log10_Mvir~14
# for a dwarf with log10_Mstar=7.5).  Applying even a wide sigma on such a wrong
# mean would create a large spurious penalty on the physically correct Mvir~10.
# For dwarfs the vflat prior (Phase 1) is sufficient; SMHM is disabled by setting
# the per-galaxy mask to False.
#
# For reliable galaxies the scatter is:
#   log10_Mstar >= 9.5 : 0.20 dex  (Moster+2013 calibrated regime)
#   9.0 <= *    < 9.5  : 0.30 dex  (mild extrapolation)
SMHM_MSTAR_MIN_THR = 9.0    # below this: SMHM factor disabled entirely
SMHM_MSTAR_HI_THR  = 9.5    # above this: use SIGMA_HI
SMHM_SIGMA_HI      = 0.20   # reliable high-mass regime
SMHM_SIGMA_MID     = 0.30   # moderate extrapolation regime (9.0–9.5)

# Clip SMHM output to physical range
SMHM_MVIR_MIN_CLIP = 9.5
SMHM_MVIR_MAX_CLIP = 14.5

# Legacy aliases kept for backward-compat (not used in Phase 1+2 model)
SMHM_SIGMA_LO     = 0.50   # kept for older scripts only
SMHM_MSTAR_LO_THR = 9.0    # kept for older scripts only

# ---------------------------------------------------------------------------
# Composite-halo numerical settings  (unchanged from v1)
# ---------------------------------------------------------------------------
TRANSITION_SHARPNESS_K      = 3.0
NFW_REG_POWER               = 2.0
TRANSITION_RADIUS_FLOOR_KPC = 1e-4
TRANSITION_RADIUS_CEIL_FACTOR = 2.0
TRANSITION_SOFTMIN_POINTS   = 192
TRANSITION_SOFTMIN_BETA     = 12.0
INNER_RADIUS_FLOOR_KPC      = 1e-5
GRID_LOG_POINTS             = 256
GRID_LIN_POINTS             = 320
N_INTEGRATION_GRID          = GRID_LOG_POINTS + GRID_LIN_POINTS

# ---------------------------------------------------------------------------
# Sampler configurations
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SamplerConfig:
    n_warmup:      int
    n_samples:     int
    n_chains:      int
    target_accept: float
    max_tree_depth: int


SAMPLER_CONFIGS = {
    "pilot":   SamplerConfig(300,  300,  2, 0.95, 10),
    "pilot20": SamplerConfig(500,  500,  2, 0.95, 10),
    # full: 2 chains (will auto-run parallel on 2 GPUs if available, or
    # promoted to 4 sequential on single-GPU/CPU for robustness).
    "full":    SamplerConfig(1000, 2000, 2, 0.95, 11),
}

# ---------------------------------------------------------------------------
# Table 1 column aliases
# ---------------------------------------------------------------------------
TABLE1_REQUIRED_FIELDS = {
    "name":            ["galaxy", "name", "galaxy_name"],
    "inclination_deg": ["inc", "incl", "inclination"],
    "quality_flag":    ["q", "qual", "quality", "quality_flag"],
    "vflat":           ["vflat", "v_flat"],
}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def normalise_name(name: str) -> str:
    return name.strip().replace(" ", "").upper()

def normalise_name_set(names: list[str] | tuple[str, ...] | set[str]) -> set[str]:
    return {normalise_name(n) for n in names}

def sample_manifest_filename(output_dir: str | Path) -> Path:
    return Path(output_dir) / f"sample_manifest_{SAMPLE_NAME}.json"
