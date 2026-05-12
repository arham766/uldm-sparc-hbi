"""Step 1 — SPARC data loader (Phase 1+2 update).

New in this version
-------------------
* load_rotmod_file() now extracts SBdisk(r) from column 7 of the rotmod files
  and integrates it to obtain the total disk luminosity L_disk [L_sun].
  log10_L_disk is stored in each galaxy dict.

* load_sparc() copies vflat from the Table 1 metadata into the galaxy dict.

* get_batch_arrays() now returns two additional 1-D arrays:
    "vflat"        (n_gal,)  flat rotation velocity  [km/s]
    "log10_L_disk" (n_gal,)  log10 total disk luminosity [log10 L_sun]

These are consumed by numpyro_model_final.py to apply:
    Phase 1: V_flat -> M_halo NFW virial prior
    Phase 2: Stellar-to-Halo Mass Relation (SMHM) prior

All other interfaces (load_sparc, get_batch_arrays return keys) are preserved
so the orchestrator requires no changes.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from model_spec import (
    BULGE_VELOCITY_THRESHOLD,
    DATA_FILE_GLOB,
    EXCLUDE_QUALITY_FLAG,
    MAX_MEAN_ERRV,
    MIN_DATA_POINTS,
    MIN_INCLINATION_DEG,
    TABLE1_REQUIRED_FIELDS,
    normalise_name,
    normalise_name_set,
)


@dataclass(frozen=True)
class CutDecision:
    galaxy: str
    passed: bool
    reasons: list[str]


# ---------------------------------------------------------------------------
# Table 1 parsing
# ---------------------------------------------------------------------------

def _canonical_columns(columns: list[str]) -> dict[str, str]:
    normalized = {c: c.strip().lower().replace(" ", "_") for c in columns}
    out: dict[str, str] = {}
    for canonical, aliases in TABLE1_REQUIRED_FIELDS.items():
        for raw, norm in normalized.items():
            if norm in aliases:
                out[canonical] = raw
                break
        else:
            raise ValueError(
                f"Could not infer required Table 1 column '{canonical}'. "
                f"Available columns: {columns}"
            )
    return out


def _load_table1_cds_text(table1_path: Path) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for line in table1_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith(("Title:", "Authors:", "Table:", "Byte-by-byte",
                          "Bytes Format", "Note", "References")):
            continue
        if set(s) <= {"=", "-"}:
            continue
        toks = s.split()
        if len(toks) < 18:
            continue
        try:
            galaxy = toks[0]
            inc    = float(toks[5])
            vflat  = float(toks[15]) if toks[15] not in {"", "nan", "NaN"} else float("nan")
            q      = int(toks[17])
        except ValueError:
            continue
        rows.append({
            "name":            normalise_name(galaxy),
            "inclination_deg": inc,
            "quality_flag":    q,
            "vflat":           vflat,
        })
    if not rows:
        raise ValueError(f"Could not parse CDS-style Table 1 from {table1_path}")
    return (pd.DataFrame(rows)
              .drop_duplicates(subset=["name"], keep="first")
              .reset_index(drop=True))


def load_table1(table1_path: str | Path) -> pd.DataFrame:
    table1_path = Path(table1_path)
    if not table1_path.exists():
        raise FileNotFoundError(table1_path)
    try:
        df = pd.read_csv(table1_path, sep=r"\s+", comment="#", engine="python")
        colmap = _canonical_columns(list(df.columns))
        out = pd.DataFrame({
            "name":            df[colmap["name"]].astype(str).map(normalise_name),
            "inclination_deg": pd.to_numeric(df[colmap["inclination_deg"]], errors="raise"),
            "quality_flag":    pd.to_numeric(df[colmap["quality_flag"]], errors="raise").astype(int),
            "vflat":           pd.to_numeric(df[colmap["vflat"]], errors="coerce"),
        })
        return out.drop_duplicates(subset=["name"], keep="first").reset_index(drop=True)
    except Exception:
        return _load_table1_cds_text(table1_path)


# ---------------------------------------------------------------------------
# Rotmod file loading  (Phase 2: now also extracts SBdisk -> L_disk)
# ---------------------------------------------------------------------------

def _integrate_sb_disk(rad: np.ndarray, sb_disk: np.ndarray) -> float:
    """Integrate SBdisk(R) to obtain total disk luminosity.

    L_disk = 2*pi * integral  SB(R) * R  dR

    Parameters
    ----------
    rad     : radii in kpc  (sorted ascending)
    sb_disk : surface brightness in L_sun / pc^2

    Returns
    -------
    L_disk  : total disk luminosity in L_sun
              Returns a floor of 1e5 L_sun if the profile is all-zero.
    """
    if not np.any(sb_disk > 0):
        return 1e5  # floor: uninformative default for SMHM prior

    # L = 2*pi * int SB(R) * R dR,  R in kpc, SB in L_sun/pc^2
    # 1 kpc^2 = 1e6 pc^2
    integrand = 2.0 * np.pi * rad * sb_disk * 1.0e6   # L_sun per kpc
    # Trapezoidal rule (avoids scipy dependency inside JAX environment)
    dr      = np.diff(rad)
    avg_int = 0.5 * (integrand[:-1] + integrand[1:])
    L_disk  = float(np.sum(avg_int * dr))
    return max(L_disk, 1e5)


def load_rotmod_file(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    arr  = np.loadtxt(path, comments="#", ndmin=2)
    if arr.shape[1] < 6:
        raise ValueError(f"{path} has {arr.shape[1]} columns; expected ≥ 6")

    rad, vobs, errv, vgas, vdisk, vbul = (arr[:, i].astype(float) for i in range(6))
    order = np.argsort(rad)
    rad  = rad[order];  vobs = vobs[order];  errv = errv[order]
    vgas = vgas[order]; vdisk = vdisk[order]; vbul = vbul[order]

    # Phase 2: extract disk surface brightness (column 7 if present)
    if arr.shape[1] >= 7:
        sb_disk = arr[:, 6].astype(float)[order]
        L_disk  = _integrate_sb_disk(rad, sb_disk)
    else:
        L_disk  = 1e5   # fallback floor

    log10_L_disk = float(np.log10(max(L_disk, 1e5)))

    return {
        "name":         normalise_name(path.stem.replace("_rotmod", "")),
        "rad":          rad,
        "vobs":         vobs,
        "errv":         errv,
        "vgas":         vgas,
        "vdisk":        vdisk,
        "vbul":         vbul,
        "has_bulge":    bool(np.any(np.abs(vbul) > BULGE_VELOCITY_THRESHOLD)),
        "n_pts":        int(rad.size),
        "mean_errv":    float(np.mean(errv)),
        "r_max":        float(np.max(rad)),
        "log10_L_disk": log10_L_disk,   # NEW: used by SMHM prior in Phase 2
    }


# ---------------------------------------------------------------------------
# Sample cuts
# ---------------------------------------------------------------------------

def _cut_reasons(row: pd.Series, rot: dict[str, Any]) -> list[str]:
    reasons: list[str] = []
    if float(row["inclination_deg"]) < MIN_INCLINATION_DEG:
        reasons.append(f"inclination<{MIN_INCLINATION_DEG:g}")
    if int(row["quality_flag"]) == EXCLUDE_QUALITY_FLAG:
        reasons.append(f"quality_flag=={EXCLUDE_QUALITY_FLAG}")
    if int(rot["n_pts"]) < MIN_DATA_POINTS:
        reasons.append(f"n_pts<{MIN_DATA_POINTS}")
    if float(rot["mean_errv"]) >= MAX_MEAN_ERRV:
        reasons.append(f"mean_errv>={MAX_MEAN_ERRV:g}")
    return reasons


# ---------------------------------------------------------------------------
# Main loader
# ---------------------------------------------------------------------------

def load_sparc(
    table1_path:   str | Path,
    rotmod_dir:    str | Path,
    *,
    verbose:       bool = False,
    manifest_path: str | Path | None = None,
    exclude_names: Iterable[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Load the full SPARC dataset and apply quality cuts.

    Returns a dict  {galaxy_name: galaxy_dict}  where every galaxy_dict
    contains the fields produced by load_rotmod_file() PLUS:
        "inclination_deg" (float)
        "quality_flag"    (int)
        "vflat"           (float, km/s)  <- Phase 1
        "log10_L_disk"    (float)        <- Phase 2

    Parameters
    ----------
    table1_path   : path to the SPARC Table 1 metadata file
    rotmod_dir    : directory containing *_rotmod.dat files
    verbose       : print summary statistics
    manifest_path : if given, write a JSON manifest of included / rejected galaxies
    exclude_names : optional list of galaxy names to forcibly exclude
    """
    table1       = load_table1(table1_path)
    meta_by_name = {str(row["name"]): row for _, row in table1.iterrows()}

    rotmod_dir = Path(rotmod_dir)
    if not rotmod_dir.exists():
        raise FileNotFoundError(rotmod_dir)

    excluded = normalise_name_set(list(exclude_names or []))
    all_rot  = [load_rotmod_file(p) for p in sorted(rotmod_dir.glob(DATA_FILE_GLOB))]

    selected: dict[str, dict[str, Any]] = {}
    manifest: dict[str, Any] = {
        "n_table1_rows":  int(len(table1)),
        "n_rotmod_files": int(len(all_rot)),
        "excluded_names": sorted(excluded),
        "selected": [],
        "rejected": [],
    }

    for rot in all_rot:
        name = rot["name"]
        if name in excluded:
            manifest["rejected"].append(asdict(CutDecision(name, False, ["user_excluded"])))
            continue
        if name not in meta_by_name:
            manifest["rejected"].append(asdict(CutDecision(name, False, ["missing_from_table1"])))
            continue
        row     = meta_by_name[name]
        reasons = _cut_reasons(row, rot)
        if reasons:
            manifest["rejected"].append(asdict(CutDecision(name, False, reasons)))
            continue

        # Phase 1: attach vflat from Table 1 (NaN -> use r_max heuristic fallback)
        vflat_raw = float(row["vflat"]) if pd.notna(row["vflat"]) else float("nan")
        if np.isnan(vflat_raw) or vflat_raw < 5.0:
            # Fallback: use the last few observed velocities as a proxy
            vflat_fallback = float(np.mean(rot["vobs"][-3:]))
            vflat_val = max(vflat_fallback, 5.0)
        else:
            vflat_val = vflat_raw

        galaxy = {
            **rot,
            "name":            name,
            "inclination_deg": float(row["inclination_deg"]),
            "quality_flag":    int(row["quality_flag"]),
            "vflat":           vflat_val,       # Phase 1
            # log10_L_disk already in rot dict from load_rotmod_file (Phase 2)
        }
        selected[name] = galaxy
        manifest["selected"].append(name)

    if manifest_path is not None:
        manifest_file = Path(manifest_path)
        manifest_file.parent.mkdir(parents=True, exist_ok=True)
        manifest_file.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    if verbose:
        print(f"Loaded {len(all_rot)} rotation-curve files")
        print(f"Parsed  {len(table1)} Table 1 rows")
        print(f"Selected {len(selected)} galaxies after cuts")
        print(f"Rejected {len(manifest['rejected'])} galaxies")
        if excluded:
            print(f"User-excluded: {sorted(excluded)}")

    return selected


# ---------------------------------------------------------------------------
# Batch array builder  (Phase 1+2: adds vflat and log10_L_disk columns)
# ---------------------------------------------------------------------------

def get_batch_arrays(sparc_dict: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Pack the selected sample into padded NumPy arrays for JAX.

    New in Phase 1+2
    ----------------
    Returns two extra 1-D arrays (shape [n_gal]):
        "vflat"        : flat rotation velocity [km/s]
        "log10_L_disk" : log10 total disk luminosity [log10 L_sun]

    These are passed unchanged to the NumPyro model.
    """
    if not sparc_dict:
        raise ValueError("sparc_dict is empty")

    names  = sorted(sparc_dict)
    n_gal  = len(names)
    n_pts  = np.array([int(sparc_dict[n]["n_pts"]) for n in names], dtype=np.int32)
    n_max  = int(n_pts.max())

    def alloc() -> np.ndarray:
        return np.zeros((n_gal, n_max), dtype=np.float64)

    rad  = alloc(); vobs = alloc(); errv = alloc()
    vgas = alloc(); vdisk = alloc(); vbul = alloc()
    mask = np.zeros((n_gal, n_max), dtype=bool)

    # Phase 1+2: 1-D scalar arrays per galaxy
    vflat        = np.zeros(n_gal, dtype=np.float64)
    log10_L_disk = np.zeros(n_gal, dtype=np.float64)

    for i, name in enumerate(names):
        g = sparc_dict[name]
        n = int(g["n_pts"])
        rad[i, :n]  = g["rad"];   vobs[i, :n] = g["vobs"];  errv[i, :n] = g["errv"]
        vgas[i, :n] = g["vgas"];  vdisk[i,:n] = g["vdisk"]; vbul[i, :n] = g["vbul"]
        mask[i, :n] = True

        vflat[i]        = float(g.get("vflat",        50.0))
        log10_L_disk[i] = float(g.get("log10_L_disk",  8.0))

    return {
        # --- existing arrays (unchanged keys) ---
        "names":  names,
        "n_gal":  n_gal,
        "n_max":  n_max,
        "n_pts":  n_pts,
        "rad":    rad,
        "vobs":   vobs,
        "errv":   errv,
        "vgas":   vgas,
        "vdisk":  vdisk,
        "vbul":   vbul,
        "mask":   mask,
        # --- new Phase 1+2 arrays ---
        "vflat":        vflat,
        "log10_L_disk": log10_L_disk,
    }


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Load SPARC data and apply sample cuts.")
    parser.add_argument("table1_path")
    parser.add_argument("rotmod_dir")
    parser.add_argument("--manifest_path", default=None)
    parser.add_argument("--exclude_names", nargs="*", default=[])
    args = parser.parse_args()

    sparc = load_sparc(
        args.table1_path,
        args.rotmod_dir,
        verbose=True,
        manifest_path=args.manifest_path,
        exclude_names=args.exclude_names,
    )
    batch = get_batch_arrays(sparc)
    print(f"Batch arrays: n_gal={batch['n_gal']}, n_max={batch['n_max']}")
    print(f"V_flat range: {batch['vflat'].min():.1f} - {batch['vflat'].max():.1f} km/s")
    print(f"log10(L_disk) range: {batch['log10_L_disk'].min():.2f} - {batch['log10_L_disk'].max():.2f}")
