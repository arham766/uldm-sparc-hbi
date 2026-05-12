"""Posterior-predictive summary utility for the ULDM-SPARC pipeline.

Loads saved samples, computes posterior-mean predictions for selected galaxies,
and writes a CSV/JSON summary with RMSE and reduced chi-square values.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_loader import get_batch_arrays, load_sparc
from forward_model import build_batched_forward_model
from likelihood import reduced_chi2
from model_spec import normalise_name_set, sample_manifest_filename


def _resolve_rotmod_dir(rotmod_arg: str, output_dir: Path) -> Path:
    import zipfile
    candidate = Path(rotmod_arg)
    if candidate.exists() and candidate.is_dir():
        return candidate
    if candidate.exists() and candidate.is_file() and candidate.suffix.lower() == ".zip":
        zip_path = candidate
    else:
        search_dirs = [candidate.parent if str(candidate.parent) != "." else Path.cwd(), Path("/mnt/data")]
        zip_path = None
        for base in search_dirs:
            if not base.exists():
                continue
            matches = sorted(base.glob(candidate.name + "*.zip"))
            if matches:
                zip_path = matches[0]
                break
        if zip_path is None:
            raise FileNotFoundError(f"Could not find rotmod directory or matching zip for: {rotmod_arg}")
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Posterior-predictive summary from saved samples.")
    parser.add_argument("samples_file")
    parser.add_argument("--galaxy_txt", default="galaxy sample profile.txt")
    parser.add_argument("--rotmod_dir", default="Rotmod_LTG")
    parser.add_argument("--output_dir", default="Results/posterior_predictive")
    parser.add_argument("--galaxies", nargs="*", default=[])
    parser.add_argument("--exclude_names", nargs="*", default=[])
    args = parser.parse_args()

    outdir = Path(args.output_dir)
    rotmod_dir = _resolve_rotmod_dir(args.rotmod_dir, outdir)
    samples = np.load(args.samples_file, allow_pickle=True)
    galaxy_names = [str(x) for x in samples["galaxy_names"]]

    sparc = load_sparc(args.galaxy_txt, str(rotmod_dir), verbose=False, manifest_path=sample_manifest_filename(outdir), exclude_names=normalise_name_set(args.exclude_names))
    if args.galaxies:
        keep = [g.strip().upper() for g in args.galaxies]
    else:
        keep = galaxy_names[: min(12, len(galaxy_names))]
    subset = {n: sparc[n] for n in keep if n in sparc}
    batch = get_batch_arrays(subset)

    idx_map = {name: i for i, name in enumerate(galaxy_names)}
    flat_idx = [idx_map[n] for n in batch["names"]]
    log10_mphi = float(np.mean(samples["log10_mphi"]))
    alpha = float(np.mean(samples["alpha"])) if "alpha" in samples.files else 1.0 / 3.0
    log10_Mvir = np.mean(samples["log10_Mvir"], axis=0)[flat_idx]
    log10_c200 = np.mean(samples["log10_c200"], axis=0)[flat_idx]
    log_Ups_disk = np.mean(samples["log_Ups_disk"], axis=0)[flat_idx]
    c200 = 10.0 ** log10_c200
    ups_disk = np.exp(log_Ups_disk)

    ups_bul = np.zeros((len(batch["names"]),), dtype=np.float64)
    if "log_Ups_bul" in samples.files and samples["log_Ups_bul"].size > 0:
        bulge_names = [n for n in batch["names"] if bool(subset[n]["has_bulge"])]
        bulge_means = np.exp(np.mean(samples["log_Ups_bul"], axis=0))
        for val, name in zip(bulge_means, bulge_names):
            ups_bul[list(batch["names"]).index(name)] = float(val)

    import jax
    import jax.numpy as jnp
    fn = build_batched_forward_model(batch)
    vmod = fn(
        jnp.array(batch["rad"], dtype=jnp.float64),
        jnp.array(batch["vgas"], dtype=jnp.float64),
        jnp.array(batch["vdisk"], dtype=jnp.float64),
        jnp.array(batch["vbul"], dtype=jnp.float64),
        jnp.array(batch["n_pts"], dtype=jnp.int32),
        jnp.array(log10_mphi, dtype=jnp.float64),
        jnp.array(alpha, dtype=jnp.float64),
        jnp.array(log10_Mvir, dtype=jnp.float64),
        jnp.array(c200, dtype=jnp.float64),
        jnp.array(ups_disk, dtype=jnp.float64),
        jnp.array(ups_bul, dtype=jnp.float64),
    )
    jax.block_until_ready(vmod)
    vmod = np.asarray(vmod)

    outdir.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, name in enumerate(batch["names"]):
        mask = batch["mask"][i]
        rmse = float(np.sqrt(np.mean((batch["vobs"][i][mask] - vmod[i][mask]) ** 2)))
        chi2 = reduced_chi2(batch["vobs"][i], vmod[i], batch["errv"][i], mask, n_params=4)
        rows.append({
            "galaxy": name,
            "rmse_kms": rmse,
            "reduced_chi2": chi2,
            "n_pts": int(batch["n_pts"][i]),
        })

    with (outdir / "posterior_predictive_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    (outdir / "posterior_predictive_summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
