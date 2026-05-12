"""Grid-sensitivity utility for the ULDM-SPARC pipeline.

Runs the Step 2 forward model on a small representative subset while varying
numerical resolution hyperparameters. This helps support the numerical
convergence argument in the paper.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_loader import get_batch_arrays, load_sparc
from model_spec import normalise_name_set, sample_manifest_filename

REPRESENTATIVE_GALAXIES = ["DDO154", "NGC0300", "NGC2403", "NGC2841", "IC4202"]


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


def _run_config(log_points: int, lin_points: int, softmin_points: int, batch, sparc):
    import jax
    import jax.numpy as jnp
    import model_spec
    import forward_model
    model_spec.GRID_LOG_POINTS = int(log_points)
    model_spec.GRID_LIN_POINTS = int(lin_points)
    model_spec.TRANSITION_SOFTMIN_POINTS = int(softmin_points)
    importlib.reload(forward_model)

    fn = forward_model.build_batched_forward_model(batch)
    names = list(batch["names"])
    ups_bul = np.array([0.7 if bool(sparc[n]["has_bulge"]) else 0.0 for n in names], dtype=np.float64)
    out = fn(
        jnp.array(batch["rad"], dtype=jnp.float64),
        jnp.array(batch["vgas"], dtype=jnp.float64),
        jnp.array(batch["vdisk"], dtype=jnp.float64),
        jnp.array(batch["vbul"], dtype=jnp.float64),
        jnp.array(batch["n_pts"], dtype=jnp.int32),
        jnp.array(-22.0, dtype=jnp.float64),
        jnp.array(1.0 / 3.0, dtype=jnp.float64),
        jnp.ones((batch["n_gal"],), dtype=jnp.float64) * 11.0,
        jnp.ones((batch["n_gal"],), dtype=jnp.float64) * 10.0,
        jnp.ones((batch["n_gal"],), dtype=jnp.float64) * 0.5,
        jnp.array(ups_bul, dtype=jnp.float64),
    )
    jax.block_until_ready(out)
    return np.asarray(out)


def main() -> None:
    parser = argparse.ArgumentParser(description="Check sensitivity to numerical grid settings.")
    parser.add_argument("--galaxy_txt", default="galaxy sample profile.txt")
    parser.add_argument("--rotmod_dir", default="Rotmod_LTG")
    parser.add_argument("--output_dir", default="Results/grid_sensitivity")
    parser.add_argument("--exclude_names", nargs="*", default=[])
    args = parser.parse_args()

    outdir = Path(args.output_dir)
    rotmod_dir = _resolve_rotmod_dir(args.rotmod_dir, outdir)
    sparc = load_sparc(args.galaxy_txt, str(rotmod_dir), verbose=False, manifest_path=sample_manifest_filename(outdir), exclude_names=normalise_name_set(args.exclude_names))
    subset = {n: sparc[n] for n in REPRESENTATIVE_GALAXIES if n in sparc}
    batch = get_batch_arrays(subset)

    configs = [
        (128, 160, 96),
        (256, 320, 192),
        (512, 640, 384),
    ]
    labels = [f"log{a}_lin{b}_soft{c}" for a, b, c in configs]
    outputs = [
        _run_config(a, b, c, batch, subset)
        for a, b, c in configs
    ]
    baseline = outputs[1]
    results = {"galaxies": list(batch["names"]), "configs": labels, "comparisons": {}}
    for label, arr in zip(labels, outputs):
        rel = np.abs(arr - baseline) / np.maximum(np.abs(baseline), 1.0)
        galaxy_max = {}
        for i, name in enumerate(batch["names"]):
            m = batch["mask"][i]
            galaxy_max[name] = float(np.max(rel[i][m]))
        results["comparisons"][label] = galaxy_max

    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "grid_sensitivity.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
