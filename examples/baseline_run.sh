#!/usr/bin/env bash
# =============================================================================
# baseline_run.sh
#
# Run the headline free-alpha production inference on the 106-galaxy
# SPARC sample. Wall time on 2x RTX 4090: about 20 minutes.
#
# Prerequisites:
#   - JAX with CUDA support installed
#   - Rotmod_LTG/ and "galaxy sample profile.txt" in the working directory
# =============================================================================
set -e

export CUDA_VISIBLE_DEVICES=0,1
export XLA_PYTHON_CLIENT_PREALLOCATE=false

OUTPUT_DIR="Results/baseline_$(date +%Y%m%d_%H%M)"
mkdir -p "$OUTPUT_DIR"

echo "=== Baseline free-alpha inference ==="
echo "Output: $OUTPUT_DIR"
echo "Started: $(date)"

python src/orchestrator.py \
    --run full \
    --output_dir "$OUTPUT_DIR" \
    2>&1 | tee "$OUTPUT_DIR/run.log"

echo ""
echo "=== Done: $(date) ==="
echo "Output files in $OUTPUT_DIR"
ls -la "$OUTPUT_DIR"
