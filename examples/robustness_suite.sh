#!/usr/bin/env bash
# =============================================================================
# robustness_suite.sh
#
# Run the three minimum robustness tests for the published paper:
#   1. Drop UGC06787 (highest R^2-attribution galaxy)
#   2. Drop top-3 R^2-attribution galaxies
#   3. Widen the high-mass SMHM prior from 0.20 to 0.30 dex
#
# Wall time on 2x RTX 4090: about 70 minutes total.
# =============================================================================
set -e

export CUDA_VISIBLE_DEVICES=0,1
export XLA_PYTHON_CLIENT_PREALLOCATE=false

BASE="Results/robustness_$(date +%Y%m%d_%H%M)"
mkdir -p "$BASE"

# -----------------------------------------------------------------------------
# Test 1: drop UGC06787
# -----------------------------------------------------------------------------
echo "=== TEST 1: drop UGC06787 ==="
python src/orchestrator.py \
    --run full \
    --output_dir "$BASE/drop_UGC06787" \
    --exclude_names UGC06787 \
    2>&1 | tee "$BASE/drop_UGC06787.log"

# -----------------------------------------------------------------------------
# Test 2: drop top-3 R^2 galaxies
# -----------------------------------------------------------------------------
echo ""
echo "=== TEST 2: drop top-3 ==="
python src/orchestrator.py \
    --run full \
    --output_dir "$BASE/drop_top3" \
    --exclude_names UGC06787 IC2574 ESO563-G021 \
    2>&1 | tee "$BASE/drop_top3.log"

# -----------------------------------------------------------------------------
# Test 3: widened SMHM prior
# -----------------------------------------------------------------------------
echo ""
echo "=== TEST 3: SMHM 0.20 -> 0.30 dex ==="

# Patch model_spec.py
cp src/model_spec.py src/model_spec.py.SMHM_BACKUP
sed -i 's/SMHM_SIGMA_HI\s*=\s*0\.20/SMHM_SIGMA_HI      = 0.30/' src/model_spec.py
grep "SMHM_SIGMA_HI" src/model_spec.py | head -1
rm -rf __pycache__ src/__pycache__

python src/orchestrator.py \
    --run full \
    --output_dir "$BASE/smhm_030" \
    2>&1 | tee "$BASE/smhm_030.log"

# Revert
mv src/model_spec.py.SMHM_BACKUP src/model_spec.py
rm -rf __pycache__ src/__pycache__
echo "model_spec.py reverted to SMHM_SIGMA_HI = 0.20"

echo ""
echo "=== Robustness suite complete: $(date) ==="
echo "Outputs in $BASE/"
ls -la "$BASE"
