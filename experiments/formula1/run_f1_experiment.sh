#!/bin/bash

# Complete F1 Experiment Pipeline Runner
# This script runs the full F1 experiment workflow for both DNF variants

set -e  # Exit on any error

# ── Configuration ────────────────────────────────────────────────────────────
RACE="Monza"
TRAIN_YEARS="2021 2022 2024"
TEST_YEAR=2025
RS_REPEATS=1000
RS_SAMPLES=1000
MILP_WORKLIMIT=14400
PYTHON="${PYTHON:-python}"

RESULTS_DIR="./experiments/formula1/results"
mkdir -p "$RESULTS_DIR"
TIMESTAMP=$(date +'%Y%m%d_%H%M%S')

echo "================================================================================"
echo "Running Complete F1 Experiment Pipeline"
echo "Race:           $RACE"
echo "Training Years: $TRAIN_YEARS"
echo "Test Year:      $TEST_YEAR"
echo "MILP WorkLimit: ${MILP_WORKLIMIT}"
echo "RS Repeats:     $RS_REPEATS  |  RS Samples: $RS_SAMPLES"
echo ""

# ── Run for each DNF variant ──────────────────────────────────────────────────
for dnf in "remove" "keep"; do
# for dnf in "keep"; do
    LOG_FILE="$RESULTS_DIR/${RACE}_dnf_${dnf}_${TIMESTAMP}.log"

    echo ">>> Starting DNF=${dnf} (log: $LOG_FILE)"

    "$PYTHON" ./experiments/formula1/run_f1_experiment.py \
        --race "$RACE" \
        --train_years $TRAIN_YEARS \
        --test_year "$TEST_YEAR" \
        --dnf "$dnf" \
        --milp_worklimit "$MILP_WORKLIMIT" \
        --rs_repeats "$RS_REPEATS" \
        --rs_samples "$RS_SAMPLES" \
        --lambda_l1 0.2 \
        --formula_config v5 \
        --visualize \
        2>&1 | tee "$LOG_FILE"

    echo ">>> Finished DNF=${dnf}"
    echo ""
done

echo "All experiments completed!"
echo "Results saved in: $RESULTS_DIR"
echo "================================================================================"
