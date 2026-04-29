# Copyright (c) 2025 Regents of University of Michigan
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""
Regularization Analysis for MILP Weight Synthesis.

Sweeps over regularization configurations (fixed margin, soft max-margin, L1,
and combinations) and compares their train/test accuracy. Results are saved
to CSV and visualized as a comparison plot.

Note on timeouts: the MIP gap remains at ~100% throughout the solve (the LP
relaxation of the big-M formulation gives a very weak lower bound of 0), so
the solver NEVER proves optimality regardless of time. Best solutions are found
heuristically — most improvement happens within the first few hundred seconds.
All configs are compared under the same time budget, so this is a fair
relative comparison. The table marks (TL) next to each result that timed out.

With 12 configs:
    --milp_worklimit 300    ~1h total    fast exploration; catches most early improvement
    --milp_worklimit 1800   ~6h total    more improvement per config

Usage:
    python regularization_analysis.py --race Monza --train_years 2021 2022 2024 \
        --test_year 2025 --dnf remove --milp_worklimit 300
"""

import csv
import os
import sys
from datetime import datetime

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "src")))

from f1_utils.data_loaders import parse_arguments, set_formula
from f1_utils.lap_info_extractor import get_training_data
from f1_utils.visualization import plot_regularization_comparison

from solver import Solver  # NOQA
from utils.evaluation_metrics import get_accuracy  # NOQA
from utils.logging_config import get_logger, setup_logging, suppress_loggers  # NOQA

setup_logging(level="INFO", format_type="basic")
suppress_loggers("fastf1", "matplotlib", "PIL", level="WARNING")
logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Configurations to sweep
# Each entry: display name + Solver kwargs
# ---------------------------------------------------------------------------
CONFIGS = [
    {"name": "Baseline", "margin": 0.0, "lambda_margin": 0.0, "lambda_l1": 0.00},
    {"name": "SoftMargin-0.01", "margin": 0.0, "lambda_margin": 0.01, "lambda_l1": 0.00},
    {"name": "L1-0.05", "margin": 0.0, "lambda_margin": 0.0, "lambda_l1": 0.05},
    {"name": "SM-0.5+L1-0.05", "margin": 0.0, "lambda_margin": 0.5, "lambda_l1": 0.05},
]


def run_config(
    cfg, train_formula, train_inputs, train_prefs, test_data, test_prefs, worklimit, w_range
):
    """Run solver for one configuration, return result dict."""
    solver = Solver(
        verbose=True,
        warm_start=True,
        margin=cfg["margin"],
        lambda_margin=cfg["lambda_margin"],
        lambda_l1=cfg["lambda_l1"],
    )

    result = solver.solve(
        train_formula,
        train_inputs,
        train_prefs,
        worklimit=worklimit,
        w_range=w_range,
    )

    if result.status in ("infeasible", "timeout_nosoln"):
        logger.warning(f"  [{cfg['name']}] Solver status: {result.status} — skipping.")
        return None

    # Gurobi status 2=OPTIMAL, 9=TIME_LIMIT (expected given big-M LP relaxation weakness)
    if result.status == "9":
        logger.warning(f"  [{cfg['name']}] Time limit reached — returning best feasible solution.")

    train_accuracy = result.metrics["accuracy"]

    # Evaluate on test set (full laps)
    test_formula, test_inputs = set_formula(test_data)
    test_formula.set_weights_from_dict(result.weights)
    test_robustness = test_formula.robustness(test_inputs)
    test_accuracy = get_accuracy(test_robustness, test_prefs).item()

    return {
        "name": cfg["name"],
        "margin": cfg["margin"],
        "lambda_margin": cfg["lambda_margin"],
        "lambda_l1": cfg["lambda_l1"],
        "train_accuracy": train_accuracy,
        "test_accuracy": test_accuracy,
        "num_violations": result.num_violations,
        "status": result.status,
        "time_s": result.computation_time,
    }


def save_csv(records, path):
    if not records:
        return
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    logger.info(f"Results saved to {path}")


def _status_label(status: str) -> str:
    """Short label: OPT if optimal, TL if time limit (expected with big-M)."""
    return "OPT" if status == "2" else "TL "


def print_table(records):
    header = f"{'Config':<22} {'Train':>7} {'Test':>7} {'Gap':>7} {'Viols':>6} {'Time(s)':>8} {'Sol':>4}"
    logger.info("\n" + "=" * len(header))
    logger.info("REGULARIZATION ANALYSIS RESULTS")
    logger.info("=" * len(header))
    logger.info(header)
    logger.info("-" * len(header))
    for r in records:
        gap = r["train_accuracy"] - r["test_accuracy"]
        logger.info(
            f"{r['name']:<22} {100*r['train_accuracy']:>6.2f}% {100*r['test_accuracy']:>6.2f}% "
            f"{100*gap:>+6.2f}% {r['num_violations']:>6.0f} {r['time_s']:>8.1f} {_status_label(r['status']):>4}"
        )
    logger.info("=" * len(header))


def main():
    args = parse_arguments()
    dnf_removed = args.dnf == "remove"
    w_range = [-1, 1]
    results_dir = "./experiments/formula1/results"
    os.makedirs(results_dir, exist_ok=True)

    logger.info("Loading data...")
    train_data, train_prefs = get_training_data(args.train_years, args.race, dnf_removed)
    test_data, test_prefs = get_training_data([args.test_year], args.race, dnf_removed)
    logger.info(f"  Train: {len(train_prefs)} preferences | Test: {len(test_prefs)} preferences")

    records = []
    for i, cfg in enumerate(CONFIGS):
        logger.info(f"\n[{i+1}/{len(CONFIGS)}] Running: {cfg['name']}")

        # Fresh formula per config (weights are reset between runs)
        train_formula, train_inputs = set_formula(train_data)

        record = run_config(
            cfg,
            train_formula,
            train_inputs,
            train_prefs,
            test_data,
            test_prefs,
            args.milp_worklimit,
            w_range,
        )
        if record is not None:
            records.append(record)
            logger.info(
                f"  Train: {100*record['train_accuracy']:.2f}%  "
                f"Test: {100*record['test_accuracy']:.2f}%  "
                f"Gap: {100*(record['train_accuracy']-record['test_accuracy']):+.2f}%"
            )

    print_table(records)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    csv_path = f"{results_dir}/regularization_analysis_{args.race}_{args.dnf}_{timestamp}.csv"
    save_csv(records, csv_path)

    plot_regularization_comparison(
        records, save_path=f"{results_dir}/regularization_comparison_{args.race}_{args.dnf}.png"
    )


if __name__ == "__main__":
    main()
