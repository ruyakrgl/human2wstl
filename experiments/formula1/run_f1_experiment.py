#!/usr/bin/env python3
# Copyright (c) 2025 Regents of University of Michigan
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""
Complete Formula 1 Experiment Pipeline

This script runs the complete F1 experiment workflow including:
1. Data loading and setup
2. Random Sampling baseline
3. MILP optimization
4. Visualization and comparison
5. Results reporting

Usage:
    python run_complete_f1_experiment.py --race Monza --train_years 2021 2022 2024 --test_year 2025 --dnf remove
"""

import os
import sys
from datetime import datetime

import numpy as np

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "src")))

from f1_utils.data_loaders import FORMULA_CONFIGS, parse_arguments, set_formula
from f1_utils.lap_info_extractor import get_training_data
from f1_utils.visualization import plot_runtime_prediction_single
from random_sampling import random_sample

from solver import Solver  # NOQA
from utils.evaluation_metrics import get_accuracy  # NOQA
from utils.logging_config import get_logger, setup_logging, suppress_loggers  # NOQA

# Setup logging
setup_logging(level="INFO", format_type="detailed")
suppress_loggers("fastf1", "matplotlib", "PIL", level="WARNING")
logger = get_logger(__name__)


def run_random_sampling(args, train_data, train_prefs, test_data, test_prefs, fcfg):
    """
    Run Random Sampling baseline.

    Returns:
        dict: Results including accuracies and best weights
    """
    logger.info("=" * 80)
    logger.info("STEP 1: Random Sampling Baseline")
    logger.info("=" * 80)

    K = args.rs_repeats
    S = args.rs_samples

    logger.info(f"Configuration: {K} repeats, {S} samples per repeat")

    np.random.seed(2026)  # set seed for reproducibility
    rs_results = random_sample(train_data, train_prefs, test_data, test_prefs, K, S, fcfg)

    logger.info(f"\nRandom Sampling Results (over {K} repeats):")
    logger.info(
        f"  Training: {100*rs_results['train_mean']:.2f}% ± {100*rs_results['train_std']:.2f}%"
    )
    logger.info(
        f"  Test:     {100*rs_results['test_mean']:.2f}% ± {100*rs_results['test_std']:.2f}%"
    )

    return rs_results


def run_milp_optimization(args, train_data, train_prefs, test_data, test_prefs, fcfg):
    """
    Run MILP optimization.

    Returns:
        dict: Results including weights, accuracies, and robustness values
    """
    logger.info("=" * 80)
    logger.info("STEP 2: MILP Optimization")
    logger.info("=" * 80)

    logger.info(
        f"Configuration: WorkLimit={args.milp_worklimit}, warm_start=True, "
        f"margin={args.milp_margin}, lambda_margin={args.lambda_margin}, lambda_l1={args.lambda_l1}"
    )

    # Setup training
    train_formula, train_inputs = set_formula(
        train_data, lb_lap=fcfg["lb_lap"], sc_gate_dtl=fcfg["sc_gate_dtl"], fix_pit=fcfg["fix_pit"]
    )

    # Create solver and solve
    solver = Solver(
        verbose=2,
        warm_start=True,
        margin=args.milp_margin,
        lambda_margin=args.lambda_margin,
        lambda_l1=args.lambda_l1,
    )

    logger.info("Starting MILP optimization...")
    train_results = solver.solve(
        train_formula,
        train_inputs,
        train_prefs,
        worklimit=args.milp_worklimit,
        w_range=[-1, 1],
    )

    train_accuracy = 1 - train_results.num_violations / len(train_prefs)
    logger.info("\nMILP Training Results:")
    logger.info(f"  Training Accuracy: {100*train_accuracy:.2f}%")
    logger.info(f"  Violations: {train_results.num_violations}/{len(train_prefs)}")

    # Test on test set with increasing lap observations
    logger.info("\nEvaluating on test set with varying lap observations...")
    test_accuracies = []
    test_robustness_all = []

    max_laps = test_data.lap_no.shape[1]

    for T in range(1, max_laps + 1):
        test_formula, test_inputs = set_formula(
            test_data,
            T,
            lb_lap=fcfg["lb_lap"],
            sc_gate_dtl=fcfg["sc_gate_dtl"],
            fix_pit=fcfg["fix_pit"],
        )
        test_formula.set_weights_from_dict(train_results.weights)
        test_robustness = test_formula.robustness(test_inputs)
        test_accuracy = get_accuracy(test_robustness, test_prefs).item()

        test_accuracies.append(test_accuracy)
        test_robustness_all.append(test_robustness.flatten())

        if T % 10 == 0 or T == 1:
            logger.info(f"  Lap {T:2d}: Test Accuracy = {100*test_accuracy:.2f}%")

    final_test_accuracy = test_accuracies[-1]
    logger.info(f"\nFinal Test Accuracy (all laps): {100*final_test_accuracy:.2f}%")

    # Save results
    results_dir = "./experiments/formula1/results"
    os.makedirs(results_dir, exist_ok=True)

    np.save(f"{results_dir}/MILP_weights_{args.dnf}_dnf.npy", train_results.weights)
    np.save(f"{results_dir}/MILP_test_accuracies_{args.dnf}_dnf.npy", test_accuracies)
    np.save(f"{results_dir}/MILP_test_robustness_{args.dnf}_dnf.npy", test_robustness_all)

    return {
        "weights": train_results.weights,
        "train_accuracy": train_accuracy,
        "test_accuracies": test_accuracies,
        "final_test_accuracy": final_test_accuracy,
        "test_robustness": test_robustness_all,
        "num_violations": train_results.num_violations,
    }


def generate_comparison_report(args, rs_results, milp_results):
    """Generate and display comparison report."""
    logger.info("=" * 80)
    logger.info("STEP 3: Results Comparison")
    logger.info("=" * 80)

    logger.info("\n" + "=" * 60)
    logger.info("FINAL RESULTS SUMMARY")
    logger.info("=" * 60)

    logger.info("\nExperiment Configuration:")
    logger.info(f"  Race: {args.race}")
    logger.info(f"  Training Years: {args.train_years}")
    logger.info(f"  Test Year: {args.test_year}")
    logger.info(f"  DNF Handling: {args.dnf}")

    logger.info(f"\n{'Method':<20} {'Train Acc':<15} {'Test Acc':<15} {'Improvement'}")
    logger.info("-" * 65)

    if rs_results:
        rs_train = rs_results["train_mean"]
        rs_test = rs_results["test_mean"]
        rs_train_std = rs_results["train_std"]
        rs_test_std = rs_results["test_std"]
        logger.info(
            f"{'Random Sampling':<20} {100*rs_train:>5.2f}% ± {100*rs_train_std:>4.2f}% "
            f"{100*rs_test:>5.2f}% ± {100*rs_test_std:>4.2f}%  {'Baseline'}"
        )

    if milp_results:
        milp_train = milp_results["train_accuracy"]
        milp_test = milp_results["final_test_accuracy"]

        improvement_str = ""
        if rs_results:
            train_improv = ((milp_train - rs_train) / rs_train) * 100
            test_improv = ((milp_test - rs_test) / rs_test) * 100
            improvement_str = f"+{train_improv:.1f}% / +{test_improv:.1f}%"

        logger.info(
            f"{'MILP Optimization':<20} {100*milp_train:>14.2f}% "
            f"{100*milp_test:>14.2f}%  {improvement_str}"
        )

    logger.info("-" * 65)

    # Additional metrics
    if milp_results:
        logger.info("\nMILP Additional Metrics:")
        logger.info(f"  Constraint Violations: {milp_results['num_violations']}")
        logger.info(
            f"  Test Accuracy Range: {100*min(milp_results['test_accuracies']):.2f}% - {100*max(milp_results['test_accuracies']):.2f}%"
        )

    logger.info("\n" + "=" * 60)


def generate_visualizations(args, milp_results):
    """Generate visualization plots."""
    logger.info("=" * 80)
    logger.info("STEP 4: Generating Visualizations")
    logger.info("=" * 80)

    args.test_year
    args.race
    args.dnf

    dnf = "DNF_removed" if args.dnf == "remove" else "DNF_kept"
    robs = np.array(milp_results["test_robustness"])
    agreements = milp_results["test_accuracies"]

    try:
        # Plot test accuracy vs lap number
        plot_runtime_prediction_single(dnf, robs, agreements)
        logger.info("Visualizations completed!")

    except Exception as e:
        logger.warning(f"Could not generate all visualizations: {e}")


def main():
    """Main execution function."""
    args = parse_arguments()

    # Print header
    logger.info("\n" + "=" * 80)
    logger.info("FORMULA 1 COMPLETE EXPERIMENT PIPELINE")
    logger.info("=" * 80)
    logger.info(f"Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"Race: {args.race}")
    logger.info(f"Training Years: {', '.join(map(str, args.train_years))}")
    logger.info(f"Test Year: {args.test_year}")
    logger.info(f"DNF Handling: {args.dnf}")
    logger.info("=" * 80 + "\n")

    # Set random seed for reproducibility
    np.random.seed(0)

    # Load data
    logger.info("Loading training and test data...")
    dnf_removed = args.dnf == "remove"
    fcfg = FORMULA_CONFIGS[args.formula_config]
    logger.info(f"Formula config: {args.formula_config} → {fcfg}")

    train_data, train_prefs = get_training_data(
        args.train_years, args.race, dnf_removed, fcfg["cumulative_dtl"]
    )
    test_data, test_prefs = get_training_data(
        [args.test_year], args.race, dnf_removed, fcfg["cumulative_dtl"]
    )

    logger.info(
        f"  Training data: {train_data.lap_no.shape[0]} drivers, {train_data.lap_no.shape[1]} laps"
    )
    logger.info(f"  Training preferences: {len(train_prefs)} comparisons")
    logger.info(
        f"  Test data: {test_data.lap_no.shape[0]} drivers, {test_data.lap_no.shape[1]} laps"
    )
    logger.info(f"  Test preferences: {len(test_prefs)} comparisons")
    logger.info("")

    # Run experiments
    rs_results = run_random_sampling(args, train_data, train_prefs, test_data, test_prefs, fcfg)
    logger.info("")

    milp_results = run_milp_optimization(
        args, train_data, train_prefs, test_data, test_prefs, fcfg
    )
    logger.info("")

    # Generate comparison report
    generate_comparison_report(args, rs_results, milp_results)
    logger.info("")

    # Generate visualizations
    if args.visualize:
        generate_visualizations(args, milp_results)
        logger.info("")

    # Final message
    logger.info("=" * 80)
    logger.info("Experiment completed successfully!")
    logger.info(f"End Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info("Results saved in: ./experiments/formula1/results/")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()
