#!/usr/bin/env python3
# Copyright (c) 2025 Regents of University of Michigan
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""
Robotics Trajectory Synthesis Experiment

This script runs the robotics experiment workflow including:
1. Loading robot trajectory and preference data
2. Learning WSTL weights from preferences
3. Synthesizing trajectories with learned weights
4. Visualizing and comparing results

Usage:
    python run_robotics_experiment.py --visualize
"""

import argparse
import os
import sys
from datetime import datetime

import numpy as np

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "src")))

from pywstl.signals import Signal  # NOQA

from solver import Solver  # NOQA
from utils.evaluation_metrics import get_accuracy  # NOQA
from utils.logging_config import get_logger, setup_logging  # NOQA

setup_logging(format_type="detailed", level="INFO")
logger = get_logger(__name__)

from robotics_utils.data_loaders import (  # NOQA
    load_preferences,
    load_trajectories,
    set_formula,
    set_signals,
)
from robotics_utils.trajectory_synthesis import synthesize_trajectory  # NOQA
from robotics_utils.trajectory_visualization import visualize_simulation  # NOQA


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Run robotics trajectory synthesis experiment")
    parser.add_argument(
        "--trajectory_file",
        type=str,
        default="./data/robot_data/robot_trajectories.pkl",
        help="Path to robot trajectory data file",
    )
    parser.add_argument(
        "--preference_file",
        type=str,
        default="./data/robot_data/robot_preferences1.pkl",
        help="Path to preference data file",
    )
    parser.add_argument(
        "--worklimit", type=int, default=3600, help="Deterministic work limit for MILP solver"
    )

    parser.add_argument("--visualize", action="store_true", help="Generate visualizations")
    parser.add_argument("--seed", type=int, default=2026, help="Random seed for reproducibility")
    return parser.parse_args()


def robot_experiment(formula, signals, preference_data, worklimit):
    """
    Run the robot experiment with given formula, signals, and preference data.

    Args:
        formula: WSTL formula
        signals: Signal data
        preference_data: List of preference tuples (i, j, preference)
        worklimit: Deterministic work limit for MILP solver

    Returns:
        Solver results object
    """
    logger.info(f"Running MILP optimization with {len(preference_data)} preferences...")

    solver = Solver(warm_start=True, verbose=2)
    results = solver.solve(
        formula,
        signals,
        preference_data,
        worklimit=worklimit,
    )

    # Compute STL robustness (uniform weights)
    formula.set_weights(signals)
    stl_robustness = formula.robustness(signals)
    logger.info(f"STL robustness: {stl_robustness.flatten()}")

    # Compute WSTL robustness (learned weights)
    formula.set_weights_from_dict(results.weights)
    wstl_robustness = formula.robustness(signals)
    logger.info(f"WSTL robustness: {wstl_robustness.flatten()}")

    stl_accuracy = get_accuracy(stl_robustness, preference_data)
    wstl_accuracy = get_accuracy(wstl_robustness, preference_data)

    logger.info(f"STL Accuracy: {float(stl_accuracy):.2%}")
    logger.info(f"WSTL Accuracy: {float(wstl_accuracy):.2%}")
    return results


def main():
    """Main execution function."""
    args = parse_arguments()

    # Print header
    logger.info("\n" + "=" * 80)
    logger.info("ROBOTICS TRAJECTORY SYNTHESIS EXPERIMENT")
    logger.info("=" * 80)
    logger.info(f"Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"Trajectory File: {args.trajectory_file}")
    logger.info(f"Preference File: {args.preference_file}")
    logger.info(f"Random Seed: {args.seed}")
    logger.info("=" * 80 + "\n")

    # Load data
    logger.info("Loading trajectory and preference data...")
    trajectories = load_trajectories(args.trajectory_file)
    logger.info(
        f"  Loaded {trajectories.shape[0]} trajectories, {trajectories.shape[1]} timesteps"
    )

    # Create signals from trajectory data
    x = Signal("x", trajectories[:, :, 0])
    y = Signal("y", trajectories[:, :, 1])

    # Load preferences
    preference_data = load_preferences(args.preference_file)
    logger.info(f"  Loaded {len(preference_data)} preference comparisons")
    logger.info("")

    # Create preference variations for analysis
    logger.info("Creating preference variations for analysis...")

    # Variation 1: Original preferences
    preference_data_original = preference_data.copy()

    # Variation 2: Flip one preference
    preference_data_variant1 = preference_data.copy()
    preference_data_variant1[2] = list(preference_data_variant1[2])
    preference_data_variant1[2][2] = abs(1 - preference_data_variant1[2][2])
    logger.info(f"  Variant 1: Flipped preference {2}")

    # Variation 3: Reverse all preferences
    preference_data_variant2 = []
    for i, (i1, i2, pref) in enumerate(preference_data):
        preference_data_variant2.append((i1, i2, abs(1 - pref)))
    logger.info("  Variant 2: Reversed all preferences")

    preferences = [
        ("Original", preference_data_original),
        ("Variant 1 (1 flip)", preference_data_variant1),
        ("Variant 2 (all reversed)", preference_data_variant2),
    ]
    logger.info("")

    # Run experiments for each preference variant
    synthesized_trajectories = []

    for name, pd in preferences:
        logger.info("=" * 80)
        logger.info(f"Experiment: {name}")
        logger.info("=" * 80)

        # Set up formula and signals
        formula = set_formula(x, y)
        signals = set_signals(x, y)

        # Set random seed
        np.random.seed(args.seed)

        # Run optimization
        result = robot_experiment(formula, signals, pd, args.worklimit)

        # Synthesize trajectory with learned weights
        logger.info("Synthesizing trajectory with learned weights...")
        trajectory = synthesize_trajectory(result.weights)
        synthesized_trajectories.append(trajectory)

        logger.info(f"Experiment '{name}' completed!")
        logger.info("")

    # Create output directory
    results_dir = "./experiments/robotics/results"
    os.makedirs(results_dir, exist_ok=True)

    np.save(f"{results_dir}/synthesized_trajectories.npy", synthesized_trajectories)

    # Generate visualizations
    if args.visualize:
        logger.info("=" * 80)
        logger.info("Generating Visualizations")
        logger.info("=" * 80)

        output_file = os.path.join(results_dir, "generated_trajectories.pdf")
        visualize_simulation(synthesized_trajectories, output_file)
        logger.info(f"Saved visualization to: {output_file}")
        logger.info("")

    # Final message
    logger.info("=" * 80)
    logger.info("Experiment completed successfully!")
    logger.info(f"End Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"Results saved in: {results_dir}")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()
