#!/usr/bin/env python3
# Copyright (c) 2025 Regents of University of Michigan
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""
Random-sampling ablation study for v5 sub-formulas.

Drops each sub-formula from v5 one at a time and measures the resulting
train/test accuracy via random sampling.  The sub-formula with the largest
*drop in test accuracy* (relative to the full v5 baseline) is considered
the most effective; the one with the smallest drop is least effective.

Usage:
    python experiments/formula1/rs_ablation.py --dnf remove
    python experiments/formula1/rs_ablation.py --dnf keep
    python experiments/formula1/rs_ablation.py --dnf remove keep
"""

import argparse
import os
import sys

import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "src")))

from f1_utils.data_loaders import set_signals  # NOQA
from f1_utils.lap_info_extractor import get_training_data  # NOQA
from pywstl.signals import Signal  # NOQA

import wstlgp as wgp  # NOQA
from utils.evaluation_metrics import get_accuracy  # NOQA
from utils.logging_config import get_logger, setup_logging, suppress_loggers  # NOQA

setup_logging(level="INFO", format_type="basic")
suppress_loggers("fastf1", "matplotlib", "PIL", level="WARNING")
logger = get_logger(__name__)

RACE = "Monza"
TRAIN_YEARS = [2021, 2022, 2024]
TEST_YEAR = 2025

# v5 settings
LB = -0.01
UB = 1.01


def build_formula_v5_ablate(data, T=None, drop=None):
    """
    Build the v5 formula, optionally dropping one sub-formula.

    Parameters
    ----------
    data  : F1data object
    T     : optional lap-horizon (int or None → all laps)
    drop  : one of None, 'init_pos', 'lap', 'times', 'dtl', 'pit'
            None means full v5 (no ablation).
    """
    (
        lap_no,
        position,
        normalized_lap_times,
        pit_times,
        _delta_lap_times,
        safety_car,
        delta_to_lead,
    ) = set_signals(data, T)

    # Separate SafetyCar signals to avoid pywstl weight-name disambiguation bug
    sc_data = data.safety_car[:, :T] if T is not None else data.safety_car
    safety_car_dtl = Signal("SafetyCarDTL", sc_data)

    # Sub-formulas (same as v5 in set_formula)
    formula_init_pos = wgp.Always(wgp.LessThan(position, UB), [0, 1])
    inp_init_pos = position

    formula_lap = wgp.Eventually(wgp.GreaterThan(lap_no, LB))
    inp_lap = lap_no

    formula_times = wgp.Always(
        wgp.Or(wgp.GreaterThan(safety_car, LB), wgp.LessThan(normalized_lap_times, UB))
    )
    inp_times = (safety_car, normalized_lap_times)

    formula_dtl = wgp.Always(
        wgp.Or(wgp.GreaterThan(safety_car_dtl, LB), wgp.LessThan(delta_to_lead, UB))
    )
    inp_dtl = (safety_car_dtl, delta_to_lead)

    # Trivially-satisfied pit (v5 default, fix_pit=False)
    formula_pit = wgp.Always(wgp.Or(wgp.LessThan(pit_times, LB), wgp.LessThan(pit_times, UB)))
    inp_pit = (pit_times, pit_times)

    all_parts = [
        ("init_pos", formula_init_pos, inp_init_pos),
        ("lap", formula_lap, inp_lap),
        ("times", formula_times, inp_times),
        ("dtl", formula_dtl, inp_dtl),
        ("pit", formula_pit, inp_pit),
    ]

    active = [(f, inp) for name, f, inp in all_parts if name != drop]

    # Build left-associative And-chain
    formula = active[0][0]
    inputs = active[0][1]
    for f, inp in active[1:]:
        formula = wgp.And(formula, f)
        inputs = (inputs, inp)

    return formula, inputs


def run_rs_variant(train_data, test_data, train_prefs, test_prefs, K, S, drop=None):
    """Run random sampling for one formula variant and return (means, stds)."""
    np.random.seed(2026)
    accuracies = []

    for k in range(K):
        train_formula, train_inputs = build_formula_v5_ablate(train_data, drop=drop)
        test_formula, test_inputs = build_formula_v5_ablate(test_data, drop=drop)

        train_formula.set_weights(
            train_inputs, no_samples=S, w_range=[np.exp(-1), np.exp(1)], random=True
        )

        robustness = train_formula.robustness(train_inputs)
        sample_accs = get_accuracy(robustness, train_prefs)
        id_best = int(np.argmax(sample_accs))
        train_acc = float(sample_accs[id_best])

        weights = {key: train_formula.weights[key][:, id_best] for key in train_formula.weights}
        test_formula.set_weights_from_dict(weights)
        test_rob = test_formula.robustness(test_inputs)
        test_acc = float(get_accuracy(test_rob, test_prefs).item())

        accuracies.append([train_acc, test_acc])
        if k % 100 == 0 and k > 0:
            logger.info(f"    {100 * k / K:.0f}% done")

    arr = np.array(accuracies)
    return arr.mean(axis=0), arr.std(axis=0)


def run_ablation(dnf: str, K: int, S: int):
    dnf_removed = dnf == "remove"
    logger.info(f"\n{'=' * 70}")
    logger.info(f"RS Ablation  |  dnf={dnf}  |  K={K}  |  S={S}")
    logger.info(f"{'=' * 70}")

    train_data, train_prefs = get_training_data(
        TRAIN_YEARS, RACE, dnf_removed, cumulative_dtl=True
    )
    test_data, test_prefs = get_training_data([TEST_YEAR], RACE, dnf_removed, cumulative_dtl=True)

    variants = [
        (None, "v5 (full baseline)"),
        ("init_pos", "v5 − init_pos"),
        ("lap", "v5 − lap"),
        ("times", "v5 − times"),
        ("dtl", "v5 − dtl"),
        ("pit", "v5 − pit"),
    ]

    all_results = []
    for drop, label in variants:
        logger.info(f"\n  [{label}]")
        means, stds = run_rs_variant(
            train_data, test_data, train_prefs, test_prefs, K, S, drop=drop
        )
        all_results.append((label, means, stds))
        logger.info(f"  Train: {100 * means[0]:.2f}% ± {100 * stds[0]:.2f}%")
        logger.info(f"  Test:  {100 * means[1]:.2f}% ± {100 * stds[1]:.2f}%")

    # Summary table
    logger.info(f"\n{'=' * 70}")
    logger.info(f"SUMMARY  dnf={dnf}")
    logger.info(f"{'=' * 70}")
    logger.info(f"{'Variant':<24} {'Train Acc':>14}  {'Test Acc':>14}  {'Δ Test':>8}")
    logger.info("-" * 70)

    baseline_test = all_results[0][1][1]
    for label, means, stds in all_results:
        delta = means[1] - baseline_test
        delta_str = f"{100 * delta:+.2f}%" if label != all_results[0][0] else "  (base)"
        logger.info(
            f"{label:<24}  {100 * means[0]:>5.2f}% ± {100 * stds[0]:>4.2f}%"
            f"  {100 * means[1]:>5.2f}% ± {100 * stds[1]:>4.2f}%  {delta_str:>8}"
        )
    logger.info("=" * 70)


def main():
    parser = argparse.ArgumentParser(description="RS ablation study for v5 sub-formulas")
    parser.add_argument("--dnf", nargs="+", choices=["remove", "keep"], default=["remove", "keep"])
    parser.add_argument(
        "--rs_repeats", type=int, default=200, help="Number of RS repeats per variant"
    )
    parser.add_argument("--rs_samples", type=int, default=500, help="Weight samples per repeat")
    args = parser.parse_args()

    for dnf in args.dnf:
        run_ablation(dnf, args.rs_repeats, args.rs_samples)


if __name__ == "__main__":
    main()
