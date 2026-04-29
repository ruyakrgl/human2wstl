# Copyright (c) 2025 Regents of University of Michigan
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""
Standalone random sampling baseline for all formula/DNF variants.

Runs Random Sampling for both formula variants and both DNF options:
  Formulas : v5 (full) and v5_nolap (v5 without formula_lap)
  DNF      : remove, keep

Outputs
-------
  Results table (printed to stdout and saved):
    results/rs_results_table_<timestamp>.txt

  Intermediate npy files (for later re-plotting):
    results/rs_<formula>_dnf<dnf>_<timestamp>.npy

Usage
-----
  # Full run (defaults: 1000 repeats x 10000 samples)
  python experiments/formula1/random_sampling.py

  # Quick sanity-check run
  python experiments/formula1/random_sampling.py --rs_repeats 10 --rs_samples 50
"""

import argparse
import os
import sys
from datetime import datetime

import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "src")))

from f1_utils.data_loaders import FORMULA_CONFIGS, set_formula  # NOQA
from f1_utils.lap_info_extractor import get_training_data  # NOQA

from utils.evaluation_metrics import get_accuracy  # NOQA
from utils.logging_config import get_logger, setup_logging, suppress_loggers  # NOQA

setup_logging(level="INFO", format_type="detailed")
suppress_loggers("fastf1", "matplotlib", "PIL", level="WARNING")
logger = get_logger(__name__)

# ── Experiment configuration ──────────────────────────────────────────────────
RACE = "Monza"
TRAIN_YEARS = [2021, 2022, 2024]
TEST_YEAR = 2025
RESULTS_DIR = "./experiments/formula1/results"

FORMULAS = ["v5", "v5_nolap"]
FORMULA_LABELS = {
    "v5": "v5 (full)",
    "v5_nolap": "v5 w/o lap",
}
DNF_OPTIONS = ["remove", "keep"]


# ── Core function ─────────────────────────────────────────────────────────────


def random_sample(train_data, train_prefs, test_data, test_prefs, K, S, fcfg):
    """Run random sampling baseline. Returns dict with mean/std for train and test."""
    drop_lap = fcfg.get("drop_lap", False)
    np.random.seed(2026)
    accuracies = []

    for k in range(K):
        train_formula, train_inputs = set_formula(
            train_data,
            lb_lap=fcfg["lb_lap"],
            sc_gate_dtl=fcfg["sc_gate_dtl"],
            fix_pit=fcfg["fix_pit"],
            drop_lap=drop_lap,
        )
        test_formula, test_inputs = set_formula(
            test_data,
            lb_lap=fcfg["lb_lap"],
            sc_gate_dtl=fcfg["sc_gate_dtl"],
            fix_pit=fcfg["fix_pit"],
            drop_lap=drop_lap,
        )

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
            logger.info(f"    RS {100 * k / K:.0f}% done")

    arr = np.array(accuracies)
    return {
        "train_mean": float(arr[:, 0].mean()),
        "test_mean": float(arr[:, 1].mean()),
        "train_std": float(arr[:, 0].std()),
        "test_std": float(arr[:, 1].std()),
        "raw": arr,
    }


# ── Output helpers ────────────────────────────────────────────────────────────


def _fmt(mean, std):
    return f"{100 * mean:5.2f} +/- {100 * std:4.2f}%"


def print_and_save_table(results, save_path):
    """Print results table and write to save_path."""
    W = [14, 18, 20, 20, 20, 20]
    headers = [
        "Formula",
        "Method",
        "Train (DNF=rm)",
        "Test (DNF=rm)",
        "Train (DNF=kp)",
        "Test (DNF=kp)",
    ]
    sep = "-" * (sum(W) + len(W) * 2)

    lines = []
    lines.append("=" * (sum(W) + len(W) * 2))
    lines.append("RANDOM SAMPLING RESULTS TABLE")
    lines.append("=" * (sum(W) + len(W) * 2))
    lines.append("  ".join(h.ljust(w) for h, w in zip(headers, W)))
    lines.append(sep)

    for formula in FORMULAS:
        label = FORMULA_LABELS[formula]
        rs_rm = results.get((formula, "remove"))
        rs_kp = results.get((formula, "keep"))

        def cell(r):
            if r is None:
                return "N/A"
            return _fmt(r["train_mean"], r["train_std"])

        def cell_test(r):
            if r is None:
                return "N/A"
            return _fmt(r["test_mean"], r["test_std"])

        lines.append(
            "  ".join(
                [
                    label.ljust(W[0]),
                    "Random Sampling".ljust(W[1]),
                    cell(rs_rm).ljust(W[2]),
                    cell_test(rs_rm).ljust(W[3]),
                    cell(rs_kp).ljust(W[4]),
                    cell_test(rs_kp).ljust(W[5]),
                ]
            )
        )
        lines.append("")

    lines.append("=" * (sum(W) + len(W) * 2))

    table_str = "\n".join(lines)
    print("\n" + table_str)

    with open(save_path, "w") as f:
        f.write(table_str + "\n")
    logger.info(f"Table saved to {save_path}")


# ── Main ──────────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(
        description="Random sampling baseline for all formula/DNF variants"
    )
    parser.add_argument("--rs_repeats", type=int, default=1000, help="RS repeats (default: 1000)")
    parser.add_argument(
        "--rs_samples",
        type=int,
        default=10000,
        help="RS weight samples per repeat (default: 10000)",
    )
    args = parser.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    logger.info("=" * 80)
    logger.info("RANDOM SAMPLING BASELINE")
    logger.info(f"  Formulas    : {FORMULAS}")
    logger.info(f"  DNF options : {DNF_OPTIONS}")
    logger.info(f"  RS          : {args.rs_repeats} repeats x {args.rs_samples} samples")
    logger.info(f"  Start time  : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info("=" * 80)

    # Load data once per DNF option
    data = {}
    for dnf in DNF_OPTIONS:
        logger.info(f"\nLoading data  dnf={dnf} ...")
        dnf_removed = dnf == "remove"
        train_data, train_prefs = get_training_data(
            TRAIN_YEARS, RACE, dnf_removed, cumulative_dtl=True
        )
        test_data, test_prefs = get_training_data(
            [TEST_YEAR], RACE, dnf_removed, cumulative_dtl=True
        )
        data[dnf] = (train_data, train_prefs, test_data, test_prefs)
        logger.info(
            f"  train : {train_data.lap_no.shape[0]} drivers, {len(train_prefs)} preferences"
        )
        logger.info(
            f"  test  : {test_data.lap_no.shape[0]} drivers,  {len(test_prefs)} preferences"
        )

    results = {}  # (formula, dnf) -> result dict

    for formula in FORMULAS:
        fcfg = FORMULA_CONFIGS[formula]
        for dnf in DNF_OPTIONS:
            train_data, train_prefs, test_data, test_prefs = data[dnf]

            logger.info(f"\n{'─' * 70}")
            logger.info(
                f"Random Sampling  |  formula={formula}  dnf={dnf}  K={args.rs_repeats}  S={args.rs_samples}"
            )
            logger.info(f"{'─' * 70}")

            rs = random_sample(
                train_data,
                train_prefs,
                test_data,
                test_prefs,
                args.rs_repeats,
                args.rs_samples,
                fcfg,
            )
            results[(formula, dnf)] = rs
            logger.info(
                f"  RS done — train: {_fmt(rs['train_mean'], rs['train_std'])}"
                f"  test: {_fmt(rs['test_mean'], rs['test_std'])}"
            )
            np.save(f"{RESULTS_DIR}/rs_{formula}_dnf{dnf}_{timestamp}.npy", rs["raw"])

    table_path = f"{RESULTS_DIR}/rs_results_table_{timestamp}.txt"
    print_and_save_table(results, table_path)

    logger.info("\n" + "=" * 80)
    logger.info(f"Done.  End time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()
