#!/usr/bin/env python3
# Copyright (c) 2025 Regents of University of Michigan
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""
Single-file paper reproduction script.

Runs Random Sampling and MILP for both formula variants and both DNF options:
  Formulas : v5 (full)  and  v5_nolap (v5 without formula_lap)
  DNF      : remove, keep

Outputs
-------
  Figures (MILP runtime-prediction, v5 only, one per DNF option):
    results/paper_runtime_prediction_DNF_removed.pdf
    results/paper_runtime_prediction_DNF_kept.pdf

  Results table (printed to stdout and saved):
    results/paper_results_table_<timestamp>.txt

  Intermediate npy files (for later re-plotting):
    results/paper_MILP_test_accs_<formula>_dnf<dnf>_<ts>.npy
    results/paper_MILP_test_robs_<formula>_dnf<dnf>_<ts>.npy
    results/paper_MILP_weights_<formula>_dnf<dnf>_<ts>.npy

Usage
-----
  # Full run (defaults match the paper)
  python experiments/formula1/paper_results.py

  # Quick sanity-check run
  python experiments/formula1/paper_results.py \\
      --rs_repeats 10 --rs_samples 50 --milp_worklimit 60
"""

import argparse
import os
import sys
from datetime import datetime

import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "src")))

from f1_utils.data_loaders import FORMULA_CONFIGS, set_formula  # NOQA
from f1_utils.lap_info_extractor import get_training_data  # NOQA
from f1_utils.visualization import plot_runtime_prediction_single  # NOQA

from solver import Solver  # NOQA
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
DNF_FIGURE_LABELS = {
    "remove": "paper_DNF_removed",  # → runtime_prediction_paper_DNF_removed.pdf
    "keep": "paper_DNF_kept",
}


# ── Core experiment steps ─────────────────────────────────────────────────────


def run_random_sampling(train_data, train_prefs, test_data, test_prefs, K, S, fcfg):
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


def run_milp(train_data, train_prefs, test_data, test_prefs, fcfg, worklimit, lambda_l1):
    """Run MILP optimization. Returns dict with per-lap test accuracies and robustness."""
    drop_lap = fcfg.get("drop_lap", False)

    train_formula, train_inputs = set_formula(
        train_data,
        lb_lap=fcfg["lb_lap"],
        sc_gate_dtl=fcfg["sc_gate_dtl"],
        fix_pit=fcfg["fix_pit"],
        drop_lap=drop_lap,
    )

    # Pin seed so find_best_sample (warm-start RS, 10 000 samples) is
    # reproducible regardless of what RS / MILP calls preceded this one.
    np.random.seed(2026)
    solver = Solver(verbose=2, warm_start=True, margin=0.0, lambda_margin=0.0, lambda_l1=lambda_l1)
    train_results = solver.solve(
        train_formula,
        train_inputs,
        train_prefs,
        worklimit=worklimit,
        w_range=[-1, 1],
    )
    train_acc = 1.0 - train_results.num_violations / len(train_prefs)

    max_laps = test_data.lap_no.shape[1]
    test_accs = []
    test_robs = []

    for T in range(1, max_laps + 1):
        test_formula, test_inputs = set_formula(
            test_data,
            T,
            lb_lap=fcfg["lb_lap"],
            sc_gate_dtl=fcfg["sc_gate_dtl"],
            fix_pit=fcfg["fix_pit"],
            drop_lap=drop_lap,
        )
        test_formula.set_weights_from_dict(train_results.weights)
        test_rob = test_formula.robustness(test_inputs)
        test_acc = float(get_accuracy(test_rob, test_prefs).item())
        test_accs.append(test_acc)
        test_robs.append(test_rob.flatten())

        if T % 10 == 0 or T == 1:
            logger.info(f"    Lap {T:2d}: test acc = {100 * test_acc:.2f}%")

    return {
        "train_acc": float(train_acc),
        "final_test_acc": test_accs[-1],
        "test_accs": test_accs,
        "test_robs": test_robs,
        "weights": train_results.weights,
        "violations": train_results.num_violations,
    }


# ── Output helpers ────────────────────────────────────────────────────────────


def _fmt_rs(mean, std):
    return f"{100 * mean:5.2f} +/- {100 * std:4.2f}%"


def _fmt_milp(val):
    return f"{100 * val:5.2f}%"


def print_and_save_table(results, save_path):
    """Print 4-row × 6-col results table and write to save_path."""
    W = [14, 18, 20, 20, 20, 20]  # column widths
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
    lines.append("RESULTS TABLE")
    lines.append("=" * (sum(W) + len(W) * 2))
    lines.append("  ".join(h.ljust(w) for h, w in zip(headers, W)))
    lines.append(sep)

    for formula in FORMULAS:
        label = FORMULA_LABELS[formula]
        rs_rm = results.get((formula, "remove", "RS"))
        rs_kp = results.get((formula, "keep", "RS"))
        milp_rm = results.get((formula, "remove", "MILP"))
        milp_kp = results.get((formula, "keep", "MILP"))

        def cell(r, key_mean, key_std=None):
            if r is None:
                return "N/A"
            if key_std:
                return _fmt_rs(r[key_mean], r[key_std])
            return _fmt_milp(r[key_mean])

        # RS row
        lines.append(
            "  ".join(
                [
                    label.ljust(W[0]),
                    "Random Sampling".ljust(W[1]),
                    cell(rs_rm, "train_mean", "train_std").ljust(W[2]),
                    cell(rs_rm, "test_mean", "test_std").ljust(W[3]),
                    cell(rs_kp, "train_mean", "train_std").ljust(W[4]),
                    cell(rs_kp, "test_mean", "test_std").ljust(W[5]),
                ]
            )
        )

        # MILP row
        lines.append(
            "  ".join(
                [
                    "".ljust(W[0]),
                    "MILP".ljust(W[1]),
                    cell(milp_rm, "train_acc").ljust(W[2]),
                    cell(milp_rm, "final_test_acc").ljust(W[3]),
                    cell(milp_kp, "train_acc").ljust(W[4]),
                    cell(milp_kp, "final_test_acc").ljust(W[5]),
                ]
            )
        )

        lines.append("")  # blank line between formula blocks

    lines.append("=" * (sum(W) + len(W) * 2))

    table_str = "\n".join(lines)
    print("\n" + table_str)

    with open(save_path, "w") as f:
        f.write(table_str + "\n")
    logger.info(f"Table saved to {save_path}")


# ── Main ──────────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(description="Paper results reproduction script")
    parser.add_argument("--rs_repeats", type=int, default=1000, help="RS repeats (default: 1000)")
    parser.add_argument(
        "--rs_samples", type=int, default=1000, help="RS weight samples per repeat (default: 1000)"
    )
    parser.add_argument(
        "--milp_worklimit",
        type=int,
        default=14400,
        help="MILP solver work limit in Gurobi work units (default: 14400)",
    )
    parser.add_argument(
        "--lambda_l1", type=float, default=0.2, help="L1 regularization weight (default: 0.2)"
    )
    args = parser.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    logger.info("=" * 80)
    logger.info("PAPER RESULTS REPRODUCTION")
    logger.info(f"  Formulas    : {FORMULAS}")
    logger.info(f"  DNF options : {DNF_OPTIONS}")
    logger.info(f"  RS          : {args.rs_repeats} repeats x {args.rs_samples} samples")
    logger.info(
        f"  MILP        : worklimit={args.milp_worklimit} (work units)  lambda_l1={args.lambda_l1}"
    )
    logger.info(f"  Start time  : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info("=" * 80)

    # Load data once per DNF option (shared across all formula variants)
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

    results = {}  # (formula, dnf, method) -> result dict

    for formula in FORMULAS:
        fcfg = FORMULA_CONFIGS[formula]
        for dnf in DNF_OPTIONS:
            train_data, train_prefs, test_data, test_prefs = data[dnf]

            # ── Random Sampling ──────────────────────────────────────────────
            logger.info(f"\n{'─' * 70}")
            logger.info(
                f"Random Sampling  |  formula={formula}  dnf={dnf}  K={args.rs_repeats}  S={args.rs_samples}"
            )
            logger.info(f"{'─' * 70}")

            rs = run_random_sampling(
                train_data,
                train_prefs,
                test_data,
                test_prefs,
                args.rs_repeats,
                args.rs_samples,
                fcfg,
            )
            results[(formula, dnf, "RS")] = rs
            logger.info(
                f"  RS done — train: {_fmt_rs(rs['train_mean'], rs['train_std'])}"
                f"  test: {_fmt_rs(rs['test_mean'], rs['test_std'])}"
            )
            np.save(f"{RESULTS_DIR}/paper_RS_{formula}_dnf{dnf}_{timestamp}.npy", rs["raw"])

            # ── MILP ─────────────────────────────────────────────────────────
            logger.info(f"\n{'─' * 70}")
            logger.info(
                f"MILP  |  formula={formula}  dnf={dnf}"
                f"  worklimit={args.milp_worklimit}  lambda_l1={args.lambda_l1}"
            )
            logger.info(f"{'─' * 70}")

            milp = run_milp(
                train_data,
                train_prefs,
                test_data,
                test_prefs,
                fcfg,
                args.milp_worklimit,
                args.lambda_l1,
            )
            results[(formula, dnf, "MILP")] = milp
            logger.info(
                f"  MILP done — train: {_fmt_milp(milp['train_acc'])}"
                f"  test (final): {_fmt_milp(milp['final_test_acc'])}"
            )

            # Save intermediate results so re-plotting is possible without re-running
            tag = f"{formula}_dnf{dnf}_{timestamp}"
            np.save(f"{RESULTS_DIR}/paper_MILP_weights_{tag}.npy", milp["weights"])
            np.save(f"{RESULTS_DIR}/paper_MILP_test_accs_{tag}.npy", milp["test_accs"])
            np.save(f"{RESULTS_DIR}/paper_MILP_test_robs_{tag}.npy", milp["test_robs"])

    # ── Figures (v5 MILP, one per DNF option) ────────────────────────────────
    logger.info("\n" + "=" * 70)
    logger.info("Generating figures (v5 MILP, one per DNF option) ...")
    for dnf in DNF_OPTIONS:
        key = ("v5", dnf, "MILP")
        if key not in results:
            logger.warning(f"  Skipping figure for {key} — no results available")
            continue
        milp = results[key]
        robs = np.array(milp["test_robs"])
        accs = milp["test_accs"]
        fig_label = DNF_FIGURE_LABELS[dnf]
        try:
            plot_runtime_prediction_single(fig_label, robs, accs)
            logger.info(f"  Saved: {RESULTS_DIR}/runtime_prediction_{fig_label}.pdf")
        except Exception as e:
            logger.warning(f"  Figure generation failed for dnf={dnf}: {e}")

    # ── Results table ─────────────────────────────────────────────────────────
    table_path = f"{RESULTS_DIR}/paper_results_table_{timestamp}.txt"
    print_and_save_table(results, table_path)

    logger.info("\n" + "=" * 80)
    logger.info(f"Done.  End time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()
