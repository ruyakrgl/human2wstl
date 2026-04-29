# Copyright (c) 2025 Regents of University of Michigan
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""
Formula Configuration Analysis for MILP Weight Synthesis.

Sweeps over selected formula variants × 2 DNF cases and compares train/test accuracy.
Results are saved to CSV.

Formula variants tested:
    v3: Cumulative gap DTL (best from first analysis)
    v5: v3 + safety car gate on DTL
    v6: v3 + SC-gated pit formula (replaces trivially-satisfied original)
    v7: v3 + both additions

Usage:
    python formula_analysis.py --race Monza --train_years 2021 2022 2024 \\
        --test_year 2025 --milp_worklimit 900 --lambda_l1 0.05
"""

import csv
import os
import sys
from datetime import datetime

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "src")))

from f1_utils.data_loaders import FORMULA_CONFIGS, parse_arguments, set_formula
from f1_utils.lap_info_extractor import get_training_data

from solver import Solver  # NOQA
from utils.evaluation_metrics import get_accuracy  # NOQA
from utils.logging_config import get_logger, setup_logging, suppress_loggers  # NOQA

setup_logging(level="INFO", format_type="basic")
suppress_loggers("fastf1", "matplotlib", "PIL", level="WARNING")
logger = get_logger(__name__)


def run_config(fcfg_name, fcfg, dnf_label, dnf_removed, args, w_range):
    """Load data and run solver for one (formula_config, dnf) combination."""
    logger.info(f"\n  Loading data: formula={fcfg_name}, dnf={dnf_label}")
    train_data, train_prefs = get_training_data(
        args.train_years, args.race, dnf_removed, fcfg["cumulative_dtl"]
    )
    test_data, test_prefs = get_training_data(
        [args.test_year], args.race, dnf_removed, fcfg["cumulative_dtl"]
    )

    train_formula, train_inputs = set_formula(
        train_data,
        lb_lap=fcfg["lb_lap"],
        sc_gate_dtl=fcfg["sc_gate_dtl"],
        fix_pit=fcfg["fix_pit"],
    )

    solver = Solver(
        verbose=True,
        warm_start=True,
        margin=0.0,
        lambda_margin=0.0,
        lambda_l1=args.lambda_l1,
    )

    result = solver.solve(
        train_formula,
        train_inputs,
        train_prefs,
        worklimit=args.milp_worklimit,
        w_range=w_range,
    )

    if result.status in ("infeasible", "timeout_nosoln"):
        logger.warning(f"  [{fcfg_name}/{dnf_label}] Solver status: {result.status} — skipping.")
        return None

    if result.status == "9":
        logger.warning(
            f"  [{fcfg_name}/{dnf_label}] Time limit — returning best feasible solution."
        )

    train_accuracy = result.metrics["accuracy"]

    # Full-lap test evaluation
    test_formula, test_inputs = set_formula(
        test_data,
        lb_lap=fcfg["lb_lap"],
        sc_gate_dtl=fcfg["sc_gate_dtl"],
        fix_pit=fcfg["fix_pit"],
    )
    test_formula.set_weights_from_dict(result.weights)
    test_robustness = test_formula.robustness(test_inputs)
    test_accuracy = get_accuracy(test_robustness, test_prefs).item()

    return {
        "formula": fcfg_name,
        "dnf": dnf_label,
        "sc_gate_dtl": fcfg["sc_gate_dtl"],
        "fix_pit": fcfg["fix_pit"],
        "lambda_l1": args.lambda_l1,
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
    return "OPT" if status == "2" else "TL "


def print_table(records):
    header = (
        f"{'Formula':<10} {'DNF':<8} {'SC-DTL':>7} {'FixPit':>7} "
        f"{'Train':>7} {'Test':>7} {'Gap':>7} {'Viols':>6} {'Time(s)':>8} {'Sol':>4}"
    )
    logger.info("\n" + "=" * len(header))
    logger.info("FORMULA CONFIGURATION ANALYSIS RESULTS")
    logger.info("=" * len(header))
    logger.info(header)
    logger.info("-" * len(header))
    for r in records:
        gap = r["train_accuracy"] - r["test_accuracy"]
        logger.info(
            f"{r['formula']:<10} {r['dnf']:<8} {str(r['sc_gate_dtl']):>7} {str(r['fix_pit']):>7} "
            f"{100*r['train_accuracy']:>6.2f}% {100*r['test_accuracy']:>6.2f}% "
            f"{100*gap:>+6.2f}% {r['num_violations']:>6.0f} {r['time_s']:>8.1f} {_status_label(r['status']):>4}"
        )
    logger.info("=" * len(header))


def main():
    args = parse_arguments()
    w_range = [-1, 1]
    results_dir = "./experiments/formula1/results"
    os.makedirs(results_dir, exist_ok=True)

    logger.info("=" * 70)
    logger.info("FORMULA CONFIGURATION ANALYSIS")
    logger.info(f"Race: {args.race}  Train: {args.train_years}  Test: {args.test_year}")
    logger.info(f"WorkLimit: {args.milp_worklimit}  lambda_l1: {args.lambda_l1}")
    logger.info("=" * 70)

    formulas = args.formulas if args.formulas else ["v3", "v5", "v6", "v7"]
    sweep = {k: FORMULA_CONFIGS[k] for k in formulas}

    records = []
    dnf_cases = [("remove", True), ("keep", False)]
    total = len(sweep) * len(dnf_cases)
    run_idx = 0

    for dnf_label, dnf_removed in dnf_cases:
        for fcfg_name, fcfg in sweep.items():
            run_idx += 1
            logger.info(f"\n[{run_idx}/{total}] formula={fcfg_name}, dnf={dnf_label}")

            record = run_config(
                fcfg_name,
                fcfg,
                dnf_label,
                dnf_removed,
                args,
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
    csv_path = f"{results_dir}/formula_analysis_{args.race}_{timestamp}.csv"
    save_csv(records, csv_path)


if __name__ == "__main__":
    main()
