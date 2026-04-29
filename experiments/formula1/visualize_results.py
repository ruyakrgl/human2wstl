"""
Standalone visualization script.
Loads saved MILP result .npy files and regenerates the runtime prediction plot.

Usage:
    python experiments/formula1/visualize_results.py --dnf keep
    python experiments/formula1/visualize_results.py --dnf remove
    python experiments/formula1/visualize_results.py --dnf keep remove
"""

import argparse
import os
import sys

import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "src")))

from f1_utils.visualization import plot_runtime_prediction_single  # NOQA

RESULTS_DIR = "./experiments/formula1/results"


def visualize_dnf(dnf: str, plot_color: str = "white", target: str = "paper"):
    robs_path = f"{RESULTS_DIR}/MILP_test_robustness_{dnf}_dnf.npy"
    accs_path = f"{RESULTS_DIR}/MILP_test_accuracies_{dnf}_dnf.npy"

    if not os.path.exists(robs_path):
        print(f"Missing: {robs_path}")
        return
    if not os.path.exists(accs_path):
        print(f"Missing: {accs_path}")
        return

    robs = np.load(robs_path, allow_pickle=True)
    agreements = np.load(accs_path, allow_pickle=True)

    # robs saved as list of flattened per-lap arrays → shape (n_laps, n_drivers)
    robs = np.array(robs)

    dnf_label = "DNF_removed" if dnf == "remove" else "DNF_kept"
    print(f"Plotting {dnf_label}: {robs.shape[0]} laps, {robs.shape[1]} drivers")

    plot_runtime_prediction_single(
        dnf_label, robs, agreements, plot_color=plot_color, target=target
    )
    print(f"Saved: {RESULTS_DIR}/runtime_prediction_{dnf_label}.pdf")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dnf", nargs="+", choices=["remove", "keep"], default=["remove", "keep"])
    parser.add_argument(
        "--plot_color",
        choices=["black", "white"],
        default="white",
        help="Plot color scheme (black or white background)",
    )
    parser.add_argument(
        "--target",
        choices=["paper", "presentation"],
        default="paper",
        help="Plot style target (paper or presentation)",
    )
    args = parser.parse_args()

    for dnf in args.dnf:
        visualize_dnf(dnf, plot_color=args.plot_color, target=args.target)


if __name__ == "__main__":
    main()
