import argparse
import os
import sys

import numpy as np

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "src")))

from utils.logging_config import get_logger, setup_logging  # NOQA

setup_logging(format_type="detailed", level="INFO")
logger = get_logger(__name__)

from robotics_utils.trajectory_visualization import visualize_simulation  # NOQA


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--plot_color",
        choices=["black", "white", "navy"],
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

    logger.info("=" * 80)
    logger.info("Generating Visualizations")
    logger.info("=" * 80)

    results_dir = "./experiments/robotics/results"

    traj_path = f"{results_dir}/synthesized_trajectories.npy"
    if not os.path.exists(traj_path):
        print(f"Missing: {traj_path}")
        return

    synthesized_trajectories = np.load(traj_path, allow_pickle=True)
    output_file = os.path.join(results_dir, f"generated_trajectories_{args.target}.pdf")
    output_file_sim = os.path.join(results_dir, "env.pdf")
    visualize_simulation(synthesized_trajectories, output_file, args.plot_color, args.target)
    visualize_simulation([], output_file_sim, args.plot_color, args.target)

    logger.info(f"Saved visualization to: {output_file}")
    logger.info("")


if __name__ == "__main__":
    main()
