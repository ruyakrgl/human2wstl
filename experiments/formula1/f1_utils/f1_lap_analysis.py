# Copyright (c) 2025 Regents of University of Michigan
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")

from lap_info_extractor import get_training_data


def load_data_with_normalizations(race, year):
    """Load data with different normalization methods."""
    # normalizations = ['none', 'zscore', 'minmax', 'robust', 'quantile']
    normalizations = ["none"]
    data_dict = {}

    for norm in normalizations:
        # try:
        dataclass, prefs = get_training_data([year], race, normalization=norm, remove_dnf=True)
        data = np.concatenate(
            (
                dataclass.lap_no[:, :, np.newaxis],
                dataclass.position[:, :, np.newaxis],
                dataclass.lap_time[:, :, np.newaxis],
                dataclass.pit_time[:, :, np.newaxis],
                dataclass.delta_lap_time[:, :, np.newaxis],
                dataclass.safety_car[:, :, np.newaxis],
                dataclass.delta_to_lead[:, :, np.newaxis],
            ),
            axis=-1,
        )
        data_dict[norm] = data
        print(f"✓ Loaded {norm} normalization: shape {data.shape}")
        # except Exception as e:
        #     print(f"✗ Failed to load {norm} normalization: {e}")

    return data_dict


def analyze_normalization_effects(data_dict):
    """Analyze the effects of different normalizations on the data."""
    results = {}

    for norm_name, data in data_dict.items():
        if data is None:
            continue

        # Extract lap times (assuming they're in the second column)
        lap_times = data[:, :, 2] if len(data.shape) == 3 else data[:, 1]

        # Flatten for analysis
        flat_times = lap_times.flatten()
        flat_times = flat_times[~np.isnan(flat_times)]  # Remove NaN values

        results[norm_name] = {
            "mean": np.mean(flat_times),
            "std": np.std(flat_times),
            "min": np.min(flat_times),
            "max": np.max(flat_times),
            "median": np.median(flat_times),
            "q25": np.percentile(flat_times, 25),
            "q75": np.percentile(flat_times, 75),
            "skewness": stats.skew(flat_times),
            "kurtosis": stats.kurtosis(flat_times),
            "outliers": len(flat_times[np.abs(stats.zscore(flat_times)) > 3]),
            "data_range": np.max(flat_times) - np.min(flat_times),
            "iqr": np.percentile(flat_times, 75) - np.percentile(flat_times, 25),
        }

    return results


def create_comparison_plots(data_dict, save_path=None):  # noqa: C901
    """Create comprehensive comparison plots for different normalizations."""
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle("Normalization Comparison Analysis", fontsize=16, fontweight="bold")

    # Plot 1: Distribution comparison (histograms)
    ax1 = axes[0, 0]
    for norm_name, data in data_dict.items():
        if data is None:
            continue
        lap_times = data[:, :, 2] if len(data.shape) == 3 else data[:, 1]
        safety_car = data[0, :, 5] if len(data.shape) == 3 else data[:, 4]

        print(lap_times.shape)
        no_sc = safety_car == -1
        flat_times = lap_times[:, no_sc]
        print(flat_times.shape)
        flat_times = flat_times.flatten()
        flat_times = flat_times[~np.isnan(flat_times)]

        mean_ftimes = np.mean(flat_times)
        std_ftimes = 0.75 * np.std(flat_times)

        x = np.linspace(mean_ftimes - 3 * std_ftimes, mean_ftimes + 3 * std_ftimes, 100)
        ax1.plot(x, stats.norm.pdf(x, mean_ftimes, std_ftimes))

        ax1.hist(flat_times, bins=50, alpha=0.6, label=norm_name, density=True)

    ax1.set_title("Lap Time Distributions")
    ax1.set_xlabel("Normalized Lap Time")
    ax1.set_ylabel("Density")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Plot 2: Box plots
    ax2 = axes[0, 1]
    box_data = []
    labels = []
    for norm_name, data in data_dict.items():
        if data is None:
            continue
        lap_times = data[:, :, 2] if len(data.shape) == 3 else data[:, 1]
        flat_times = lap_times.flatten()
        flat_times = flat_times[~np.isnan(flat_times)]
        box_data.append(flat_times)
        labels.append(norm_name)

    ax2.boxplot(box_data, labels=labels)
    ax2.set_title("Lap Time Box Plots")
    ax2.set_ylabel("Normalized Lap Time")
    ax2.tick_params(axis="x", rotation=45)
    ax2.grid(True, alpha=0.3)

    # Plot 3: Q-Q plots against normal distribution
    ax3 = axes[0, 2]
    for i, (norm_name, data) in enumerate(data_dict.items()):
        if data is None:
            continue
        lap_times = data[:, :, 2] if len(data.shape) == 3 else data[:, 1]
        flat_times = lap_times.flatten()
        flat_times = flat_times[~np.isnan(flat_times)]
        stats.probplot(flat_times, dist="norm", plot=ax3)
        ax3.get_lines()[-1].set_color(f"C{i}")
        ax3.get_lines()[-1].set_label(norm_name)
    ax3.set_title("Q-Q Plot vs Normal Distribution")
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # Plot 4: Time series comparison (first driver)
    ax4 = axes[1, 0]
    for norm_name, data in data_dict.items():
        if data is None:
            continue
        # Plot first driver's lap times
        driver_times = data[:, :, 2].T if len(data.shape) == 3 else data[:, 1]
        safety_car = data[:, :, 5].T if len(data.shape) == 3 else data[:, 4]
        ax4.plot(driver_times, alpha=0.8)
        ax4.plot(
            np.where(safety_car == 1)[0],
            driver_times[np.where(safety_car == 1)[0]],
            "ro",
            markersize=5,
        )
    ax4.set_title("Time Series - First Driver")
    ax4.set_xlabel("Lap Number")
    ax4.set_ylabel("Normalized Lap Time")
    ax4.legend()
    ax4.grid(True, alpha=0.3)

    # Plot 5: Variance across drivers
    ax5 = axes[1, 1]
    if len(list(data_dict.values())[0].shape) == 3:  # Multiple drivers
        variances = {}
        for norm_name, data in data_dict.items():
            if data is None:
                continue
            # Calculate variance across drivers for each lap
            lap_variances = np.var(data[:, :, 2], axis=0)
            variances[norm_name] = np.mean(lap_variances[~np.isnan(lap_variances)])

        norm_names = list(variances.keys())
        variance_values = list(variances.values())
        ax5.bar(norm_names, variance_values)
        ax5.set_title("Average Variance Across Drivers")
        ax5.set_ylabel("Average Variance")
        ax5.tick_params(axis="x", rotation=45)
    else:
        ax5.text(0.5, 0.5, "Single driver data", ha="center", va="center", transform=ax5.transAxes)
        ax5.set_title("Variance Analysis - N/A")
    ax5.grid(True, alpha=0.3)

    # Plot 6: Correlation heatmap (if multiple normalizations)
    ax6 = axes[1, 2]
    if len(data_dict) > 1:
        # Create correlation matrix between different normalizations
        norm_data = {}
        min_length = float("inf")

        for norm_name, data in data_dict.items():
            if data is None:
                continue
            lap_times = data[:, :, 2] if len(data.shape) == 3 else data[:, 1]
            flat_times = lap_times.flatten()
            flat_times = flat_times[~np.isnan(flat_times)]
            norm_data[norm_name] = flat_times
            min_length = min(min_length, len(flat_times))

        # Truncate all arrays to same length
        for key in norm_data:
            norm_data[key] = norm_data[key][:min_length]

        df = pd.DataFrame(norm_data)
        corr_matrix = df.corr()

        im = ax6.imshow(corr_matrix, cmap="coolwarm", aspect="auto", vmin=-1, vmax=1)
        ax6.set_xticks(range(len(corr_matrix.columns)))
        ax6.set_yticks(range(len(corr_matrix.columns)))
        ax6.set_xticklabels(corr_matrix.columns, rotation=45)
        ax6.set_yticklabels(corr_matrix.columns)
        ax6.set_title("Normalization Correlation Matrix")

        # Add correlation values to the plot
        for i in range(len(corr_matrix.columns)):
            for j in range(len(corr_matrix.columns)):
                ax6.text(
                    j,
                    i,
                    f"{corr_matrix.iloc[i, j]:.2f}",
                    ha="center",
                    va="center",
                    color="black" if abs(corr_matrix.iloc[i, j]) < 0.5 else "white",
                )

        plt.colorbar(im, ax=ax6)
    else:
        ax6.text(
            0.5,
            0.5,
            "Need multiple normalizations",
            ha="center",
            va="center",
            transform=ax6.transAxes,
        )
        ax6.set_title("Correlation Analysis - N/A")

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Plot saved to: {save_path}")

    # plt.savefig('./experiments/formula1/f1_utils/results/analysis.png')


def print_analysis_report(analysis_results):
    """Print a comprehensive analysis report."""
    print("\n" + "=" * 80)
    print("NORMALIZATION ANALYSIS REPORT")
    print("=" * 80)

    # Create comparison table
    metrics = [
        "mean",
        "std",
        "min",
        "max",
        "median",
        "skewness",
        "kurtosis",
        "outliers",
        "data_range",
        "iqr",
    ]

    print(f"\n{'Metric':<15}", end="")
    for norm in analysis_results.keys():
        print(f"{norm:>12}", end="")
    print()
    print("-" * (15 + 12 * len(analysis_results)))

    for metric in metrics:
        print(f"{metric:<15}", end="")
        for norm in analysis_results.keys():
            value = analysis_results[norm][metric]
            if metric in ["mean", "std", "min", "max", "median", "data_range", "iqr"]:
                print(f"{value:>12.3f}", end="")
            elif metric in ["skewness", "kurtosis"]:
                print(f"{value:>12.2f}", end="")
            else:  # outliers
                print(f"{value:>12d}", end="")
        print()

    print("\n" + "=" * 80)
    print("RECOMMENDATIONS")
    print("=" * 80)

    # Find best normalization for different criteria
    best_normality = min(
        analysis_results.keys(),
        key=lambda x: abs(analysis_results[x]["skewness"]) + abs(analysis_results[x]["kurtosis"]),
    )
    best_outlier_control = min(
        analysis_results.keys(), key=lambda x: analysis_results[x]["outliers"]
    )
    most_stable = min(analysis_results.keys(), key=lambda x: analysis_results[x]["std"])

    print(f"📊 Best for normality (lowest skewness + kurtosis): {best_normality}")
    print(f"🎯 Best for outlier control: {best_outlier_control}")
    print(f"📈 Most stable (lowest std): {most_stable}")

    # General recommendations
    print("\n💡 GENERAL GUIDELINES:")
    print("   • Use 'zscore' for: Machine learning models that assume normal distribution")
    print("   • Use 'minmax' for: Neural networks, when you need bounded [0,1] range")
    print("   • Use 'robust' for: Data with many outliers")
    print("   • Use 'quantile' for: Highly skewed data")
    print("   • Use 'none' for: When raw values are meaningful")


def compare_model_performance(data_dict, test_function=None):
    """Compare how different normalizations affect model performance."""
    if test_function is None:
        print("No test function provided. Skipping model performance comparison.")
        return

    performance_results = {}

    for norm_name, data in data_dict.items():
        if data is None:
            continue

        try:
            # Apply the test function (should return some performance metric)
            performance = test_function(data)
            performance_results[norm_name] = performance
            print(f"Performance with {norm_name}: {performance:.4f}")
        except Exception as e:
            print(f"Error testing {norm_name}: {e}")

    if performance_results:
        best_norm = max(performance_results.keys(), key=lambda x: performance_results[x])
        print(
            f"\n🏆 Best performing normalization: {best_norm} (score: {performance_results[best_norm]:.4f})"
        )

    return performance_results


def main_analysis(race="bahrain", year=2022, save_plots=True):
    """Main analysis function to run all comparisons."""
    print(f"🏎️  Starting F1 Lap Analysis for {race} {year}")
    print("=" * 60)

    # Load data with different normalizations
    print("📥 Loading data with different normalizations...")
    data_dict = load_data_with_normalizations(race, year)

    if not data_dict:
        print("❌ No data loaded. Check your data loading function.")
        return

    # Analyze normalization effects
    print("\n📊 Analyzing normalization effects...")
    analysis_results = analyze_normalization_effects(data_dict)

    # Print analysis report
    print_analysis_report(analysis_results)

    # Create comparison plots
    print("\n📈 Creating comparison plots...")
    save_path = (
        f"./experiments/formula1/results/normalization_analysis_{race}_{year}.png"
        if save_plots
        else None
    )
    create_comparison_plots(data_dict, save_path)

    print("\n✅ Analysis complete!")

    return data_dict, analysis_results


# Example usage
if __name__ == "__main__":
    # Run the main analysis
    race = "monza"
    year = 2022

    data_dict, results = main_analysis(race, year)

    # You can also run individual analyses:
    # data_dict = load_data_with_normalizations(race, year)
    # analysis_results = analyze_normalization_effects(data_dict)
    # create_comparison_plots(data_dict)
