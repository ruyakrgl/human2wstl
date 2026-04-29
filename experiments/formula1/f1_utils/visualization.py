# Copyright (c) 2025 Regents of University of Michigan
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np

NAMES_DICT = {
    "VER": {"team": "Red Bull", "no": 0},
    "NOR": {"team": "McLaren", "no": 0},
    "PIA": {"team": "McLaren", "no": 1},
    "LEC": {"team": "Ferrari", "no": 0},
    "RUS": {"team": "Mercedes", "no": 0},
    "HAM": {"team": "Ferrari", "no": 1},
    "ALB": {"team": "Williams", "no": 0},
    "BOR": {"team": "Kick Sauber", "no": 0},
    "ANT": {"team": "Mercedes", "no": 1},
    "HAD": {"team": "Racing Bulls", "no": 0},
    "SAI": {"team": "Williams", "no": 1},
    "BEA": {"team": "Haas", "no": 0},
    "TSU": {"team": "Red Bull", "no": 1},
    "LAW": {"team": "Racing Bulls", "no": 1},
    "OCO": {"team": "Haas", "no": 1},
    "GAS": {"team": "Alpine", "no": 0},
    "COL": {"team": "Alpine", "no": 1},
    "STR": {"team": "Aston Martin", "no": 0},
    "ALO": {"team": "Aston Martin", "no": 1},
    "HUL": {"team": "Kick Sauber", "no": 1},
}

TICKS = ["-", "--"]

TEAM_COLORS = {
    "Red Bull": "#0600EF",
    "McLaren": "#F47600",
    "Ferrari": "#ED1131",
    "Mercedes": "#00D7B6",
    "Kick Sauber": "#01C00E",
    "Aston Martin": "#229971",
    "Williams": "#5893FF",
    "Haas": "#9C9FA2",
    "Racing Bulls": "#2B4562",
    "Alpine": "#F282B4",
}


def create_ordered_aligned_legend(ax, lines, names, y_positions):
    """Create legend in names order but each entry aligned with its line endpoint"""

    # Remove any existing legend
    legend = ax.get_legend()
    if legend:
        legend.remove()

    # Get axis limits for normalization
    y_min, y_max = ax.get_ylim()

    # Process each name in the original order
    for i, name in enumerate(names):
        # Find the corresponding line and y_position for this name
        line = lines[i]
        last_y = y_positions[i]

        # Convert to axes coordinates (0 to 1)
        y_norm = (last_y - y_min) / (y_max - y_min)

        # Draw legend line segment aligned with this driver's final position
        ax.plot(
            [1.02, 1.06],
            [y_norm, y_norm],
            color=line.get_color(),
            linestyle=line.get_linestyle(),
            linewidth=3,
            transform=ax.transAxes,
            clip_on=False,
        )

        # Add text label for this driver at their final position
        ax.text(
            1.07,
            y_norm,
            name,
            transform=ax.transAxes,
            va="center",
            fontsize=16,
            clip_on=False,
            color="black",
        )


def set_plot_params(target="paper"):
    """Set plot parameters for different types (paper, presentation)"""
    if target == "paper":
        plt.rc("font", family="serif")
        plt.rc("text", usetex=True)
        plt.rcParams.update({"font.size": 22})
        plt.rcParams.update({"lines.linewidth": 3})
        plt.rcParams.update({"lines.markersize": 10})

    elif target == "presentation":
        plt.rc("font", family="Helvetica")
        plt.rc("text", usetex=False)
        plt.rcParams.update({"font.size": 16})
        plt.rcParams.update({"lines.linewidth": 3})


def set_plot_color(fig, legend=None, plot_color="white"):  # noqa: C901
    """Set plot color scheme (black or white)"""
    if plot_color == "black":
        facecolor = "black"
        linecolor = "white"
    else:
        facecolor = "white"
        linecolor = "black"

    def _is_black(color):
        try:
            return mcolors.to_rgba(color)[:3] == (0.0, 0.0, 0.0)
        except (ValueError, TypeError):
            return False

    def _is_white(color):
        try:
            return mcolors.to_rgba(color)[:3] == (1.0, 1.0, 1.0)
        except (ValueError, TypeError):
            return False

    for ax in fig.get_axes():
        ax.set_facecolor(facecolor)
        ax.tick_params(colors=linecolor)

        ax.set_xlabel(ax.get_xlabel(), color=linecolor)
        ax.set_ylabel(ax.get_ylabel(), color=linecolor)
        ax.set_title(ax.get_title(), color=linecolor)

        for spine in ax.spines.values():
            spine.set_edgecolor(linecolor)

        # Update text annotations (only swap black↔white)
        for text in ax.texts:
            if _is_black(text.get_color()):
                text.set_color(linecolor)

        # Update patches (legend boxes, rectangles — only swap black↔white)
        for patch in ax.patches:
            if _is_white(patch.get_facecolor()):
                patch.set_facecolor(facecolor)
            if _is_black(patch.get_edgecolor()):
                patch.set_edgecolor(linecolor)

        # Update pure-black lines (e.g. accuracy lines)
        for line in ax.get_lines():
            if _is_black(line.get_color()):
                line.set_color(linecolor)

        if legend is not None:
            legend.get_frame().set_facecolor(facecolor)
            for text in legend.get_texts():
                text.set_color(linecolor)

    fig.patch.set_facecolor(facecolor)


def plot_runtime_prediction_single(dnf, robs, agreements, plot_color="white", target="paper"):
    # robs: (N_laps, N_drivers); compute per-lap ranks for each driver
    n_laps, n_drivers = robs.shape
    ranks = np.zeros((n_laps, n_drivers), dtype=int)
    for t in range(n_laps):
        sorted_indices = np.argsort(-robs[t])
        ranks[t, sorted_indices] = np.arange(1, n_drivers + 1)

    driver_names = list(NAMES_DICT.keys())[:n_drivers]

    set_plot_params(target)
    fig, (ax1, ax2) = plt.subplots(
        2,
        1,
        figsize=(10, 7),
        gridspec_kw={"height_ratios": [4, 1], "hspace": 0.05},
        sharex=True,
        dpi=500,
    )

    lines = []
    for i in range(n_drivers):
        name = driver_names[i]
        (line,) = ax1.plot(
            ranks[:, i],
            label=name,
            color=TEAM_COLORS[NAMES_DICT[name]["team"]],
            linestyle=TICKS[NAMES_DICT[name]["no"]],
            linewidth=3,
        )
        lines.append(line)

    ax2.plot(100 * np.array(agreements), color="k", linewidth=3)

    ax2.set_xlabel("Number of Laps Observed")
    ax2.set_ylabel("Prediction\nAcc. (\\%)")

    ax2.set_ylim(0, 100)
    ax2.set_xlim(0, 53)

    ax2.set_xticks(list(range(0, 54, 5)))
    ax2.grid(True, alpha=0.3)

    ax2.set_yticks(list(range(0, 101, 25)))
    ax2.set_yticklabels(list(range(0, 101, 25)), fontsize=16)

    # Place labels at true final standings (driver index i = classified position i+1)
    y_positions = list(range(1, n_drivers + 1))

    ax1.set_ylabel("Predicted\nFinal Standings")
    ax1.set_ylim(n_drivers + 1, 0)
    ax1.set_yticks(list(range(1, n_drivers + 1, 1)))
    ax1.set_yticklabels(list(range(1, n_drivers + 1, 1)), fontsize=16)

    # Apply the ordered aligned legend with white frame and annotation
    create_ordered_aligned_legend(ax1, lines, driver_names, y_positions)

    # Add white frame around legend area (stays within ax1 bounds)
    legend_box = plt.Rectangle(
        (1.01, 0.0),
        0.16,
        1.0,
        transform=ax1.transAxes,
        facecolor="white",
        edgecolor="black",
        clip_on=False,
    )
    ax1.add_patch(legend_box)

    # Add annotation below the legend box
    ax1.text(
        1.09,
        -0.02,
        "True\nFinal\nStandings",
        transform=ax1.transAxes,
        ha="center",
        va="top",
        fontsize=14,
        color="black",
        clip_on=False,
    )

    set_plot_color(fig, plot_color=plot_color)
    plt.tight_layout(h_pad=0, rect=[0, 0, 0.82, 1])
    plt.savefig(
        f"./experiments/formula1/results/runtime_prediction_{dnf}.pdf",
        bbox_inches="tight",
        facecolor=fig.get_facecolor(),
    )


def plot_regularization_comparison(
    records: list[dict],
    save_path: str | None = None,
) -> None:
    """Bar chart comparing train vs test accuracy across regularization configs.

    Args:
        records: List of result dicts with keys 'name', 'train_accuracy', 'test_accuracy'.
        save_path: Path to save the figure.
    """
    names = [r["name"] for r in records]
    train_accs = np.array([r["train_accuracy"] for r in records])
    test_accs = np.array([r["test_accuracy"] for r in records])
    gaps = train_accs - test_accs

    n = len(names)
    x = np.arange(n)
    width = 0.35

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(max(10, n * 0.9), 8), gridspec_kw={"height_ratios": [3, 1]}
    )

    ax1.bar(x - width / 2, 100 * train_accs, width, label="Train", color="steelblue")
    ax1.bar(x + width / 2, 100 * test_accs, width, label="Test", color="coral")

    # Annotate best test accuracy
    best_idx = np.argmax(test_accs)
    ax1.annotate(
        f"best\n{100*test_accs[best_idx]:.1f}%",
        xy=(x[best_idx] + width / 2, 100 * test_accs[best_idx]),
        xytext=(0, 6),
        textcoords="offset points",
        ha="center",
        fontsize=9,
        color="crimson",
        arrowprops=dict(arrowstyle="-", color="crimson"),
    )

    ax1.set_ylabel("Accuracy (%)")
    ax1.set_title("Regularization Comparison: Train vs Test Accuracy")
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=35, ha="right", fontsize=9)
    ax1.legend()
    ax1.grid(axis="y", alpha=0.3)
    ax1.set_ylim(0, 110)

    # Bottom panel: generalization gap (train - test)
    colors = ["green" if g < gaps[0] else "tomato" for g in gaps]
    ax2.bar(x, 100 * gaps, color=colors)
    ax2.axhline(0, color="black", linewidth=0.8)
    ax2.set_ylabel("Gap (%)\n(train−test)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, rotation=35, ha="right", fontsize=9)
    ax2.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    out = save_path or "./experiments/formula1/results/regularization_comparison.png"
    plt.savefig(out, dpi=200, bbox_inches="tight")
    print(f"Saved to {out}")
    plt.show()


def plot_train_test_scatter(
    rs_results: np.ndarray,
    opt_train_acc: float | None = None,
    opt_test_acc: float | None = None,
    save_path: str | None = None,
) -> None:
    """Scatter plot of train vs test accuracy for random sampling runs.

    Args:
        rs_results: Array of shape (K, 2) with columns [train_acc, test_acc].
        opt_train_acc: Optional train accuracy of the optimization model to overlay.
        opt_test_acc: Optional test accuracy of the optimization model to overlay.
        save_path: Path to save the figure. Defaults to results folder.
    """
    train_accs = rs_results[:, 0]
    test_accs = rs_results[:, 1]

    corr = np.corrcoef(train_accs, test_accs)[0, 1]

    fig, ax = plt.subplots(figsize=(7, 5))

    ax.scatter(train_accs, test_accs, alpha=0.35, s=15, color="steelblue", label="RS runs")

    # Mark the mean
    mean_train = train_accs.mean()
    mean_test = test_accs.mean()
    ax.scatter(
        mean_train,
        mean_test,
        color="navy",
        s=80,
        zorder=5,
        marker="D",
        label=f"RS mean ({mean_train:.3f}, {mean_test:.3f})",
    )

    # Overlay optimization model if provided
    if opt_train_acc is not None and opt_test_acc is not None:
        ax.scatter(
            opt_train_acc,
            opt_test_acc,
            color="crimson",
            s=100,
            zorder=6,
            marker="*",
            label=f"Opt model ({opt_train_acc:.3f}, {opt_test_acc:.3f})",
        )

    # Annotate correlation
    ax.text(
        0.05,
        0.95,
        f"Pearson r = {corr:.3f}",
        transform=ax.transAxes,
        va="top",
        fontsize=12,
        color="black",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", edgecolor="gray"),
    )

    ax.set_xlabel("Train Accuracy")
    ax.set_ylabel("Test Accuracy")
    ax.set_title("Random Sampling: Train vs Test Accuracy")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    out = save_path or "./experiments/formula1/results/rs_train_test_scatter.png"
    plt.savefig(out, dpi=200, bbox_inches="tight")
    print(f"Saved to {out}")
    plt.show()
