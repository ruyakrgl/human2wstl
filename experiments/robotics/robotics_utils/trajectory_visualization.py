# Copyright (c) 2025 Regents of University of Michigan
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt

COLORS = {
    "A": "teal",
    "B": "chocolate",
    "C": "darkgreen",
    "Unsafe": "firebrick",
    "UnsafeText": "firebrick",
}
COLORS_BLACK = {
    "A": "#76D6FF",
    "B": "#FFD479",
    "C": "#D4FB78",
    "Unsafe": "firebrick",
    "UnsafeText": "white",
}
CLRS = ["darkorange", "deeppink", "teal"]
CLRS_BLACK = ["#FFD479", "#FFB5FF", "#76D6FF"]
MRKRS = ["o", "s", "^"]
label = ["Preference Set", "Flip 1 pair", "Flip all pairs"]


def set_plot_params(target="paper"):
    """Set plot parameters for different types (paper, presentation)"""
    if target == "paper":
        plt.rc("font", family="serif")
        plt.rc("text", usetex=True)
        plt.rcParams.update({"font.size": 24})
        plt.rcParams.update({"lines.linewidth": 3})
        plt.rcParams.update({"lines.markersize": 10})

    elif target == "presentation":
        plt.rc("font", family="Helvetica")
        plt.rc("text", usetex=False)
        plt.rcParams.update({"font.size": 26})
        plt.rcParams.update({"lines.linewidth": 3})


def set_plot_color(fig, legend=None, plot_color="white"):  # noqa: C901
    """Set plot color scheme (black or white)"""
    if plot_color == "black":
        facecolor = "black"
        linecolor = "white"
    elif plot_color == "navy":
        facecolor = "#0C2037"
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


def plot_regions(ax, COLORS):
    """Plot the regions in the environment"""
    # Unsafe region
    unsafe_rect = plt.Rectangle((3, 3), 3, 3, color=COLORS["Unsafe"], alpha=0.8)
    ax.text(
        4.5, 4.5, "Unsafe", ha="center", va="center", fontweight="bold", color=COLORS["UnsafeText"]
    )
    ax.add_patch(unsafe_rect)

    # Region A
    region_A_rect = plt.Rectangle((7, 1), 2, 2, color=COLORS["A"], alpha=0.2)
    ax.text(8, 2, "A", ha="center", va="center", fontweight="bold", color=COLORS["A"])
    ax.add_patch(region_A_rect)

    # Region B
    region_B_rect = plt.Rectangle((1, 7), 2, 2, color=COLORS["B"], alpha=0.2)
    ax.text(2, 8, "B", ha="center", va="center", fontweight="bold", color=COLORS["B"])
    ax.add_patch(region_B_rect)

    # Region C
    region_C_rect = plt.Rectangle((7, 7), 2, 2, color=COLORS["C"], alpha=0.2)
    # Add text label for Region C
    ax.text(8, 8, "C", ha="center", va="center", fontweight="bold", color=COLORS["C"])
    ax.add_patch(region_C_rect)

    # Environment bounds
    # ax.set_xlim(0, 10)
    # ax.set_ylim(0, 10)
    # ax.set_xlabel("X position")
    # ax.set_ylabel("Y position")
    return ax


def visualize_simulation(trajectories, filename, plot_color="white", target="paper"):
    """Visualize the robot's trajectory and environment"""
    set_plot_params(target=target)
    if not plot_color == "white":
        CLRS = CLRS_BLACK
        COLORS = COLORS_BLACK

    fig, ax = plt.subplots(figsize=(10, 10), dpi=750)

    for i, traj in enumerate(trajectories):
        # Plot trajectory
        ax.plot(traj[:, 0], traj[:, 1], color=CLRS[i], marker=MRKRS[i], label=f"{label[i]}")
    ax = plot_regions(ax, COLORS)

    if not plot_color == "white":
        ax.scatter([1], [1], color="white", marker="*", s=300, label="Start", zorder=4)
    else:
        ax.scatter([1], [1], color="black", marker="*", s=300, label="Start", zorder=4)

    ax.set_aspect("equal", "box")

    legend = fig.legend(ncol=2, loc="lower center")

    set_plot_color(fig, legend=legend, plot_color=plot_color)
    ax.tick_params(axis="both", length=0, labelbottom=False, labelleft=False)

    plt.tight_layout()
    plt.savefig(f"{filename}", facecolor=fig.get_facecolor())


def visualize_data_trajectories(trajectory, filename):
    """Visualize the robot's trajectory and environment"""
    fig, axs = plt.subplots(2, 3, figsize=(15, 10), sharex=True, sharey=True)
    ax = [item for sublist in axs for item in sublist]
    t_list = [[2 * i, 2 * i + 1] for i in range(len(trajectory) // 2)]

    for i, (t1, t2) in enumerate(t_list[:-1]):
        ax[i].set_aspect("equal", adjustable="box")  # Equal aspect ratio

        # Plot trajectory
        ax[i].plot(
            trajectory[t1][:, 0],
            trajectory[t1][:, 1],
            "-",
            color=COLORS["R1"],
            marker="o",
        )
        ax[i].plot(
            trajectory[t2][:, 0],
            trajectory[t2][:, 1],
            "-",
            color=COLORS["R2"],
            marker="o",
        )

        ax[i] = plot_regions(ax[i])

    # Plot trajectory
    ax[-1].set_aspect("equal", adjustable="box")  # Equal aspect ratio
    t1, t2 = t_list[-1]

    ax[-1].plot(
        trajectory[t1][:, 0],
        trajectory[t1][:, 1],
        "-",
        color=COLORS["R1"],
        label="Robot 0",
        marker="o",
    )
    ax[-1].plot(
        trajectory[t2][:, 0],
        trajectory[t2][:, 1],
        "-",
        color=COLORS["R2"],
        label="Robot 1",
        marker="o",
    )

    ax[-1] = plot_regions(ax[-1])

    fig.tight_layout()

    fig.legend(ncol=2, loc="upper right")
    fig.suptitle("Robot Trajectory Dataset")
    plt.savefig(f"./robotics/results/{filename}.png")
