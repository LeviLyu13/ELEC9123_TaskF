"""
visualization.py

Generate Plot 1 to Plot 11.
This module only reads saved experiment data and generates figures. It does not train PPO or regenerate evaluation data.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

# Use a non-interactive backend for figure generation.
matplotlib.use(
    "Agg"
)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import Config


# =====================================================
# Project Paths
# =====================================================

RESULT_FOLDER = Path(
    "results"
)

LOG_FOLDER = Path(
    "logs"
)

FIGURE_FOLDER = Path(
    "figures"
)


# =====================================================
# Received-Power Data Paths
# =====================================================

RECEIVED_POWER_DISTANCE_PATH = (
    RESULT_FOLDER
    / "received_power_distance.csv"
)

RECEIVED_POWER_TRANSMIT_PATH = (
    RESULT_FOLDER
    / "received_power_transmit.csv"
)


# =====================================================
# Benchmark Data Paths
# =====================================================

DETERMINISTIC_RANDOM_PATH = (
    RESULT_FOLDER
    / "deterministic_random.csv"
)

DETERMINISTIC_MRT_PATH = (
    RESULT_FOLDER
    / "deterministic_mrt.csv"
)

OPTIMIZED_RANDOM_PATH = (
    RESULT_FOLDER
    / "optimized_random.csv"
)

OPTIMIZED_MRT_PATH = (
    RESULT_FOLDER
    / "optimized_mrt.csv"
)


# =====================================================
# Multiple-Episode Trajectory Paths
# =====================================================

DETERMINISTIC_TRAJECTORIES_PATH = (
    RESULT_FOLDER
    / "deterministic_trajectories.npy"
)

DETERMINISTIC_USER_POSITIONS_PATH = (
    RESULT_FOLDER
    / "deterministic_user_positions.npy"
)

OPTIMIZED_TRAJECTORIES_PATH = (
    RESULT_FOLDER
    / "optimized_trajectories.npy"
)

OPTIMIZED_USER_POSITIONS_PATH = (
    RESULT_FOLDER
    / "optimized_user_positions.npy"
)


# =====================================================
# PPO Training Log Path
# =====================================================

TRAINING_MONITOR_PATH = (
    LOG_FOLDER
    / "ppo_training.monitor.csv"
)

# =====================================================
# Figure Paths
# =====================================================

PLOT_1_PATH = FIGURE_FOLDER / "plot1.png"

PLOT_2_PATH = FIGURE_FOLDER / "plot2.png"

PLOT_3_PATH = FIGURE_FOLDER / "plot3.png"

PLOT_4_PATH = FIGURE_FOLDER / "plot4.png"

PLOT_5_PATH = FIGURE_FOLDER / "plot5.png"

PLOT_6_PATH = FIGURE_FOLDER / "plot6.png"

PLOT_7_PATH = FIGURE_FOLDER / "plot7.png"

PLOT_8_PATH = FIGURE_FOLDER / "plot8.png"

PLOT_9_PATH = FIGURE_FOLDER / "plot9.png"

PLOT_10_PATH = FIGURE_FOLDER / "plot10.png"

PLOT_11_PATH = FIGURE_FOLDER / "plot11.png"


# =====================================================
# Visualization Parameters
# =====================================================

NUMBER_OF_VISUALIZATION_EPISODES = 16

EPISODE_GRID_ROWS = 4

EPISODE_GRID_COLUMNS = 4

ROLLING_WINDOW = 20

FIGURE_DPI = 300

GRID_ALPHA = 0.30


# =====================================================
# Common Colours
# =====================================================

COLOUR_1 = "tab:blue"

COLOUR_2 = "tab:orange"

COLOUR_3 = "tab:green"

COLOUR_4 = "tab:red"

RANDOM_COLOUR = "tab:orange"

MRT_COLOUR = "tab:blue"

START_COLOUR = "tab:green"

END_COLOUR = "tab:red"

USER_COLOUR = "black"

DWELL_COLOUR = "tab:purple"


# =====================================================
# Configure Matplotlib
# =====================================================

def configure_plot_style() -> None:
    """
    Configure the common Matplotlib style.
    """

    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "legend.fontsize": 9,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "axes.grid": True,
            "grid.alpha": GRID_ALPHA,
            "grid.linestyle": "--",
            "lines.linewidth": 2.0,
            "savefig.dpi": FIGURE_DPI
        }
    )


# =====================================================
# File Validation
# =====================================================

def require_file(
    file_path: Path
) -> Path:
    """
    Check whether a required input file exists.
    """

    if not file_path.exists():

        raise FileNotFoundError(
            "Required input file was not found: "
            f"{file_path}"
        )

    return file_path


# =====================================================
# CSV Loading
# =====================================================

def load_csv_data(
    file_path: Path,
    required_columns: list[str]
) -> pd.DataFrame:
    """
    Load and validate one CSV data file.
    """

    require_file(
        file_path
    )

    dataframe = pd.read_csv(
        file_path
    )

    if dataframe.empty:

        raise ValueError(
            f"The CSV file is empty: {file_path}"
        )

    missing_columns = [
        column_name
        for column_name
        in required_columns
        if column_name not in dataframe.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Missing columns in {file_path}: "
            f"{missing_columns}"
        )

    return dataframe


# =====================================================
# NumPy Loading
# =====================================================

def load_numpy_data(
    file_path: Path
) -> np.ndarray:
    """
    Load and validate one NumPy data file.
    """

    require_file(
        file_path
    )

    data_array = np.load(
        file_path,
        allow_pickle=False
    )

    if data_array.size == 0:

        raise ValueError(
            f"The NumPy file is empty: {file_path}"
        )

    if not np.all(
        np.isfinite(
            data_array
        )
    ):

        raise ValueError(
            f"The NumPy file contains non-finite values: "
            f"{file_path}"
        )

    return np.asarray(
        data_array
    )


# =====================================================
# Figure Saving
# =====================================================

def save_figure(
    figure: plt.Figure,
    output_path: Path
) -> None:
    """
    Save and close one Matplotlib figure.
    """

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    figure.savefig(
        output_path,
        dpi=FIGURE_DPI,
        bbox_inches="tight"
    )

    plt.close(
        figure
    )


# =====================================================
# Throughput Calculations
# =====================================================

def calculate_episode_sum_throughput(
    dataframe: pd.DataFrame
) -> float:
    """
    Calculate the episode sum throughput.
    """

    return float(
        dataframe[
            "Sum Rate (bit/s/Hz)"
        ].sum()
    )


def calculate_user_episode_throughput(
    dataframe: pd.DataFrame,
    user_number: int
) -> float:
    """
    Calculate one user's episode throughput.
    """

    column_name = (
        f"User {user_number} Rate (bit/s/Hz)"
    )

    if column_name not in dataframe.columns:

        raise ValueError(
            f"Missing user-rate column: {column_name}"
        )

    return float(
        dataframe[
            column_name
        ].sum()
    )


# =====================================================
# Benchmark Data Loading
# =====================================================

def load_benchmark_data() -> dict[
    str,
    pd.DataFrame
]:
    """
    Load the four trajectory and beamforming benchmarks.
    """

    required_columns = [
        "Step",
        "Sum Rate (bit/s/Hz)",
        "User 1 Rate (bit/s/Hz)",
        "User 2 Rate (bit/s/Hz)"
    ]

    benchmark_data = {
        "deterministic_random": load_csv_data(
            DETERMINISTIC_RANDOM_PATH,
            required_columns
        ),
        "deterministic_mrt": load_csv_data(
            DETERMINISTIC_MRT_PATH,
            required_columns
        ),
        "optimized_random": load_csv_data(
            OPTIMIZED_RANDOM_PATH,
            required_columns
        ),
        "optimized_mrt": load_csv_data(
            OPTIMIZED_MRT_PATH,
            required_columns
        )
    }

    return benchmark_data


# =====================================================
# Plot 1: Received Power in Watts
# =====================================================

def plot_1_received_power_w() -> Path:
    """
    Plot received power in Watts versus distance.
    """

    required_columns = [
        "distance_m",
        "received_power_w_eta_2_0",
        "received_power_w_eta_2_5",
        "received_power_w_eta_3_0",
        "received_power_w_eta_3_5"
    ]

    dataframe = load_csv_data(
        RECEIVED_POWER_DISTANCE_PATH,
        required_columns
    )

    distance_array = dataframe[
        "distance_m"
    ].to_numpy(
        dtype=float
    )

    curve_settings = [
        (
            2.0,
            "received_power_w_eta_2_0",
            COLOUR_1
        ),
        (
            2.5,
            "received_power_w_eta_2_5",
            COLOUR_2
        ),
        (
            3.0,
            "received_power_w_eta_3_0",
            COLOUR_3
        ),
        (
            3.5,
            "received_power_w_eta_3_5",
            COLOUR_4
        )
    ]

    figure, axis = plt.subplots(
        figsize=(8, 5.5)
    )

    for (
        path_loss_exponent,
        column_name,
        colour
    ) in curve_settings:

        axis.plot(
            distance_array,
            dataframe[
                column_name
            ].to_numpy(
                dtype=float
            ),
            color=colour,
            label=(
                rf"$\eta={path_loss_exponent}$"
            )
        )

    axis.set_xscale(
        "log"
    )

    axis.set_yscale(
        "log"
    )

    axis.set_xlabel(
        "Communication Distance (m)"
    )

    axis.set_ylabel(
        "Received Power (W)"
    )

    axis.set_title(
        "Received Power versus Communication Distance"
    )

    axis.legend(
        title="Path-Loss Exponent"
    )

    figure.tight_layout()

    save_figure(
        figure,
        PLOT_1_PATH
    )

    return PLOT_1_PATH


# =====================================================
# Plot 2: Received Power in dBW
# =====================================================

def plot_2_received_power_dbw() -> Path:
    """
    Plot received power in dBW versus distance.
    """

    required_columns = [
        "distance_m",
        "received_power_dbw_eta_2_0",
        "received_power_dbw_eta_2_5",
        "received_power_dbw_eta_3_0",
        "received_power_dbw_eta_3_5"
    ]

    dataframe = load_csv_data(
        RECEIVED_POWER_DISTANCE_PATH,
        required_columns
    )

    distance_array = dataframe[
        "distance_m"
    ].to_numpy(
        dtype=float
    )

    curve_settings = [
        (
            2.0,
            "received_power_dbw_eta_2_0",
            COLOUR_1
        ),
        (
            2.5,
            "received_power_dbw_eta_2_5",
            COLOUR_2
        ),
        (
            3.0,
            "received_power_dbw_eta_3_0",
            COLOUR_3
        ),
        (
            3.5,
            "received_power_dbw_eta_3_5",
            COLOUR_4
        )
    ]

    figure, axis = plt.subplots(
        figsize=(8, 5.5)
    )

    for (
        path_loss_exponent,
        column_name,
        colour
    ) in curve_settings:

        axis.plot(
            distance_array,
            dataframe[
                column_name
            ].to_numpy(
                dtype=float
            ),
            color=colour,
            label=(
                rf"$\eta={path_loss_exponent}$"
            )
        )

    axis.set_xscale(
        "log"
    )

    axis.set_xlabel(
        "Communication Distance (m)"
    )

    axis.set_ylabel(
        "Received Power (dBW)"
    )

    axis.set_title(
        "Received Power versus Communication Distance"
    )

    axis.legend(
        title="Path-Loss Exponent"
    )

    figure.tight_layout()

    save_figure(
        figure,
        PLOT_2_PATH
    )

    return PLOT_2_PATH


# =====================================================
# Plot 3: Received Power versus Power Budget
# =====================================================

def plot_3_received_power_w() -> Path:
    """
    Plot received power in Watts versus transmit power.
    """

    required_columns = [
        "transmit_power_w",
        "received_power_w_k_1",
        "received_power_w_k_2",
        "received_power_w_k_3",
        "received_power_w_k_4"
    ]

    dataframe = load_csv_data(
        RECEIVED_POWER_TRANSMIT_PATH,
        required_columns
    )

    transmit_power_array = dataframe[
        "transmit_power_w"
    ].to_numpy(
        dtype=float
    )

    curve_settings = [
        (
            1,
            "received_power_w_k_1",
            COLOUR_1
        ),
        (
            2,
            "received_power_w_k_2",
            COLOUR_2
        ),
        (
            3,
            "received_power_w_k_3",
            COLOUR_3
        ),
        (
            4,
            "received_power_w_k_4",
            COLOUR_4
        )
    ]

    figure, axis = plt.subplots(
        figsize=(8, 5.5)
    )

    for (
        number_of_users,
        column_name,
        colour
    ) in curve_settings:

        axis.plot(
            transmit_power_array,
            dataframe[
                column_name
            ].to_numpy(
                dtype=float
            ),
            color=colour,
            label=(
                rf"$K={number_of_users}$"
            )
        )

    axis.set_xlabel(
        "Total Transmit Power Budget (W)"
    )

    axis.set_ylabel(
        "Received Power per User (W)"
    )

    axis.set_title(
        "Received Power versus Transmit Power Budget"
    )

    axis.ticklabel_format(
        axis="y",
        style="scientific",
        scilimits=(0, 0)
    )

    axis.legend(
        title="Number of Users"
    )

    figure.tight_layout()

    save_figure(
        figure,
        PLOT_3_PATH
    )

    return PLOT_3_PATH


# =====================================================
# Plot 4: Received Power in dBW versus Power Budget
# =====================================================

def plot_4_received_power_dbw() -> Path:
    """
    Plot received power in dBW versus transmit power.
    """

    required_columns = [
        "transmit_power_w",
        "received_power_dbw_k_1",
        "received_power_dbw_k_2",
        "received_power_dbw_k_3",
        "received_power_dbw_k_4"
    ]

    dataframe = load_csv_data(
        RECEIVED_POWER_TRANSMIT_PATH,
        required_columns
    )

    transmit_power_array = dataframe[
        "transmit_power_w"
    ].to_numpy(
        dtype=float
    )

    curve_settings = [
        (
            1,
            "received_power_dbw_k_1",
            COLOUR_1
        ),
        (
            2,
            "received_power_dbw_k_2",
            COLOUR_2
        ),
        (
            3,
            "received_power_dbw_k_3",
            COLOUR_3
        ),
        (
            4,
            "received_power_dbw_k_4",
            COLOUR_4
        )
    ]

    figure, axis = plt.subplots(
        figsize=(8, 5.5)
    )

    for (
        number_of_users,
        column_name,
        colour
    ) in curve_settings:

        axis.plot(
            transmit_power_array,
            dataframe[
                column_name
            ].to_numpy(
                dtype=float
            ),
            color=colour,
            label=(
                rf"$K={number_of_users}$"
            )
        )

    axis.set_xlabel(
        "Total Transmit Power Budget (W)"
    )

    axis.set_ylabel(
        "Received Power per User (dBW)"
    )

    axis.set_title(
        "Received Power versus Transmit Power Budget"
    )

    axis.legend(
        title="Number of Users"
    )

    figure.tight_layout()

    save_figure(
        figure,
        PLOT_4_PATH
    )

    return PLOT_4_PATH


# =====================================================
# Plot 5: Deterministic Sum Throughput
# =====================================================

def plot_5_deterministic_sum_throughput() -> Path:
    """
    Compare deterministic Random and MRT sum throughput.
    """

    benchmark_data = load_benchmark_data()

    throughput_values = [
        calculate_episode_sum_throughput(
            benchmark_data[
                "deterministic_random"
            ]
        ),
        calculate_episode_sum_throughput(
            benchmark_data[
                "deterministic_mrt"
            ]
        )
    ]

    figure, axis = plt.subplots(
        figsize=(7, 5.5)
    )

    bars = axis.bar(
        [
            "Random Beamforming",
            "MRT Beamforming"
        ],
        throughput_values,
        color=[
            RANDOM_COLOUR,
            MRT_COLOUR
        ],
        width=0.60
    )

    axis.set_ylabel(
        "Episode Sum Throughput (bit/s/Hz)"
    )

    axis.set_title(
        "Deterministic-Trajectory Sum Throughput"
    )

    axis.bar_label(
        bars,
        fmt="%.2f",
        padding=4
    )

    axis.set_ylim(
        0.0,
        max(
            throughput_values
        ) * 1.15
    )

    figure.tight_layout()

    save_figure(
        figure,
        PLOT_5_PATH
    )

    return PLOT_5_PATH


# =====================================================
# Multiple-Episode Data Validation
# =====================================================

def validate_multiple_episode_data(
    trajectory_history: np.ndarray,
    user_position_history: np.ndarray,
    cfg: Config
) -> None:
    """
    Validate multiple trajectory and user-position episodes.
    """

    expected_trajectory_shape = (
        NUMBER_OF_VISUALIZATION_EPISODES,
        cfg.episode_length + 1,
        3
    )

    expected_user_position_shape = (
        NUMBER_OF_VISUALIZATION_EPISODES,
        cfg.num_users,
        3
    )

    if (
        trajectory_history.shape
        != expected_trajectory_shape
    ):

        raise ValueError(
            "Unexpected trajectory-history shape: "
            f"{trajectory_history.shape}. "
            f"Expected: {expected_trajectory_shape}"
        )

    if (
        user_position_history.shape
        != expected_user_position_shape
    ):

        raise ValueError(
            "Unexpected user-position-history shape: "
            f"{user_position_history.shape}. "
            f"Expected: {expected_user_position_shape}"
        )

    expected_start_positions = np.repeat(
        np.asarray(
            cfg.start_position,
            dtype=float
        )[None, :],
        NUMBER_OF_VISUALIZATION_EPISODES,
        axis=0
    )

    expected_end_positions = np.repeat(
        np.asarray(
            cfg.end_position,
            dtype=float
        )[None, :],
        NUMBER_OF_VISUALIZATION_EPISODES,
        axis=0
    )

    if not np.allclose(
        trajectory_history[
            :,
            0,
            :
        ],
        expected_start_positions,
        rtol=0.0,
        atol=1e-9
    ):

        raise ValueError(
            "At least one trajectory has an incorrect "
            "initial position."
        )

    if not np.allclose(
        trajectory_history[
            :,
            -1,
            :
        ],
        expected_end_positions,
        rtol=0.0,
        atol=1e-9
    ):

        raise ValueError(
            "At least one trajectory has an incorrect "
            "final position."
        )


# =====================================================
# Add One Episode to an Axis
# =====================================================

def add_episode_to_axis(
    axis: plt.Axes,
    trajectory: np.ndarray,
    user_positions: np.ndarray,
    cfg: Config,
    episode_number: int,
    trajectory_colour: str,
    show_dwell_locations: bool
) -> None:
    """
    Add one trajectory episode to one subplot.
    """

    trajectory_x = trajectory[
        :,
        0
    ]

    trajectory_y = trajectory[
        :,
        1
    ]

    axis.plot(
        trajectory_x,
        trajectory_y,
        color=trajectory_colour,
        linewidth=1.5,
        label="UAV Trajectory",
        zorder=2
    )

    axis.scatter(
        trajectory_x[0],
        trajectory_y[0],
        color=START_COLOUR,
        marker="o",
        s=40,
        label="Start",
        zorder=5
    )

    axis.scatter(
        trajectory_x[-1],
        trajectory_y[-1],
        color=END_COLOUR,
        marker="X",
        s=45,
        label="End",
        zorder=5
    )

    axis.scatter(
        user_positions[
            :,
            0
        ],
        user_positions[
            :,
            1
        ],
        color=USER_COLOUR,
        marker="^",
        s=35,
        label="Ground Users",
        zorder=5
    )

    for user_index, user_position in enumerate(
        user_positions,
        start=1
    ):

        axis.annotate(
            f"U{user_index}",
            (
                user_position[0],
                user_position[1]
            ),
            xytext=(3, 3),
            textcoords="offset points",
            fontsize=7
        )

    if show_dwell_locations:

        movement_array = np.diff(
            trajectory[
                :,
                :2
            ],
            axis=0
        )

        horizontal_step_distances = np.linalg.norm(
            movement_array,
            axis=1
        )

        hover_mask = np.isclose(
            horizontal_step_distances,
            0.0,
            rtol=0.0,
            atol=1e-9
        )

        hover_positions = trajectory[
            1:,
            :2
        ][
            hover_mask
        ]

        if len(
            hover_positions
        ) > 0:

            unique_hover_positions, hover_counts = (
                np.unique(
                    hover_positions,
                    axis=0,
                    return_counts=True
                )
            )

            marker_sizes = np.minimum(
                15.0
                + 2.0
                * hover_counts,
                250.0
            )

            axis.scatter(
                unique_hover_positions[
                    :,
                    0
                ],
                unique_hover_positions[
                    :,
                    1
                ],
                s=marker_sizes,
                color=DWELL_COLOUR,
                alpha=0.40,
                label="Dwelling",
                zorder=3
            )

    axis.set_xlim(
        cfg.x_min - 5.0,
        cfg.x_max + 5.0
    )

    axis.set_ylim(
        cfg.y_min - 5.0,
        cfg.y_max + 5.0
    )

    axis.set_aspect(
        "equal",
        adjustable="box"
    )

    axis.set_xticks(
        [
            0,
            50,
            100
        ]
    )

    axis.set_yticks(
        [
            0,
            50,
            100
        ]
    )

    axis.set_title(
        f"Episode {episode_number}",
        fontsize=9
    )

    axis.grid(
        True,
        alpha=0.25
    )


# =====================================================
# Multiple-Episode Grid Plot
# =====================================================

def plot_multiple_episode_grid(
    trajectory_path: Path,
    user_position_path: Path,
    output_path: Path,
    figure_title: str,
    trajectory_colour: str,
    show_dwell_locations: bool,
    cfg: Config
) -> Path:
    """
    Generate a 4-by-4 trajectory episode grid.
    """

    trajectory_history = load_numpy_data(
        trajectory_path
    )

    user_position_history = load_numpy_data(
        user_position_path
    )

    validate_multiple_episode_data(
        trajectory_history,
        user_position_history,
        cfg
    )

    figure, axes = plt.subplots(
        nrows=EPISODE_GRID_ROWS,
        ncols=EPISODE_GRID_COLUMNS,
        figsize=(14, 14),
        sharex=True,
        sharey=True
    )

    flattened_axes = axes.flatten()

    for episode_index in range(
        NUMBER_OF_VISUALIZATION_EPISODES
    ):

        axis = flattened_axes[
            episode_index
        ]

        add_episode_to_axis(
            axis=axis,
            trajectory=trajectory_history[
                episode_index
            ],
            user_positions=user_position_history[
                episode_index
            ],
            cfg=cfg,
            episode_number=episode_index + 1,
            trajectory_colour=trajectory_colour,
            show_dwell_locations=(
                show_dwell_locations
            )
        )

    # Add labels only to the outer subplots.
    for row_index in range(
        EPISODE_GRID_ROWS
    ):

        axes[
            row_index,
            0
        ].set_ylabel(
            "Y Coordinate (m)"
        )

    for column_index in range(
        EPISODE_GRID_COLUMNS
    ):

        axes[
            -1,
            column_index
        ].set_xlabel(
            "X Coordinate (m)"
        )

    legend_handles, legend_labels = (
        flattened_axes[0]
        .get_legend_handles_labels()
    )

    figure.legend(
        legend_handles,
        legend_labels,
        loc="lower center",
        ncol=len(
            legend_labels
        ),
        bbox_to_anchor=(
            0.5,
            0.01
        )
    )

    figure.suptitle(
        figure_title,
        fontsize=16
    )

    figure.tight_layout(
        rect=(
            0.0,
            0.05,
            1.0,
            0.97
        )
    )

    save_figure(
        figure,
        output_path
    )

    return output_path


# =====================================================
# Plot 6: 16 Deterministic Episodes
# =====================================================

def plot_6_deterministic_trajectories(
    cfg: Config
) -> Path:
    """
    Plot 16 deterministic trajectory episodes.
    """

    return plot_multiple_episode_grid(
        trajectory_path=(
            DETERMINISTIC_TRAJECTORIES_PATH
        ),
        user_position_path=(
            DETERMINISTIC_USER_POSITIONS_PATH
        ),
        output_path=PLOT_6_PATH,
        figure_title=(
            "Deterministic UAV Trajectories "
            "for 16 Episodes"
        ),
        trajectory_colour=COLOUR_1,
        show_dwell_locations=False,
        cfg=cfg
    )


# =====================================================
# Plot 7: Deterministic Individual Throughput
# =====================================================

def plot_7_deterministic_user_throughput() -> Path:
    """
    Compare deterministic individual-user throughput.
    """

    benchmark_data = load_benchmark_data()

    user_numbers = [
        1,
        2
    ]

    random_throughput = [
        calculate_user_episode_throughput(
            benchmark_data[
                "deterministic_random"
            ],
            user_number
        )
        for user_number in user_numbers
    ]

    mrt_throughput = [
        calculate_user_episode_throughput(
            benchmark_data[
                "deterministic_mrt"
            ],
            user_number
        )
        for user_number in user_numbers
    ]

    maximum_throughput = max(
        random_throughput
        + mrt_throughput
    )

    figure, axes = plt.subplots(
        nrows=1,
        ncols=2,
        figsize=(10, 5.5),
        sharey=True
    )

    for user_index, axis in enumerate(
        axes
    ):

        throughput_values = [
            random_throughput[
                user_index
            ],
            mrt_throughput[
                user_index
            ]
        ]

        bars = axis.bar(
            [
                "Random",
                "MRT"
            ],
            throughput_values,
            color=[
                RANDOM_COLOUR,
                MRT_COLOUR
            ],
            width=0.60
        )

        axis.set_title(
            f"User {user_index + 1}"
        )

        axis.set_xlabel(
            "Beamforming Method"
        )

        axis.set_ylim(
            0.0,
            maximum_throughput * 1.15
        )

        axis.bar_label(
            bars,
            fmt="%.2f",
            padding=4
        )

    axes[0].set_ylabel(
        "Episode Throughput (bit/s/Hz)"
    )

    figure.suptitle(
        "Deterministic-Trajectory Individual Throughput"
    )

    figure.tight_layout()

    save_figure(
        figure,
        PLOT_7_PATH
    )

    return PLOT_7_PATH


# =====================================================
# Load Training Monitor
# =====================================================

def load_training_monitor(
    monitor_path: Path
) -> pd.DataFrame:
    """
    Load one Stable-Baselines3 monitor CSV.
    """

    require_file(
        monitor_path
    )

    monitor_dataframe = pd.read_csv(
        monitor_path,
        comment="#"
    )

    required_columns = [
        "r",
        "l"
    ]

    missing_columns = [
        column_name
        for column_name
        in required_columns
        if column_name not in monitor_dataframe.columns
    ]

    if missing_columns:

        raise ValueError(
            "Training monitor is missing columns: "
            f"{missing_columns}"
        )

    monitor_dataframe = (
        monitor_dataframe
        .dropna(
            subset=required_columns
        )
        .copy()
    )

    if monitor_dataframe.empty:

        raise ValueError(
            "Training monitor does not contain "
            "completed episodes."
        )

    monitor_dataframe[
        "training_step"
    ] = monitor_dataframe[
        "l"
    ].cumsum()

    monitor_dataframe[
        "rolling_reward"
    ] = (
        monitor_dataframe[
            "r"
        ]
        .rolling(
            window=ROLLING_WINDOW,
            min_periods=1
        )
        .mean()
    )

    return monitor_dataframe


# =====================================================
# Plot 8: PPO Convergence
# =====================================================

def plot_8_ppo_convergence() -> Path:
    """
    Plot PPO training episode return and rolling mean.
    """

    monitor_dataframe = load_training_monitor(
        TRAINING_MONITOR_PATH
    )

    training_steps = monitor_dataframe[
        "training_step"
    ].to_numpy(
        dtype=float
    )

    episode_rewards = monitor_dataframe[
        "r"
    ].to_numpy(
        dtype=float
    )

    rolling_rewards = monitor_dataframe[
        "rolling_reward"
    ].to_numpy(
        dtype=float
    )

    figure, axis = plt.subplots(
        figsize=(8.5, 5.5)
    )

    axis.plot(
        training_steps,
        episode_rewards,
        color=COLOUR_1,
        alpha=0.25,
        linewidth=1.0,
        label="Episode Return"
    )

    axis.plot(
        training_steps,
        rolling_rewards,
        color=COLOUR_4,
        linewidth=2.5,
        label=(
            f"{ROLLING_WINDOW}-Episode Rolling Mean"
        )
    )

    axis.set_xlabel(
        "Training Step"
    )

    axis.set_ylabel(
        "Episode Return"
    )

    axis.set_title(
        "PPO Training Convergence"
    )

    axis.legend(
        loc="best"
    )

    figure.tight_layout()

    save_figure(
        figure,
        PLOT_8_PATH
    )

    return PLOT_8_PATH


# =====================================================
# Plot 9: 16 Optimized Episodes
# =====================================================

def plot_9_optimized_trajectories(
    cfg: Config
) -> Path:
    """
    Plot 16 PPO-optimized trajectory episodes.
    """

    return plot_multiple_episode_grid(
        trajectory_path=(
            OPTIMIZED_TRAJECTORIES_PATH
        ),
        user_position_path=(
            OPTIMIZED_USER_POSITIONS_PATH
        ),
        output_path=PLOT_9_PATH,
        figure_title=(
            "PPO-Optimized UAV Trajectories "
            "for 16 Episodes"
        ),
        trajectory_colour=COLOUR_3,
        show_dwell_locations=True,
        cfg=cfg
    )


# =====================================================
# Plot 10: Four-Case Individual Throughput
# =====================================================

def plot_10_four_case_user_throughput() -> Path:
    """
    Compare user throughput for all four benchmarks.
    """

    benchmark_data = load_benchmark_data()

    benchmark_keys = [
        "deterministic_random",
        "deterministic_mrt",
        "optimized_random",
        "optimized_mrt"
    ]

    benchmark_labels = [
        "Deterministic\nRandom",
        "Deterministic\nMRT",
        "Optimized\nRandom",
        "Optimized\nMRT"
    ]

    benchmark_colours = [
        "tab:gray",
        MRT_COLOUR,
        RANDOM_COLOUR,
        COLOUR_3
    ]

    figure, axes = plt.subplots(
        nrows=1,
        ncols=2,
        figsize=(13, 5.5)
    )

    for user_index, axis in enumerate(
        axes,
        start=1
    ):

        throughput_values = [
            calculate_user_episode_throughput(
                benchmark_data[
                    benchmark_key
                ],
                user_index
            )
            for benchmark_key
            in benchmark_keys
        ]

        bars = axis.bar(
            benchmark_labels,
            throughput_values,
            color=benchmark_colours,
            width=0.68
        )

        axis.set_title(
            f"User {user_index}"
        )

        axis.set_xlabel(
            "Trajectory and Beamforming Combination"
        )

        axis.set_ylabel(
            "Episode Throughput (bit/s/Hz)"
        )

        axis.set_ylim(
            0.0,
            max(
                throughput_values
            ) * 1.18
        )

        axis.bar_label(
            bars,
            fmt="%.1f",
            padding=4,
            fontsize=8
        )

    figure.suptitle(
        "Individual Throughput for Four Benchmark Cases"
    )

    figure.tight_layout()

    save_figure(
        figure,
        PLOT_10_PATH
    )

    return PLOT_10_PATH


# =====================================================
# Plot 11: Four-Case Sum Throughput
# =====================================================

def plot_11_four_case_sum_throughput() -> Path:
    """
    Compare sum throughput for all four benchmarks.
    """

    benchmark_data = load_benchmark_data()

    benchmark_keys = [
        "deterministic_random",
        "deterministic_mrt",
        "optimized_random",
        "optimized_mrt"
    ]

    benchmark_labels = [
        "Deterministic\nRandom",
        "Deterministic\nMRT",
        "Optimized\nRandom",
        "Optimized\nMRT"
    ]

    throughput_values = [
        calculate_episode_sum_throughput(
            benchmark_data[
                benchmark_key
            ]
        )
        for benchmark_key
        in benchmark_keys
    ]

    benchmark_colours = [
        "tab:gray",
        MRT_COLOUR,
        RANDOM_COLOUR,
        COLOUR_3
    ]

    figure, axis = plt.subplots(
        figsize=(9, 5.8)
    )

    bars = axis.bar(
        benchmark_labels,
        throughput_values,
        color=benchmark_colours,
        width=0.68
    )

    axis.set_xlabel(
        "Trajectory and Beamforming Combination"
    )

    axis.set_ylabel(
        "Episode Sum Throughput (bit/s/Hz)"
    )

    axis.set_title(
        "Sum Throughput for Four Benchmark Cases"
    )

    axis.set_ylim(
        0.0,
        max(
            throughput_values
        ) * 1.15
    )

    axis.bar_label(
        bars,
        fmt="%.1f",
        padding=4
    )

    figure.tight_layout()

    save_figure(
        figure,
        PLOT_11_PATH
    )

    return PLOT_11_PATH


# =====================================================
# Generate Plot 1 to Plot 11
# =====================================================

def generate_all_plots() -> dict[
    str,
    Path
]:
    """
    Generate and save Plot 1 to Plot 11.
    """

    cfg = Config()

    configure_plot_style()

    output_paths = {
        "plot_1": (
            plot_1_received_power_w()
        ),
        "plot_2": (
            plot_2_received_power_dbw()
        ),
        "plot_3": (
            plot_3_received_power_w()
        ),
        "plot_4": (
            plot_4_received_power_dbw()
        ),
        "plot_5": (
            plot_5_deterministic_sum_throughput()
        ),
        "plot_6": (
            plot_6_deterministic_trajectories(
                cfg
            )
        ),
        "plot_7": (
            plot_7_deterministic_user_throughput()
        ),
        "plot_8": (
            plot_8_ppo_convergence()
        ),
        "plot_9": (
            plot_9_optimized_trajectories(
                cfg
            )
        ),
        "plot_10": (
            plot_10_four_case_user_throughput()
        ),
        "plot_11": (
            plot_11_four_case_sum_throughput()
        )
    }

    return output_paths


# =====================================================
# Print Generation Summary
# =====================================================

def print_generation_summary(
    output_paths: dict[str, Path]
) -> None:
    """
    Print all generated figure paths.
    """

    print()

    print(
        "=" * 60
    )

    print(
        "Task F Visualization Completed"
    )

    print(
        "=" * 60
    )

    for plot_name, output_path in (
        output_paths.items()
    ):

        print(
            f"{plot_name}: {output_path}"
        )

    print(
        "=" * 60
    )

    print(
        "Total figures generated:",
        len(
            output_paths
        )
    )

    print(
        "=" * 60
    )


# =====================================================
# Main Visualization
# =====================================================

def main() -> None:
    """
    Generate all required Task F figures.
    """

    output_paths = generate_all_plots()

    print_generation_summary(
        output_paths
    )


# =====================================================
# Module Execution
# =====================================================

if __name__ == "__main__":

    main()