"""
trajectory.py

Generate and replay deterministic and PPO UAV trajectories.

This module:
1. Generates a deterministic UAV action sequence.
2. Loads the optimized PPO action sequence.
3. Replays an action sequence in the UAV environment.
4. Evaluates the same trajectory using MRT and Random beamforming.
5. Saves deterministic and optimized benchmark results.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config import Config
from environment import UAVCommunicationEnv

from utils import (
    ACTION_NAMES,
    require_file,
    save_csv,
    save_numpy,
    validate_actions,
    validate_trajectory
)

# =====================================================
# Multiple-Episode Parameters
# =====================================================

NUMBER_OF_VISUALIZATION_EPISODES = 16

# =====================================================
# Calculate Required Axis Movements
# =====================================================

def calculate_required_axis_steps(
    position_difference: float,
    step_distance: float,
    tolerance: float = 1e-9
) -> int:
    """
    Calculate the number of fixed-distance movements required along one horizontal axis.
    """

    # Check that the configured movement distance is positive.
    if step_distance <= 0.0:

        raise ValueError("The step distance must be positive.")

    # Calculate the required number of movements.
    exact_number_of_steps = (
        abs(position_difference)
        /
        step_distance
    )

    # Round the value to the nearest integer.
    number_of_steps = int(
        round(exact_number_of_steps)
    )

    # Check whether the terminal position is reachable using the configured fixed movement distance.
    if not np.isclose(
            exact_number_of_steps,
            number_of_steps,
            rtol=0.0,
            atol=tolerance
    ):

        raise ValueError(
            "The terminal position cannot be reached exactly using the configured step distance."
        )

    return number_of_steps

# =====================================================
# Generate Deterministic Actions
# =====================================================

def generate_deterministic_actions(cfg: Config) -> np.ndarray:
    """
    Generate a deterministic axis-aligned UAV action sequence.
    The trajectory alternates between x-axis and y-axis movements whenever both directions are still required.
    After reaching the terminal position, the UAV hovers for the remaining episode steps.
    """

    # Convert the configured positions into NumPy arrays.
    start_position = np.asarray(
        cfg.start_position,
        dtype=float
    )

    end_position = np.asarray(
        cfg.end_position,
        dtype=float
    )

    # Read the fixed movement distance.
    step_distance = float(cfg.min_step_distance)

    # Calculate the required horizontal displacement.
    position_difference = (
        end_position[:2]
        -
        start_position[:2]
    )

    x_difference = float(position_difference[0])

    y_difference = float(position_difference[1])

    # Calculate how many movements are required along each axis.
    required_x_steps = calculate_required_axis_steps(
        position_difference=x_difference,
        step_distance=step_distance
    )

    required_y_steps = calculate_required_axis_steps(
        position_difference=y_difference,
        step_distance=step_distance
    )

    # Select the correct x-axis action.
    if x_difference > 0.0:

        x_action = 1

    elif x_difference < 0.0:

        x_action = 2

    else:

        x_action = 0

    # Select the correct y-axis action.
    if y_difference > 0.0:

        y_action = 3

    elif y_difference < 0.0:

        y_action = 4

    else:

        y_action = 0

    # Store the generated deterministic actions.
    deterministic_actions: list[int] = []

    remaining_x_steps = required_x_steps

    remaining_y_steps = required_y_steps

    # Alternate between x and y movements.
    while (
        remaining_x_steps > 0
        or remaining_y_steps > 0
    ):

        # Move along the x-axis if an x movement is required.
        if remaining_x_steps > 0:

            deterministic_actions.append(x_action)

            remaining_x_steps -= 1

        # Move along the y-axis if a y movement is required.
        if remaining_y_steps > 0:

            deterministic_actions.append(y_action)

            remaining_y_steps -= 1

    # Check whether the deterministic route is short enough.
    if len(deterministic_actions) > cfg.episode_length:

        raise ValueError(
            "The deterministic trajectory requires more steps than the configured episode length."
        )

    # Calculate the number of remaining hovering steps.
    number_of_hover_steps = (
        cfg.episode_length
        -
        len(deterministic_actions)
    )

    # Add hovering actions after reaching the terminal position.
    deterministic_actions.extend(
        [0]
        * number_of_hover_steps
    )

    # Convert the action list into an integer array.
    deterministic_actions_array = np.asarray(
        deterministic_actions,
        dtype=int
    )

    # Validate the complete action sequence.
    validated_actions = validate_actions(
        deterministic_actions_array,
        expected_steps=cfg.episode_length
    )

    return validated_actions


# =====================================================
# Load PPO Actions
# =====================================================

def load_ppo_actions(
    action_file_path: str | Path,
    expected_steps: int | None = None
) -> np.ndarray:
    """
    Load and validate a saved PPO action sequence.
    """

    # Check that the PPO action file exists.
    action_path = require_file(action_file_path)

    # Load the saved action sequence.
    actions = np.load(action_path)

    # Validate the action values and sequence length.
    validated_actions = validate_actions(
        actions,
        expected_steps=expected_steps
    )

    return validated_actions

# =====================================================
# Replay Action Sequence
# =====================================================

def replay_action_sequence(
    cfg: Config,
    actions: np.ndarray,
    beamforming_type: str,
    episode_seed: int | None = None,
    user_seed: int | None = None
) -> tuple[
    pd.DataFrame,
    np.ndarray,
    np.ndarray
]:
    """
    Replay one action sequence in the UAV environment.
    Parameters
    ----------
    cfg:
        Global Task F configuration.

    actions:
        Requested UAV action sequence.

    beamforming_type:
        Either "mrt" or "random".

    episode_seed:
        Optional Gymnasium episode seed.

    user_seed:
        Optional user-position seed.

    Returns
    -------
    evaluation_dataframe:
        Step-by-step communication and trajectory results.

    trajectory_array:
        Initial position plus one position after every action.

    user_positions:
        Ground-user positions used during this episode.
    """

    # Convert the selected beamforming method to lowercase.
    selected_beamforming_type = (beamforming_type.lower())

    # Check whether the beamforming method is supported.
    if selected_beamforming_type not in {
        "mrt",
        "random"
    }:

        raise ValueError(
            "beamforming_type must be 'mrt' or 'random'."
        )

    # Validate the requested action sequence.
    action_array = validate_actions(
        actions,
        expected_steps=cfg.episode_length
    )

    # Copy the configuration so the original object is unchanged.
    replay_cfg = deepcopy(cfg)

    # Select the beamforming method for this replay.
    replay_cfg.beamforming_type = selected_beamforming_type

    # Create the original Gymnasium environment.
    environment = UAVCommunicationEnv(replay_cfg)

    # Use the configured environment seed when no alternative episode seed is provided.
    if episode_seed is None:

        selected_episode_seed = (
            replay_cfg.environment_seed
        )

    else:

        selected_episode_seed = int(
            episode_seed
        )

    # Do not regenerate user positions unless a user-position seed is explicitly provided.
    if user_seed is None:

        reset_options = None

    else:

        reset_options = {
            "user_seed": int(
                user_seed
            )
        }

    # Reset the environment using the selected seeds.
    observation, reset_info = environment.reset(
        seed=selected_episode_seed,
        options=reset_options
    )

    # The observation is not required during fixed action-sequence replay.
    _ = observation

    # Store the user positions used in this episode.
    episode_user_positions = np.asarray(
        reset_info[
            "user_positions"
        ],
        dtype=float
    ).copy()

    # Store the initial UAV position.
    initial_position = np.asarray(
        environment.uav_position,
        dtype=float
    ).copy()

    trajectory_positions: list[np.ndarray] = [
        initial_position.copy()
    ]

    # -------------------------------------------------
    # Store Step Histories
    # -------------------------------------------------

    step_history: list[int] = []

    requested_action_history: list[int] = []

    requested_action_name_history: list[str] = []

    executed_action_history: list[int] = []

    executed_action_name_history: list[str] = []

    action_overridden_history: list[bool] = []

    position_history: list[np.ndarray] = []

    reward_history: list[float] = []

    cumulative_reward_history: list[float] = []

    sum_rate_history: list[float] = []

    distance_to_end_history: list[float] = []

    sinr_history: list[np.ndarray] = []

    rate_history: list[np.ndarray] = []

    beamforming_type_history: list[str] = []

    cumulative_reward = 0.0

    # -------------------------------------------------
    # Replay Every Requested Action
    # -------------------------------------------------

    for step_index, requested_policy_action in enumerate(
        action_array,
        start=1
    ):

        # Execute one action in the UAV environment.
        (
            next_observation,
            reward,
            terminated,
            truncated,
            info
        ) = environment.step(
            int(
                requested_policy_action
            )
        )

        # The next observation is not used during fixed replay.
        _ = next_observation

        # Extract the action requested by the stored policy.
        requested_action = int(
            info[
                "requested_action"
            ]
        )

        # Extract the action actually executed after constraints.
        executed_action = int(
            info[
                "executed_action"
            ]
        )

        # Check whether the environment changed the action.
        action_overridden = bool(
            info[
                "action_overridden"
            ]
        )

        # Extract the current UAV position.
        uav_position = np.asarray(
            info["uav_position"],
            dtype=float
        ).copy()

        # Extract the current user SINR values.
        current_sinr = np.asarray(
            info["sinr"],
            dtype=float
        ).copy()

        # Extract the current user rates.
        current_rates = np.asarray(
            info["rates"],
            dtype=float
        ).copy()

        # Extract the current sum rate.
        current_sum_rate = float(
            info["sum_rate"]
        )

        # Extract the current distance to the terminal point.
        distance_to_end = float(
            info["distance_to_end"]
        )

        # Extract the beamforming method used by the environment.
        current_beamforming_type = str(
            info.get(
                "beamforming_type",
                selected_beamforming_type
            )
        )

        # Update cumulative reward.
        cumulative_reward += float(
            reward
        )

        # -------------------------------------------------
        # Store Current-Step Data
        # -------------------------------------------------

        step_history.append(
            step_index
        )

        requested_action_history.append(
            requested_action
        )

        requested_action_name_history.append(
            ACTION_NAMES[
                requested_action
            ]
        )

        executed_action_history.append(
            executed_action
        )

        executed_action_name_history.append(
            ACTION_NAMES[
                executed_action
            ]
        )

        action_overridden_history.append(
            action_overridden
        )

        position_history.append(
            uav_position.copy()
        )

        reward_history.append(
            float(
                reward
            )
        )

        cumulative_reward_history.append(
            cumulative_reward
        )

        sum_rate_history.append(
            current_sum_rate
        )

        distance_to_end_history.append(
            distance_to_end
        )

        sinr_history.append(
            current_sinr.copy()
        )

        rate_history.append(
            current_rates.copy()
        )

        beamforming_type_history.append(
            current_beamforming_type
        )

        trajectory_positions.append(
            uav_position.copy()
        )

        # Stop if the environment ends unexpectedly early.
        if terminated or truncated:

            if step_index < len(action_array):

                raise RuntimeError(
                    "The environment ended before all actions were replayed."
                )

            break

    # Close the Gymnasium environment.
    environment.close()

    # -------------------------------------------------
    # Convert Histories into NumPy Arrays
    # -------------------------------------------------

    position_array = np.asarray(
        position_history,
        dtype=float
    )

    trajectory_array = np.asarray(
        trajectory_positions,
        dtype=float
    )

    reward_array = np.asarray(
        reward_history,
        dtype=float
    )

    cumulative_reward_array = np.asarray(
        cumulative_reward_history,
        dtype=float
    )

    sum_rate_array = np.asarray(
        sum_rate_history,
        dtype=float
    )

    distance_to_end_array = np.asarray(
        distance_to_end_history,
        dtype=float
    )

    sinr_array = np.asarray(
        sinr_history,
        dtype=float
    )

    rate_array = np.asarray(
        rate_history,
        dtype=float
    )

    # Validate the actual executed trajectory.
    validate_trajectory(
        trajectory=trajectory_array,
        start_position=np.asarray(
            replay_cfg.start_position,
            dtype=float
        ),
        end_position=np.asarray(
            replay_cfg.end_position,
            dtype=float
        ),
        step_distance=replay_cfg.min_step_distance,
        expected_steps=replay_cfg.episode_length
    )

    # -------------------------------------------------
    # Create Step-by-Step DataFrame
    # -------------------------------------------------

    evaluation_data: dict[str, Any] = {
        "Step": step_history,
        "Requested Action": requested_action_history,
        "Requested Action Name": requested_action_name_history,
        "Executed Action": executed_action_history,
        "Executed Action Name": executed_action_name_history,
        "Action Overridden": action_overridden_history,
        "UAV X (m)": position_array[:, 0],
        "UAV Y (m)": position_array[:, 1],
        "UAV Z (m)": position_array[:, 2],
        "Reward": reward_array,
        "Cumulative Reward": cumulative_reward_array,
        "Sum Rate (bit/s/Hz)": sum_rate_array,
        "Distance to End (m)": distance_to_end_array,
        "Beamforming Type": beamforming_type_history
    }

    # Add one SINR and one rate column for every user.
    for user_index in range(
        replay_cfg.num_users
    ):

        user_number = (
            user_index
            + 1
        )

        # Save the linear SINR.
        evaluation_data[
            f"User {user_number} SINR (linear)"
        ] = sinr_array[:, user_index]

        # Convert the SINR into dB.
        evaluation_data[
            f"User {user_number} SINR (dB)"
        ] = (
            10.0
            * np.log10(
                np.maximum(
                    sinr_array[:, user_index],
                    1e-12
                )
            )
        )

        # Save the user spectral efficiency.
        evaluation_data[
            f"User {user_number} Rate (bit/s/Hz)"
        ] = rate_array[:, user_index]

    # Create the final Pandas DataFrame.
    evaluation_dataframe = pd.DataFrame(
        evaluation_data
    )

    return (
        evaluation_dataframe,
        trajectory_array,
        episode_user_positions
    )


# =====================================================
# Generate Multiple Deterministic Episodes
# =====================================================

def generate_deterministic_episodes(
    cfg: Config,
    number_of_episodes: int = (
        NUMBER_OF_VISUALIZATION_EPISODES
    )
) -> tuple[
    np.ndarray,
    np.ndarray
]:
    """
    Generate multiple deterministic trajectory episodes using different user-position realizations.
    """

    # Check whether the episode count is valid.
    if number_of_episodes <= 0:

        raise ValueError(
            "The number of episodes must be positive."
        )

    # Generate one fixed deterministic action sequence.
    deterministic_actions = (
        generate_deterministic_actions(
            cfg
        )
    )

    # Store the UAV trajectory from every episode.
    trajectory_history: list[np.ndarray] = []

    # Store the user positions from every episode.
    user_position_history: list[np.ndarray] = []

    # Generate every deterministic episode.
    for episode_index in range(
        number_of_episodes
    ):

        # Use a different Gymnasium seed for each episode.
        episode_seed = (
            cfg.environment_seed
            + episode_index
        )

        # Use a different user-position seed for
        # each episode.
        user_seed = (
            cfg.random_seed
            + episode_index
        )

        # Replay the fixed deterministic actions.
        (
            evaluation_dataframe,
            episode_trajectory,
            episode_user_positions
        ) = replay_action_sequence(
            cfg=cfg,
            actions=deterministic_actions,
            beamforming_type="mrt",
            episode_seed=episode_seed,
            user_seed=user_seed
        )

        # The step-by-step DataFrame is not required for trajectory visualization.
        _ = evaluation_dataframe

        # Store the complete UAV trajectory.
        trajectory_history.append(
            episode_trajectory.copy()
        )

        # Store the corresponding user positions.
        user_position_history.append(
            episode_user_positions.copy()
        )

        print(
            f"Deterministic episode "
            f"{episode_index + 1}/"
            f"{number_of_episodes} completed."
        )

    # Convert all trajectory episodes into one array.
    trajectory_history_array = np.asarray(
        trajectory_history,
        dtype=float
    )

    # Convert all user-position episodes into one array.
    user_position_history_array = np.asarray(
        user_position_history,
        dtype=float
    )

    # Define the expected trajectory-array shape.
    expected_trajectory_shape = (
        number_of_episodes,
        cfg.episode_length + 1,
        3
    )

    # Define the expected user-position-array shape.
    expected_user_position_shape = (
        number_of_episodes,
        cfg.num_users,
        3
    )

    # Validate the trajectory-array shape.
    if (
        trajectory_history_array.shape
        != expected_trajectory_shape
    ):

        raise ValueError(
            "Unexpected deterministic trajectory-history "
            "shape: "
            f"{trajectory_history_array.shape}. "
            f"Expected: {expected_trajectory_shape}"
        )

    # Validate the user-position-array shape.
    if (
        user_position_history_array.shape
        != expected_user_position_shape
    ):

        raise ValueError(
            "Unexpected deterministic user-position "
            "history shape: "
            f"{user_position_history_array.shape}. "
            f"Expected: {expected_user_position_shape}"
        )

    # Create repeated start-position rows.
    expected_start_positions = np.repeat(
        np.asarray(
            cfg.start_position,
            dtype=float
        )[None, :],
        number_of_episodes,
        axis=0
    )

    # Create repeated end-position rows.
    expected_end_positions = np.repeat(
        np.asarray(
            cfg.end_position,
            dtype=float
        )[None, :],
        number_of_episodes,
        axis=0
    )

    # Check whether every episode starts correctly.
    if not np.allclose(
        trajectory_history_array[
            :,
            0,
            :
        ],
        expected_start_positions,
        rtol=0.0,
        atol=1e-9
    ):

        raise ValueError(
            "At least one deterministic episode has an incorrect initial UAV position."
        )

    # Check whether every episode finishes correctly.
    if not np.allclose(
        trajectory_history_array[
            :,
            -1,
            :
        ],
        expected_end_positions,
        rtol=0.0,
        atol=1e-9
    ):

        raise ValueError(
            "At least one deterministic episode has an incorrect final UAV position."
        )

    # Flatten every user-position episode into one row.
    flattened_user_positions = (
        user_position_history_array.reshape(
            number_of_episodes,
            -1
        )
    )

    # Find the unique user-position realizations.
    unique_user_position_episodes = np.unique(
        flattened_user_positions,
        axis=0
    )

    # Confirm that all episodes use different users.
    if (
        len(
            unique_user_position_episodes
        )
        != number_of_episodes
    ):

        raise ValueError(
            "The deterministic episodes do not contain unique user-position realizations."
        )

    return (
        trajectory_history_array,
        user_position_history_array
    )


# =====================================================
# Save Multiple Deterministic Episodes
# =====================================================

def save_deterministic_episodes(
    cfg: Config,
    result_folder: str | Path = "results",
    number_of_episodes: int = (
        NUMBER_OF_VISUALIZATION_EPISODES
    )
) -> dict[str, Path]:
    """
    Generate and save multiple deterministic episodes.
    """

    # Convert the result folder into a Path object.
    result_path = Path(
        result_folder
    )

    # Generate all deterministic episodes.
    (
        trajectory_history_array,
        user_position_history_array
    ) = generate_deterministic_episodes(
        cfg=cfg,
        number_of_episodes=number_of_episodes
    )

    # Define the trajectory output path.
    trajectory_output_path = (
        result_path
        / "deterministic_trajectories.npy"
    )

    # Define the user-position output path.
    user_position_output_path = (
        result_path
        / "deterministic_user_positions.npy"
    )

    # Save the complete trajectory history.
    save_numpy(
        trajectory_history_array,
        trajectory_output_path
    )

    # Save the complete user-position history.
    save_numpy(
        user_position_history_array,
        user_position_output_path
    )

    print()
    print("=" * 60)
    print("Multiple Deterministic Episodes Generated")
    print("=" * 60)

    print(
        "Number of episodes:",
        number_of_episodes
    )

    print(
        "Trajectory-history shape:",
        trajectory_history_array.shape
    )

    print(
        "User-position-history shape:",
        user_position_history_array.shape
    )

    print(
        "Saved trajectories:",
        trajectory_output_path
    )

    print(
        "Saved user positions:",
        user_position_output_path
    )

    print("=" * 60)

    return {
        "deterministic_trajectories": (
            trajectory_output_path
        ),
        "deterministic_user_positions": (
            user_position_output_path
        )
    }


# =====================================================
# Evaluate Deterministic Benchmarks
# =====================================================

def evaluate_deterministic_benchmarks(
    cfg: Config,
    result_folder: str | Path = "results"
) -> dict[str, Path]:
    """
    Evaluate the deterministic trajectory using both MRT and Random beamforming.
    """

    # Convert the result folder into a Path object.
    result_path = Path(
        result_folder
    )

    # Generate the deterministic action sequence.
    deterministic_actions = generate_deterministic_actions(
        cfg
    )

    # Replay the deterministic trajectory with MRT.
    (
        deterministic_mrt_dataframe,
        deterministic_mrt_trajectory,
        deterministic_mrt_user_positions
    ) = replay_action_sequence(
        cfg=cfg,
        actions=deterministic_actions,
        beamforming_type="mrt"
    )

    # Replay the same deterministic trajectory with Random beamforming.
    (
        deterministic_random_dataframe,
        deterministic_random_trajectory,
        deterministic_random_user_positions
    ) = replay_action_sequence(
        cfg=cfg,
        actions=deterministic_actions,
        beamforming_type="random"
    )

    # Check that both beamforming methods used the same trajectory.
    if not np.allclose(
        deterministic_mrt_trajectory,
        deterministic_random_trajectory
    ):

        raise RuntimeError(
            "The deterministic MRT and Random evaluations did not use the same trajectory."
        )

    # Check that both beamforming methods used the same user positions.
    if not np.allclose(
            deterministic_mrt_user_positions,
            deterministic_random_user_positions
    ):
        raise RuntimeError(
            "The deterministic MRT and Random evaluations did not use the same user positions."
        )

    # Define output paths.
    deterministic_actions_path = (
        result_path
        / "deterministic_actions.npy"
    )

    deterministic_trajectory_path = (
        result_path
        / "deterministic_trajectory.npy"
    )

    deterministic_mrt_path = (
        result_path
        / "deterministic_mrt.csv"
    )

    deterministic_random_path = (
        result_path
        / "deterministic_random.csv"
    )

    # Save deterministic actions and trajectory.
    save_numpy(
        deterministic_actions,
        deterministic_actions_path
    )

    save_numpy(
        deterministic_mrt_trajectory,
        deterministic_trajectory_path
    )

    # Save both benchmark DataFrames.
    save_csv(
        deterministic_mrt_dataframe,
        deterministic_mrt_path
    )

    save_csv(
        deterministic_random_dataframe,
        deterministic_random_path
    )

    return {
        "deterministic_actions": deterministic_actions_path,
        "deterministic_trajectory": deterministic_trajectory_path,
        "deterministic_mrt": deterministic_mrt_path,
        "deterministic_random": deterministic_random_path
    }

# =====================================================
# Evaluate Optimized Benchmarks
# =====================================================

def evaluate_optimized_benchmarks(
    cfg: Config,
    ppo_actions_path: str | Path = "results/ppo_actions.npy",
    result_folder: str | Path = "results"
) -> dict[str, Path]:
    """
    Replay the PPO-requested action sequence using both MRT and Random beamforming.
    """

    # Convert the result folder into a Path object.
    result_path = Path(
        result_folder
    )

    # Load the optimized PPO action sequence.
    optimized_actions = load_ppo_actions(
        action_file_path=ppo_actions_path,
        expected_steps=cfg.episode_length
    )

    # Replay the optimized trajectory with MRT.
    (
        optimized_mrt_dataframe,
        optimized_mrt_trajectory,
        optimized_mrt_user_positions
    ) = replay_action_sequence(
        cfg=cfg,
        actions=optimized_actions,
        beamforming_type="mrt"
    )

    # Replay the same optimized trajectory with Random beamforming.
    (
        optimized_random_dataframe,
        optimized_random_trajectory,
        optimized_random_user_positions
    ) = replay_action_sequence(
        cfg=cfg,
        actions=optimized_actions,
        beamforming_type="random"
    )

    # Check that both beamforming evaluations used the same trajectory.
    if not np.allclose(
        optimized_mrt_trajectory,
        optimized_random_trajectory
    ):

        raise RuntimeError(
            "The optimized MRT and Random evaluations did not use the same trajectory."
        )

    # Check that both beamforming methods used the same user positions.
    if not np.allclose(
            optimized_mrt_user_positions,
            optimized_random_user_positions
    ):
        raise RuntimeError(
            "The optimized MRT and Random evaluations did not use the same user positions."
        )

    # Define output paths.
    optimized_mrt_path = (
        result_path
        / "optimized_mrt.csv"
    )

    optimized_random_path = (
        result_path
        / "optimized_random.csv"
    )

    optimized_trajectory_path = (
        result_path
        / "optimized_trajectory.npy"
    )

    # Save the optimized benchmark data.
    save_csv(
        optimized_mrt_dataframe,
        optimized_mrt_path
    )

    save_csv(
        optimized_random_dataframe,
        optimized_random_path
    )

    save_numpy(
        optimized_mrt_trajectory,
        optimized_trajectory_path
    )

    return {
        "optimized_mrt": optimized_mrt_path,
        "optimized_random": optimized_random_path,
        "optimized_trajectory": optimized_trajectory_path
    }

# =====================================================
# Evaluate All Trajectory Benchmarks
# =====================================================

def evaluate_all_trajectory_benchmarks(
    cfg: Config,
    ppo_actions_path: str | Path = "results/ppo_actions.npy",
    result_folder: str | Path = "results"
) -> dict[str, Path]:
    """
    Generate all four trajectory and beamforming benchmark cases.

    Cases:
    1. Deterministic trajectory with MRT.
    2. Deterministic trajectory with Random beamforming.
    3. Optimized trajectory with MRT.
    4. Optimized trajectory with Random beamforming.
    """

    # Evaluate deterministic trajectory cases.
    deterministic_paths = evaluate_deterministic_benchmarks(
        cfg=cfg,
        result_folder=result_folder
    )

    # Evaluate optimized PPO trajectory cases.
    optimized_paths = evaluate_optimized_benchmarks(
        cfg=cfg,
        ppo_actions_path=ppo_actions_path,
        result_folder=result_folder
    )

    # Combine all generated file paths.
    output_paths = {
        **deterministic_paths,
        **optimized_paths
    }

    return output_paths

# =====================================================
# Module Test
# =====================================================

if __name__ == "__main__":

    print()
    print("=" * 60)
    print("Task F Trajectory Module Test")
    print("=" * 60)

    # Create the global configuration.
    configuration = Config()

    # Generate the deterministic action sequence.
    test_deterministic_actions = (
        generate_deterministic_actions(
            configuration
        )
    )

    print(
        "Deterministic action count:",
        len(
            test_deterministic_actions
        )
    )

    # Count every requested deterministic action.
    deterministic_action_counts = {
        action_name: int(
            np.sum(
                test_deterministic_actions == action_number
            )
        )
        for action_number, action_name
        in ACTION_NAMES.items()
    }

    print(
        "Deterministic requested action counts:",
        deterministic_action_counts
    )

    # Replay the deterministic actions using MRT.
    (
        test_dataframe,
        test_trajectory,
        test_user_positions
    ) = replay_action_sequence(
        cfg=configuration,
        actions=test_deterministic_actions,
        beamforming_type="mrt"
    )

    print(
        "Evaluation DataFrame shape:",
        test_dataframe.shape
    )

    print(
        "Trajectory shape:",
        test_trajectory.shape
    )

    print(
        "Initial UAV position:",
        test_trajectory[0]
    )

    print(
        "Final UAV position:",
        test_trajectory[-1]
    )

    print(
        "User positions:"
    )

    print(
        test_user_positions
    )

    print()
    print("=" * 60)
    print("Trajectory Module Test Completed")
    print("=" * 60)