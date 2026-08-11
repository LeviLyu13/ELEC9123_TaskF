"""
evaluate_ppo.py

Evaluate the trained PPO trajectory policy.

This script:
1. Loads the trained PPO model.
2. Loads the saved VecNormalize statistics.
3. Runs one complete deterministic evaluation episode.
4. Records actions, UAV positions, rewards, SINR, and user rates.
5. Saves the evaluation results to CSV, NumPy, and JSON files.
6. Generates 16 PPO-optimized visualization episodes.
All figures are generated separately in visualization.py.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import (
    DummyVecEnv,
    VecNormalize
)

from config import Config
from environment import UAVCommunicationEnv

# =====================================================
# Multiple-Episode Parameters
# =====================================================

NUMBER_OF_VISUALIZATION_EPISODES = 16

# =====================================================
# Create Evaluation Environment
# =====================================================

def create_evaluation_environment(cfg: Config) -> DummyVecEnv:
    """
    Create one vectorized UAV evaluation environment.
    Environment structure:
    DummyVecEnv
        -> Monitor
            -> UAVCommunicationEnv
    VecNormalize requires a vectorized environment, so DummyVecEnv is used even though only one environment is evaluated.
    """

    def make_env() -> Monitor:
        """
        Create and return one monitored UAV environment.
        """

        # Create the original Gymnasium environment. + MRT
        base_env = UAVCommunicationEnv(cfg)

        # Wrap the environment with Monitor.
        monitored_env = Monitor(base_env)

        return monitored_env

    # Convert the ordinary Gymnasium environment into a Stable-Baselines3 vectorized environment.
    vectorized_env = DummyVecEnv([make_env])

    return vectorized_env

# =====================================================
# Access Original Environment
# =====================================================

def get_original_environment(normalized_env: VecNormalize) -> UAVCommunicationEnv:
    """
    Access the original UAVCommunicationEnv inside:

    VecNormalize
        -> DummyVecEnv
            -> Monitor
                -> UAVCommunicationEnv
    """

    original_env = (
        normalized_env
        .venv
        .envs[0]
        .unwrapped
    )

    return original_env

# =====================================================
# Convert NumPy Values for JSON
# =====================================================

def convert_to_json_compatible(value: Any) -> Any:
    """
    Convert NumPy objects into standard Python objects that can be written to a JSON file.
    """

    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, np.integer):
        return int(value)

    if isinstance(value, np.floating):
        return float(value)

    if isinstance(value, dict):
        return {
            key: convert_to_json_compatible(item)
            for key, item in value.items()
        }

    if isinstance(value, list):
        return [
            convert_to_json_compatible(item)
            for item in value
        ]

    return value


# =====================================================
# Generate Optimized Visualization Episodes
# =====================================================

def generate_optimized_visualization_episodes(
    model: PPO,
    evaluation_env: VecNormalize,
    cfg: Config,
    number_of_episodes: int = (
        NUMBER_OF_VISUALIZATION_EPISODES
    )
) -> tuple[
    np.ndarray,
    np.ndarray
]:
    """
    Generate multiple PPO-optimized episodes using different user-position realizations.
    """

    # Check whether the episode count is valid.
    if number_of_episodes <= 0:

        raise ValueError(
            "The number of episodes must be positive."
        )

    # Store the optimized trajectory from every episode.
    trajectory_history: list[np.ndarray] = []

    # Store the user positions from every episode.
    user_position_history: list[np.ndarray] = []

    # Generate every optimized episode.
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

        # Set the seed used by the vectorized environment.
        evaluation_env.seed(
            episode_seed
        )

        # Pass the user-position seed to the original
        # Gymnasium environment during the next reset.
        evaluation_env.venv.set_options(
            {
                "user_seed": user_seed
            }
        )

        # Reset the normalized evaluation environment.
        observation = cast(
            np.ndarray,
            evaluation_env.reset()
        )

        # Access the original UAV environment.
        original_env = get_original_environment(
            evaluation_env
        )

        # Store the users generated for this episode.
        episode_user_positions = np.asarray(
            original_env.user_positions,
            dtype=float
        ).copy()

        # Store the initial UAV position.
        initial_position = np.asarray(
            original_env.uav_position,
            dtype=float
        ).copy()

        # Start the trajectory with the initial position.
        episode_trajectory: list[np.ndarray] = [
            initial_position.copy()
        ]

        done = False

        step_index = 0

        # Run one complete PPO episode.
        while not done:

            # Select the most likely PPO action.
            action_array, _ = model.predict(
                observation,
                deterministic=True
            )

            # Execute the selected action.
            (
                next_observation,
                reward_array,
                done_array,
                info_list
            ) = evaluation_env.step(
                action_array
            )

            # Store the next normalized observation.
            observation = cast(
                np.ndarray,
                next_observation
            )

            # Extract the episode completion flag.
            done = bool(
                done_array[0]
            )

            # Extract the original environment information.
            info = info_list[0]

            # Extract the UAV position after this action.
            current_position = np.asarray(
                info[
                    "uav_position"
                ],
                dtype=float
            ).copy()

            # Store the current UAV position.
            episode_trajectory.append(
                current_position
            )

            step_index += 1

            # Prevent an unexpected infinite episode.
            if step_index > cfg.episode_length:

                raise RuntimeError(
                    "The PPO visualization episode exceeded the configured episode length."
                )

        # Convert the current trajectory into an array.
        episode_trajectory_array = np.asarray(
            episode_trajectory,
            dtype=float
        )

        # Define the expected single-episode shape.
        expected_episode_shape = (
            cfg.episode_length + 1,
            3
        )

        # Validate the single-episode trajectory shape.
        if (
            episode_trajectory_array.shape
            != expected_episode_shape
        ):

            raise ValueError(
                "Unexpected optimized episode trajectory "
                "shape: "
                f"{episode_trajectory_array.shape}. "
                f"Expected: {expected_episode_shape}"
            )

        # Check whether the final position is correct.
        if not np.allclose(
            episode_trajectory_array[-1],
            np.asarray(
                cfg.end_position,
                dtype=float
            ),
            rtol=0.0,
            atol=1e-9
        ):

            raise ValueError(
                f"Optimized episode {episode_index + 1} "
                "did not finish at the required terminal position."
            )

        # Store the complete optimized trajectory.
        trajectory_history.append(
            episode_trajectory_array.copy()
        )

        # Store the corresponding user positions.
        user_position_history.append(
            episode_user_positions.copy()
        )

        print(
            f"Optimized episode "
            f"{episode_index + 1}/"
            f"{number_of_episodes} completed."
        )

    # Convert all optimized trajectories into one array.
    trajectory_history_array = np.asarray(
        trajectory_history,
        dtype=float
    )

    # Convert all user positions into one array.
    user_position_history_array = np.asarray(
        user_position_history,
        dtype=float
    )

    # Define the expected multi-episode trajectory shape.
    expected_trajectory_shape = (
        number_of_episodes,
        cfg.episode_length + 1,
        3
    )

    # Define the expected multi-episode user shape.
    expected_user_position_shape = (
        number_of_episodes,
        cfg.num_users,
        3
    )

    # Validate the complete trajectory shape.
    if (
        trajectory_history_array.shape
        != expected_trajectory_shape
    ):

        raise ValueError(
            "Unexpected optimized trajectory-history shape: "
            f"{trajectory_history_array.shape}. "
            f"Expected: {expected_trajectory_shape}"
        )

    # Validate the complete user-position shape.
    if (
        user_position_history_array.shape
        != expected_user_position_shape
    ):

        raise ValueError(
            "Unexpected optimized user-position-history "
            "shape: "
            f"{user_position_history_array.shape}. "
            f"Expected: {expected_user_position_shape}"
        )

    # Flatten each user-position realization into one row.
    flattened_user_positions = (
        user_position_history_array.reshape(
            number_of_episodes,
            -1
        )
    )

    # Find all unique user-position realizations.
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
            "The optimized episodes do not contain unique user-position realizations."
        )

    return (
        trajectory_history_array,
        user_position_history_array
    )


# =====================================================
# Main PPO Evaluation
# =====================================================

def main() -> None:
    """
    Load the trained PPO model, run the primary evaluation episode, generate 16 visualization episodes, and save
    all evaluation data.
    """
    print()
    print("=" * 60)
    print("PPO Evaluation")
    print("=" * 60)

    # -------------------------------------------------
    # 1. Load configuration
    # -------------------------------------------------

    cfg = Config()

    # The PPO trajectory policy was trained under optimized MRT beamforming.
    # The optimized action sequence is first extracted under the same condition used during training.

    cfg.beamforming_type = "mrt"

    evaluation_seed = cfg.environment_seed

    # -------------------------------------------------
    # 2. Define input and output paths
    # -------------------------------------------------

    model_folder = Path("models")

    result_folder = Path("results")

    # Stable-Baselines3 model path without ".zip".
    model_path = (model_folder / "uav_ppo")

    # Actual model file used for existence checking.
    model_zip_path = (model_folder / "uav_ppo.zip")

    # Saved observation and reward normalization data.
    vec_normalize_path = ( model_folder / "vec_normalize.pkl")

    # Step-by-step evaluation data.
    evaluation_csv_path = (result_folder / "ppo_evaluation.csv")

    # PPO action sequence representing the optimized UAV trajectory.
    ppo_actions_path = (result_folder / "ppo_actions.npy")

    # Full UAV trajectory:
    # initial position plus one position after each step.
    ppo_trajectory_path = (result_folder / "ppo_trajectory.npy")

    # PPO trajectories from 16 evaluation episodes.
    optimized_trajectories_path = (
            result_folder
            / "optimized_trajectories.npy"
    )

    # User positions from 16 optimized episodes.
    optimized_user_positions_path = (
            result_folder
            / "optimized_user_positions.npy"
    )

    # User positions used during evaluation.
    user_positions_path = (result_folder / "user_positions.npy")

    # Episode-level numerical summary.
    summary_path = (result_folder / "ppo_evaluation_summary.json")

    # Create the result folder if required.
    result_folder.mkdir(
        parents=True,
        exist_ok=True
    )

    # -------------------------------------------------
    # 3. Check required files
    # -------------------------------------------------

    if not model_zip_path.exists():

        raise FileNotFoundError(
            "The trained PPO model was not found: "
            f"{model_zip_path}"
        )

    if not vec_normalize_path.exists():

        raise FileNotFoundError(
            "The VecNormalize statistics file was not found: "
            f"{vec_normalize_path}"
        )

    # -------------------------------------------------
    # 4. Create the evaluation environment
    # -------------------------------------------------

    vectorized_env = create_evaluation_environment(cfg)

    # -------------------------------------------------
    # 5. Load VecNormalize statistics
    # -------------------------------------------------

    evaluation_env = VecNormalize.load(str(vec_normalize_path), vectorized_env)

    # Do not update the saved running means and variances during evaluation.
    evaluation_env.training = False

    # Keep observation normalization enabled because the PPO model was trained with normalized inputs.
    evaluation_env.norm_obs = True

    # Return the original unnormalized reward so the reported results retain their physical meaning.
    evaluation_env.norm_reward = False

    # -------------------------------------------------
    # 6. Load the trained PPO model
    # -------------------------------------------------

    model = PPO.load(
        str(model_path),
        env=evaluation_env
    )

    print("Loaded PPO model:", model_zip_path)

    print("Loaded VecNormalize statistics:", vec_normalize_path)

    print("Beamforming type:", cfg.beamforming_type)

    print("Evaluation seed:", evaluation_seed)

    # -------------------------------------------------
    # 7. Reset the evaluation environment
    # -------------------------------------------------

    # Set the Vectorized Environment seed.
    evaluation_env.seed(evaluation_seed)

    # VecEnv.reset() returns only the observation.
    observation = cast(
        np.ndarray,
        evaluation_env.reset()
    )

    # Access the original custom environment.
    original_env = get_original_environment(evaluation_env)

    # Save the fixed user locations used for this run.
    user_positions = np.asarray(
        original_env.user_positions,
        dtype=float
    ).copy()

    # Save the initial UAV position before any action.
    initial_position = np.asarray(
        original_env.uav_position,
        dtype=float
    ).copy()

    # -------------------------------------------------
    # 8. Initialize evaluation histories
    # -------------------------------------------------

    step_history: list[int] = []

    # Actions originally selected by the PPO policy
    requested_action_history: list[int] = []

    requested_action_name_history: list[str] = []

    # Actions actually executed after environment constraints
    executed_action_history: list[int] = []

    executed_action_name_history: list[str] = []

    # Whether the requested action was changed
    action_overridden_history: list[bool] = []

    position_history: list[np.ndarray] = []

    reward_history: list[float] = []

    cumulative_reward_history: list[float] = []

    sum_rate_history: list[float] = []

    distance_to_end_history: list[float] = []

    sinr_history: list[np.ndarray] = []

    rate_history: list[np.ndarray] = []

    beamforming_type_history: list[str] = []

    # The complete trajectory contains the initial position plus all positions after each action.
    trajectory_positions: list[np.ndarray] = [
        initial_position.copy()
    ]

    # Mapping between discrete actions and movement names.
    action_names = {
        0: "Hover",
        1: "Right",
        2: "Left",
        3: "Forward",
        4: "Backward"
    }

    cumulative_reward = 0.0

    done = False

    step_index = 0

    print()
    print("-" * 60)
    print("Start Evaluation Episode")
    print("-" * 60)

    # -------------------------------------------------
    # 9. Run one deterministic evaluation episode
    # -------------------------------------------------

    while not done:

        # Use the trained PPO policy to select an action.
        #
        # deterministic=True selects the most likely action rather than randomly sampling from the policy distribution.
        action_array, _ = model.predict(
            observation,
            deterministic=True
        )

        # DummyVecEnv returns one action for every environment. Only one environment is used.
        action = int(action_array[0])

        # Execute the action in the normalized, vectorized evaluation environment.
        (
            next_observation,
            reward_array,
            done_array,
            info_list
        ) = evaluation_env.step(
            action_array
        )

        observation = cast(np.ndarray, next_observation)

        # Extract the values belonging to the first and only environment.
        reward = float(reward_array[0])

        done = bool(done_array[0])

        info = info_list[0]

        step_index += 1

        cumulative_reward += reward

        # -------------------------------------------------
        # Extract original environment information
        # -------------------------------------------------

        uav_position = np.asarray(
            info["uav_position"],
            dtype=float
        ).copy()

        current_sinr = np.asarray(
            info["sinr"],
            dtype=float
        ).copy()

        current_rates = np.asarray(
            info["rates"],
            dtype=float
        ).copy()

        current_sum_rate = float(
            info["sum_rate"]
        )

        distance_to_end = float(
            info["distance_to_end"]
        )

        beamforming_type = str(
            info.get(
                "beamforming_type",
                cfg.beamforming_type
            )
        )

        # Action originally selected by the PPO policy
        requested_action = int(
            info.get(
                "requested_action",
                action
            )
        )

        # Action actually executed by the environment
        executed_action = int(
            info.get(
                "executed_action",
                requested_action
            )
        )

        # Whether the environment changed the requested action
        action_overridden = bool(
            info.get(
                "action_overridden",
                executed_action != requested_action
            )
        )

        # -------------------------------------------------
        # Store current-step data
        # -------------------------------------------------

        step_history.append(step_index)

        requested_action_history.append(
            requested_action
        )

        requested_action_name_history.append(
            action_names[requested_action]
        )

        executed_action_history.append(
            executed_action
        )

        executed_action_name_history.append(
            action_names[executed_action]
        )

        action_overridden_history.append(
            action_overridden
        )

        position_history.append(uav_position.copy())

        reward_history.append(reward)

        cumulative_reward_history.append(cumulative_reward)

        sum_rate_history.append(current_sum_rate)

        distance_to_end_history.append(distance_to_end)

        sinr_history.append(current_sinr.copy())

        rate_history.append(current_rates.copy())

        beamforming_type_history.append(beamforming_type)

        trajectory_positions.append(uav_position.copy())

    # -------------------------------------------------
    # 10. Convert histories into NumPy arrays
    # -------------------------------------------------

    requested_actions_array = np.asarray(
        requested_action_history,
        dtype=int
    )

    executed_actions_array = np.asarray(
        executed_action_history,
        dtype=int
    )

    action_overridden_array = np.asarray(
        action_overridden_history,
        dtype=bool
    )

    positions_array = np.asarray(
        position_history,
        dtype=float
    )

    trajectory_array = np.asarray(
        trajectory_positions,
        dtype=float
    )

    rewards_array = np.asarray(
        reward_history,
        dtype=float
    )

    cumulative_rewards_array = np.asarray(
        cumulative_reward_history,
        dtype=float
    )

    sum_rates_array = np.asarray(
        sum_rate_history,
        dtype=float
    )

    distances_array = np.asarray(
        distance_to_end_history,
        dtype=float
    )

    sinr_array = np.asarray(
        sinr_history,
        dtype=float
    )

    rates_array = np.asarray(
        rate_history,
        dtype=float
    )

    # -------------------------------------------------
    # 11. Calculate episode-level results
    # -------------------------------------------------

    # Use the last recorded trajectory position.
    #
    # DummyVecEnv may automatically reset the original environment after done=True, so directly reading
    # original_env.uav_position after the loop may return the next episode's initial position.
    final_position = trajectory_array[-1].copy()

    target_position = np.asarray(
        cfg.end_position,
        dtype=float
    )

    final_position_error = float(
        np.linalg.norm(
            final_position[:2]
            - target_position[:2]
        )
    )

    total_episode_reward = float(
        np.sum(rewards_array)
    )

    average_reward = float(
        np.mean(rewards_array)
    )

    total_episode_sum_throughput = float(
        np.sum(sum_rates_array)
    )

    average_sum_rate = float(
        np.mean(sum_rates_array)
    )

    # Calculate individual user episode throughput.
    user_episode_throughputs = np.sum(
        rates_array,
        axis=0
    )

    # Calculate individual user average rate.
    user_average_rates = np.mean(
        rates_array,
        axis=0
    )

    # Calculate individual user average SINR.
    user_average_sinr = np.mean(
        sinr_array,
        axis=0
    )

    # Convert average SINR to dB for easier reporting.
    user_average_sinr_db = (
        10.0
        * np.log10(
            np.maximum(
                user_average_sinr,
                1e-12
            )
        )
    )

    # Count the actions selected by the PPO policy.
    requested_action_counts = {
        action_name: int(
            requested_action_name_history.count(
                action_name
            )
        )
        for action_name in action_names.values()
    }

    # Count the actions actually executed by the environment.
    executed_action_counts = {
        action_name: int(
            executed_action_name_history.count(
                action_name
            )
        )
        for action_name in action_names.values()
    }

    # Count how many requested actions were changed.
    overridden_action_count = int(
        np.sum(
            action_overridden_array
        )
    )

    # Calculate the percentage of actions changed.
    action_override_percentage = float(
        100.0
        * overridden_action_count
        / max(step_index, 1)
    )

    # -------------------------------------------------
    # 12. Create the step-by-step DataFrame
    # -------------------------------------------------

    evaluation_data: dict[str, Any] = {
        "Step": step_history,
        "Requested Action": requested_action_history,
        "Requested Action Name": requested_action_name_history,
        "Executed Action": executed_actions_array,
        "Executed Action Name": executed_action_name_history,
        "Action Overridden": action_overridden_history,
        "UAV X (m)": positions_array[:, 0],
        "UAV Y (m)": positions_array[:, 1],
        "UAV Z (m)": positions_array[:, 2],
        "Reward": rewards_array,
        "Cumulative Reward": cumulative_rewards_array,
        "Sum Rate (bit/s/Hz)": sum_rates_array,
        "Distance to End (m)": distances_array,
        "Beamforming Type": beamforming_type_history
    }

    # Add one SINR and one rate column for every user.
    for user_index in range(cfg.num_users):

        user_number = user_index + 1

        evaluation_data[
            f"User {user_number} SINR (linear)"
        ] = sinr_array[:, user_index]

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

        evaluation_data[
            f"User {user_number} Rate (bit/s/Hz)"
        ] = rates_array[:, user_index]

    evaluation_dataframe = pd.DataFrame(
        evaluation_data
    )

    # -------------------------------------------------
    # 13. Save detailed evaluation data
    # -------------------------------------------------

    evaluation_dataframe.to_csv(
        evaluation_csv_path,
        index=False
    )

    # Save the original PPO-requested action sequence.
    np.save(
        ppo_actions_path,
        requested_actions_array
    )

    # Save the complete optimized UAV trajectory.
    np.save(
        ppo_trajectory_path,
        trajectory_array
    )

    # Save the fixed user positions.
    np.save(
        user_positions_path,
        user_positions
    )

    # -------------------------------------------------
    # 14. Create and save episode summary
    # -------------------------------------------------

    summary: dict[str, Any] = {
        "beamforming_type": cfg.beamforming_type,
        "evaluation_seed": evaluation_seed,
        "episode_steps": step_index,
        "episode_length_configured": cfg.episode_length,
        "initial_position_m": initial_position,
        "final_position_m": final_position,
        "target_position_m": target_position,
        "final_position_error_m": final_position_error,
        "total_episode_reward": total_episode_reward,
        "average_reward_per_step": average_reward,
        "total_episode_sum_throughput_bit_per_s_per_hz": total_episode_sum_throughput,
        "average_sum_rate_bit_per_s_per_hz": average_sum_rate,
        "user_episode_throughputs_bit_per_s_per_hz": user_episode_throughputs,
        "user_average_rates_bit_per_s_per_hz": user_average_rates,
        "user_average_sinr_linear": user_average_sinr,
        "user_average_sinr_db": user_average_sinr_db,
        "requested_action_counts": requested_action_counts,
        "executed_action_counts": executed_action_counts,
        "overridden_action_count": overridden_action_count,
        "action_override_percentage": action_override_percentage,
        "user_positions_m": user_positions
    }

    json_compatible_summary = (
        convert_to_json_compatible(
            summary
        )
    )

    with summary_path.open(
        mode="w",
        encoding="utf-8"
    ) as summary_file:

        json.dump(
            json_compatible_summary,
            summary_file,
            indent=4
        )

    # -------------------------------------------------
    # 15. Generate multiple optimized episodes
    # -------------------------------------------------

    print()
    print("-" * 60)
    print("Generate 16 Optimized Visualization Episodes")
    print("-" * 60)

    (
        optimized_trajectories,
        optimized_user_positions
    ) = generate_optimized_visualization_episodes(
        model=model,
        evaluation_env=evaluation_env,
        cfg=cfg,
        number_of_episodes=(
            NUMBER_OF_VISUALIZATION_EPISODES
        )
    )

    # Save all optimized PPO trajectories.
    np.save(
        optimized_trajectories_path,
        optimized_trajectories
    )

    # Save all optimized episode user positions.
    np.save(
        optimized_user_positions_path,
        optimized_user_positions
    )

    print(
        "Optimized trajectory-history shape:",
        optimized_trajectories.shape
    )

    print(
        "Optimized user-position-history shape:",
        optimized_user_positions.shape
    )

    print(
        "Saved optimized trajectories:",
        optimized_trajectories_path
    )

    print(
        "Saved optimized user positions:",
        optimized_user_positions_path
    )

    # -------------------------------------------------
    # 16. Close the evaluation environment
    # -------------------------------------------------

    evaluation_env.close()

    # -------------------------------------------------
    # 17. Display evaluation results
    # -------------------------------------------------

    print()
    print("=" * 60)
    print("PPO Evaluation Completed")
    print("=" * 60)

    print("Beamforming type:", cfg.beamforming_type)

    print("Evaluation steps:", step_index)

    print("Total episode reward:", total_episode_reward)

    print("Average reward per step:", average_reward)

    print("Total episode sum throughput:", total_episode_sum_throughput, "bit/s/Hz")

    print("Average sum rate:", average_sum_rate, "bit/s/Hz")

    print()

    for user_index in range(cfg.num_users):

        user_number = user_index + 1

        print(
            f"User {user_number} episode throughput:",
            float(
                user_episode_throughputs[user_index]
            ),
            "bit/s/Hz"
        )

        print(
            f"User {user_number} average rate:",
            float(
                user_average_rates[user_index]
            ),
            "bit/s/Hz"
        )

        print(
            f"User {user_number} average SINR:",
            float(
                user_average_sinr[user_index]
            ),
            "(linear)"
        )

        print(
            f"User {user_number} average SINR:",
            float(
                user_average_sinr_db[user_index]
            ),
            "dB"
        )

        print()

    print("Initial UAV position:", initial_position)

    print("Final UAV position:", final_position)

    print("Target UAV position:", target_position)

    print("Final position error:", final_position_error, "m")

    print()

    print(
        "Requested action counts:",
        requested_action_counts
    )

    print(
        "Executed action counts:",
        executed_action_counts
    )

    print(
        "Overridden actions:",
        overridden_action_count
    )

    print(
        "Action override percentage:",
        action_override_percentage,
        "%"
    )

    print()
    print("-" * 60)
    print("Saved Evaluation Files")
    print("-" * 60)

    print("Evaluation CSV:", evaluation_csv_path)

    print("PPO action sequence:", ppo_actions_path)

    print("PPO trajectory:", ppo_trajectory_path)

    print("User positions:", user_positions_path)

    print("Evaluation summary:", summary_path)

    print(
        "Optimized trajectories:",
        optimized_trajectories_path
    )

    print(
        "Optimized user positions:",
        optimized_user_positions_path
    )


if __name__ == "__main__":

    main()