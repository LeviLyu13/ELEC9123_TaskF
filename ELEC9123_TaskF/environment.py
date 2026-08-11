from typing import Any

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from config import (
    Config,
    dbm_to_watt
)

from channel_model import (
    generate_user_positions,
    generate_los_channel_matrix
)

from beamforming import (
    generate_mrt_beamformers,
    generate_random_beamformers,
    calculate_sinr_and_rate,
    calculate_sum_rate
)

# =====================================================
# UAV Communication Environment
# =====================================================

class UAVCommunicationEnv(gym.Env):
    """Reinforcement-learning environment for a UAV-aided wireless communication system."""

    metadata = { "render_modes": [] }

    def __init__(self,cfg: Config):

        super().__init__()

        # Store configuration parameters
        self.cfg = cfg

        # Read the beamforming method from the configuration.
        self.beamforming_type = (cfg.beamforming_type.lower())

        # Check whether the selected beamforming method is valid.
        if self.beamforming_type not in {
            "mrt",
            "random"
        }:
            raise ValueError("cfg.beamforming_type must be 'mrt' or 'random'.")
        ##########
        # Random-number generator.########
        self.rng = np.random.default_rng(
            cfg.random_seed
        )

        # Store the seed used to generate user positions.
        self.user_seed = (
            cfg.random_seed
        )

        # Generate the initial fixed user positions.
        self.user_positions = generate_user_positions(
            cfg,
            seed=self.user_seed
        )
        ##########
        # Store the start and terminal positions
        self.start_position = np.asarray(cfg.start_position, dtype=float)

        self.end_position = np.asarray(cfg.end_position, dtype=float)

        # Current UAV position
        self.uav_position = self.start_position.copy()

        # Current episode step
        self.current_step = 0

        # Most recent action information
        self.requested_action = 0
        self.executed_action = 0
        self.action_overridden = False

        # Convert noise power from dBm to watts
        self.noise_power_w = dbm_to_watt(cfg.noise_power_dbm)

        # Current communication information -- Initialize Communication State
        self.current_sinr = np.zeros(
            cfg.num_users,
            dtype=float
        )

        self.current_rates = np.zeros(
            cfg.num_users,
            dtype=float
        )

        self.current_sum_rate = 0.0

        # Current beamforming matrix.
        self.current_beamformers = np.zeros(
            (
                cfg.num_users,
                cfg.num_antennas
            ),
            dtype=complex
        )

        # -------------------------------------------------
        # Action space
        # -------------------------------------------------
        #
        # 0: Hover
        # 1: Move right  (+x)
        # 2: Move left   (-x)
        # 3: Move forward (+y)
        # 4: Move backward (-y)
        #
        self.action_space = spaces.Discrete(5)

        # -------------------------------------------------
        # Observation space
        # -------------------------------------------------
        #
        # Observation:
        #
        # [normalized UAV x, normalized UAV y, SINR of every user, rate of every user, normalized time]
        #
        observation_dimension = ( 2 + cfg.num_users + cfg.num_users + 1 )

        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(observation_dimension,),
            dtype=np.float32
        )

        # Calculate initial communication performance
        self._update_communication_state()

    # =====================================================
    # Environment Reset
    # =====================================================

    def reset(
            self,
            seed: int | None = None,
            options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """
        Reset the UAV communication environment.
        A new set of user positions is generated only when options contains a user_seed value.
        """

        # Reset the Gymnasium random-number generator.
        super().reset(
            seed=seed
        )

        # Create a correctly typed reset-options dictionary.
        if options is None:

            reset_options: dict[str, Any] = {}

        else:

            reset_options = options

        # Read an optional user-position seed.
        requested_user_seed = reset_options.get(
            "user_seed"
        )

        # Generate new user positions only when a new user-position seed is explicitly provided.
        if requested_user_seed is not None:

            # Check whether the provided seed is an integer.
            if not isinstance(
                    requested_user_seed,
                    (
                            int,
                            np.integer
                    )
            ):
                raise TypeError(
                    "options['user_seed'] must be an integer."
                )

            # Convert the seed into a standard Python integer.
            self.user_seed = int(
                requested_user_seed
            )

            # Generate a new user-location realization.
            self.user_positions = (
                generate_user_positions(
                    self.cfg,
                    seed=self.user_seed
                )
            )

        # Reset UAV to its start position.
        self.uav_position = (
            self.start_position.copy()
        )

        # Reset time step.
        self.current_step = 0

        # Reset action information.
        self.requested_action = 0

        self.executed_action = 0

        self.action_overridden = False

        # Reset communication variables.
        self.current_sinr = np.zeros(
            self.cfg.num_users,
            dtype=float
        )

        self.current_rates = np.zeros(
            self.cfg.num_users,
            dtype=float
        )

        self.current_sum_rate = 0.0

        self.current_beamformers = np.zeros(
            (
                self.cfg.num_users,
                self.cfg.num_antennas
            ),
            dtype=complex
        )

        # Calculate the initial channel and rate using the current user positions.
        self._update_communication_state()

        # Generate the initial observation.
        observation = (
            self._get_observation()
        )

        # Generate the initial environment information.
        info = (
            self._get_info()
        )

        return (
            observation,
            info
        )

    # =====================================================
    # Environment Step
    # =====================================================

    def step(self, action):

        # Convert action to integer
        action = int(action)

        # Check whether the action is valid
        if not self.action_space.contains(action):
            raise ValueError("The action must be an integer from 0 to 4.")

        # Save the action requested by the PPO policy
        self.requested_action = action

        # Convert the requested action into movement
        requested_movement = self._action_to_movement(
            self.requested_action
        )

        # Apply the terminal-position feasibility constraint
        executed_movement = self._apply_terminal_constraint(
            requested_movement.copy()
        )

        # Convert the actual movement back into an action
        self.executed_action = self._movement_to_action(
            executed_movement
        )

        # Check whether the environment changed the requested action
        self.action_overridden = (
                self.executed_action
                !=
                self.requested_action
        )

        # Use the movement actually selected by the environment
        movement = executed_movement

        # Update UAV horizontal position
        self.uav_position[:2] += movement

        # Keep the UAV inside the simulation area
        self.uav_position[0] = np.clip(
            self.uav_position[0],
            self.cfg.x_min,
            self.cfg.x_max
        )

        self.uav_position[1] = np.clip(
            self.uav_position[1],
            self.cfg.y_min,
            self.cfg.y_max
        )

        # Keep the UAV altitude fixed
        self.uav_position[2] = self.cfg.uav_height

        # Increase the current time step
        self.current_step += 1

        # Recalculate channel, SINR and rate
        self._update_communication_state()

        # Use sum spectral efficiency as the reward
        reward = self.current_sum_rate

        # The episode does not terminate early
        terminated = False

        # End the episode when the maximum number of steps has been reached
        truncated = (self.current_step >= self.cfg.episode_length)

        observation = self._get_observation()

        info = self._get_info()

        return (
            observation,
            float(reward),
            terminated,
            truncated,
            info
        )

    # =====================================================
    # Convert Action to UAV Movement
    # =====================================================

    def _action_to_movement(self, action: int) -> np.ndarray:
        """Convert a discrete action into a horizontal movement."""

        step_distance = self.cfg.min_step_distance

        if action == 0:
            # Hover
            movement = np.array([0.0, 0.0], dtype=float)

        elif action == 1:
            # Move right: +x
            movement = np.array([step_distance, 0.0], dtype=float)

        elif action == 2:
            # Move left: -x
            movement = np.array([-step_distance, 0.0], dtype=float)

        elif action == 3:
            # Move forward: +y
            movement = np.array([0.0, step_distance], dtype=float)

        elif action == 4:
            # Move backward: -y
            movement = np.array([0.0, -step_distance], dtype=float)

        else:
            raise ValueError("Invalid action. Action must be between 0 and 4.")

        return movement

    # =====================================================
    # Convert Movement to UAV Action
    # =====================================================

    def _movement_to_action(self, movement: np.ndarray) -> int:
        """
        Convert an executed movement vector back into an action.
        """

        step_distance = self.cfg.min_step_distance

        if np.allclose(
                movement,
                [0.0, 0.0]
        ):
            return 0

        if np.allclose(
                movement,
                [step_distance, 0.0]
        ):
            return 1

        if np.allclose(
                movement,
                [-step_distance, 0.0]
        ):
            return 2

        if np.allclose(
                movement,
                [0.0, step_distance]
        ):
            return 3

        if np.allclose(
                movement,
                [0.0, -step_distance]
        ):
            return 4

        raise RuntimeError(
            f"Invalid executed movement: {movement}"
        )

    # =====================================================
    # Terminal-Position Constraint
    # =====================================================

    def _apply_terminal_constraint(self, proposed_movement: np.ndarray) -> np.ndarray:
        """Keep enough remaining steps to reach the terminal point."""

        # Proposed next horizontal position
        proposed_position = (self.uav_position[:2] + proposed_movement)

        # Number of movements remaining after this step
        remaining_steps = (self.cfg.episode_length - self.current_step - 1)

        remaining_steps = max(remaining_steps,0)

        # For axis-only movement, use Manhattan distance
        proposed_difference = (self.end_position[:2] - proposed_position)

        proposed_manhattan_distance = ( abs(proposed_difference[0]) + abs(proposed_difference[1]) )

        maximum_remaining_distance = (remaining_steps * self.cfg.min_step_distance)

        # If the proposed action makes the terminal point impossible to reach,
        # override it with one legal axis-aligned movement towards the terminal point.
        if (
                proposed_manhattan_distance
                >
                maximum_remaining_distance
        ):

            difference_to_end = (self.end_position[:2] - self.uav_position[:2])

            x_difference = difference_to_end[0]
            y_difference = difference_to_end[1]

            step_distance = self.cfg.min_step_distance

            # Move along the axis with the larger remaining distance
            if abs(x_difference) >= abs(y_difference):

                if x_difference > 0:
                    proposed_movement = np.array(
                        [step_distance, 0.0],
                        dtype=float
                    )

                elif x_difference < 0:
                    proposed_movement = np.array(
                        [-step_distance, 0.0],
                        dtype=float
                    )

                elif y_difference > 0:
                    proposed_movement = np.array(
                        [0.0, step_distance],
                        dtype=float
                    )

                elif y_difference < 0:
                    proposed_movement = np.array(
                        [0.0, -step_distance],
                        dtype=float
                    )

                else:
                    proposed_movement = np.zeros(
                        2,
                        dtype=float
                    )

            else:

                if y_difference > 0:
                    proposed_movement = np.array(
                        [0.0, step_distance],
                        dtype=float
                    )

                elif y_difference < 0:
                    proposed_movement = np.array(
                        [0.0, -step_distance],
                        dtype=float
                    )

                elif x_difference > 0:
                    proposed_movement = np.array(
                        [step_distance, 0.0],
                        dtype=float
                    )

                elif x_difference < 0:
                    proposed_movement = np.array(
                        [-step_distance, 0.0],
                        dtype=float
                    )

                else:
                    proposed_movement = np.zeros(
                        2,
                        dtype=float
                    )

        return proposed_movement


    # =====================================================
    # Update Communication State
    # =====================================================

    def _update_communication_state(
        self
    ):
        """Update the channel, beamformers, SINR, user rates, and sum rate."""

        # Generate the LOS channel matrix
        channel_matrix = generate_los_channel_matrix(
            self.uav_position,
            self.user_positions,
            self.cfg
        )

        # -------------------------------------------------
        # Select Beamforming Method
        # -------------------------------------------------

        if self.beamforming_type == "mrt":

            # Generate MRT beamformers from the current channel matrix.
            beamformers = generate_mrt_beamformers(
                channel_matrix
            )

        elif self.beamforming_type == "random":

            # Use a different but reproducible seed at every episode step.
            current_beamformer_seed = (
                    self.cfg.beamformer_seed
                    + self.current_step
            )

            beamformers = generate_random_beamformers(
                num_users=self.cfg.num_users,
                num_antennas=self.cfg.num_antennas,
                beamformer_seed=current_beamformer_seed
            )

        else:

            raise RuntimeError("Unsupported beamforming method.")

        # Save the current beamforming matrix.
        self.current_beamformers = (
            beamformers.copy()
        )

        # Calculate SINR and user rates.
        self.current_sinr, self.current_rates = (
            calculate_sinr_and_rate(
                channel_matrix,
                beamformers,
                self.cfg.transmit_power_w,
                self.noise_power_w,
                self.cfg.bandwidth_hz
            )
        )

        # Calculate sum rate.
        self.current_sum_rate = calculate_sum_rate(
            self.current_rates
        )

    # =====================================================
    # Generate Observation
    # =====================================================

    def _get_observation(
        self
    ):

        # Normalize UAV x position to [0, 1]
        normalized_x = (
            (self.uav_position[0] - self.cfg.x_min)
            /
            (self.cfg.x_max - self.cfg.x_min)
        )

        # Normalize UAV y position to [0, 1]
        normalized_y = (
            (self.uav_position[1] - self.cfg.y_min)
            /
            (self.cfg.y_max - self.cfg.y_min)
        )

        # Normalize the current episode time to [0, 1]
        normalized_time = (self.current_step / self.cfg.episode_length)

        observation = np.concatenate(
            (
                np.array(
                    [
                        normalized_x,
                        normalized_y
                    ],
                    dtype=float
                ),
                self.current_sinr,
                self.current_rates,
                np.array(
                    [normalized_time],
                    dtype=float
                )
            )
        )

        return observation.astype(np.float32)

    # =====================================================
    # Generate Environment Information
    # =====================================================

    def _get_info(self):

        distance_to_end = np.linalg.norm(self.end_position[:2] - self.uav_position[:2])

        info = {
            "uav_position": self.uav_position.copy(),
            "user_seed": self.user_seed,
            "user_positions": self.user_positions.copy(),
            "sinr": self.current_sinr.copy(),
            "rates": self.current_rates.copy(),
            "sum_rate": float(self.current_sum_rate),
            "distance_to_end": float(distance_to_end),
            "current_step": self.current_step,
            "beamforming_type": self.beamforming_type,
            "requested_action": self.requested_action,
            "executed_action": self.executed_action,
            "action_overridden": self.action_overridden
        }

        return info

# =====================================================
# Module Test
# =====================================================

if __name__ == "__main__":

    # Create configuration
    cfg = Config()

    # Select the beamforming method for this test.
    cfg.beamforming_type = "mrt"

    # Create environment
    env = UAVCommunicationEnv(cfg)

    # Action names for easier debugging
    action_names = {
        0: "Hover",
        1: "Right",
        2: "Left",
        3: "Forward",
        4: "Backward"
    }

    # Reset environment
    observation, info = env.reset(seed=cfg.environment_seed)

    print("=" * 60)
    print("Environment Reset")
    print("=" * 60)

    print(
        "Initial UAV position:",
        env.uav_position
    )

    print("Initial observation:", observation)

    print("Observation shape:", observation.shape)

    print("Initial SINR:", env.current_sinr)

    print("Initial user rates:", env.current_rates)

    print("Initial sum rate:", env.current_sum_rate)

    print("Initial info:", info)

    print("Beamforming type:", env.beamforming_type)

    print("Action space:", env.action_space)

    print("Observation space:", env.observation_space)

    print("=" * 60)
    print("Start Environment Test")
    print("=" * 60)

    # Test a fixed action sequence
    test_actions = [
        0,  # Hover
        1,  # Right
        1,  # Right
        3,  # Forward
        3,  # Forward
        2,  # Left
        4   # Backward
    ]

    for step_index, action in enumerate(test_actions, start=1):

        print()
        print("-" * 60)

        print(f"Step {step_index}")

        print("Selected action:", action, action_names[action])

        # Save position before movement
        previous_position = (env.uav_position.copy())

        # Execute one environment step
        (
            observation,
            reward,
            terminated,
            truncated,
            info
        ) = env.step(action)

        # Calculate actual movement
        actual_movement = (env.uav_position[:2] - previous_position[:2])

        print("Previous UAV position:", previous_position)

        print("Actual movement:", actual_movement)

        print("Current UAV position:", env.uav_position)

        print("Current observation:", observation)

        print("Current SINR:", env.current_sinr)

        print("Current user rates:", env.current_rates)

        print("Current sum rate:", env.current_sum_rate)

        print("Reward:", reward)

        print("Terminated:", terminated)

        print("Truncated:", truncated)

        print("Info:", info)

        # Check whether diagonal movement occurred
        moved_in_x = (abs(actual_movement[0]) > 1e-12)

        moved_in_y = (abs(actual_movement[1]) > 1e-12)

        if moved_in_x and moved_in_y:
            raise RuntimeError(
                "Invalid diagonal movement detected."
            )

        print("Axis-only movement check: Passed")

        # Stop if the episode ends
        if terminated or truncated:

            print()
            print("Episode finished.")

            break

    # -------------------------------------------------
    # 16-Episode User-Position Test
    # -------------------------------------------------

    print()
    print("=" * 60)
    print("16-Episode User-Position Test")
    print("=" * 60)

    # Store the user positions generated in all episodes.
    user_position_history: list[np.ndarray] = []

    for episode_index in range(16):

        # Use a different seed for every episode.
        episode_seed = (
                cfg.random_seed
                + episode_index
        )

        # Reset the environment using the new user seed.
        observation, info = env.reset(
            seed=episode_seed,
            options={
                "user_seed": episode_seed
            }
        )

        # Extract the current user positions.
        episode_user_positions = np.asarray(
            info[
                "user_positions"
            ],
            dtype=float
        )

        # Store an independent copy of the positions.
        user_position_history.append(
            episode_user_positions.copy()
        )

        print()

        print(f"Episode {episode_index + 1}")

        print(
            f"User seed: "
            f"{info['user_seed']}"
        )

        print("User positions:")

        print(episode_user_positions)

    # Convert the complete position history to an array.
    user_position_history_array = np.asarray(
        user_position_history,
        dtype=float
    )

    # Define the expected array shape.
    expected_user_position_shape = (
        16,
        cfg.num_users,
        3
    )

    # Validate the array shape.
    if (
            user_position_history_array.shape
            != expected_user_position_shape
    ):
        raise ValueError(
            "Unexpected user-position history shape: "
            f"{user_position_history_array.shape}"
        )

    # Flatten each episode into one row.
    flattened_user_positions = (
        user_position_history_array.reshape(
            16,
            -1
        )
    )

    # Find all unique user-position realizations.
    unique_user_position_episodes = np.unique(
        flattened_user_positions,
        axis=0
    )

    # Count the number of unique episodes.
    number_of_unique_episodes = len(
        unique_user_position_episodes
    )

    # Confirm that all 16 episodes are different.
    if number_of_unique_episodes != 16:
        raise ValueError(
            "The 16 episodes do not contain 16 unique user-position realizations. "
            f"Unique episodes: {number_of_unique_episodes}"
        )

    print()

    print("=" * 60)

    print("16-Episode Test Results")

    print("=" * 60)

    print(
        "User-position history shape:",
        user_position_history_array.shape
    )

    print(
        "Number of episodes:",
        len(
            user_position_history_array
        )
    )

    print(
        "Number of unique episodes:",
        number_of_unique_episodes
    )

    print(
        "16 different user-position episodes: Passed"
    )

    print(
        "=" * 60
    )

    # Close the environment after all tests.
    env.close()

    print()
    print("=" * 60)
    print("Environment Test Completed")
    print("=" * 60)