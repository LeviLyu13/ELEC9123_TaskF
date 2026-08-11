"""
train_ppo.py
Train a PPO agent for the UAV communication environment.
"""

from pathlib import Path

import torch

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from config import Config
from environment import UAVCommunicationEnv


def main() -> None:
    """
    Create the UAV environment, train a PPO agent, and save the trained model.
    """

    print()
    print("=" * 60)
    print("PPO Training")
    print("=" * 60)

    # ---------------------------------------------------------
    # 1. Load configuration
    # ---------------------------------------------------------

    cfg = Config()

    # Train the PPO trajectory policy under MRT beamforming.
    cfg.beamforming_type = "mrt"

    # Use the environment seed as the training seed.
    training_seed = cfg.environment_seed

    # Set random seeds used by Python, NumPy, and PyTorch through Stable-Baselines3.
    set_random_seed(training_seed)

    # ---------------------------------------------------------
    # 2. Create output folders
    # ---------------------------------------------------------

    model_folder = Path("models")

    log_folder = Path("logs")

    tensorboard_folder = (log_folder / "tensorboard")

    # Create folders if they do not already exist.
    model_folder.mkdir(
        parents=True,
        exist_ok=True
    )

    log_folder.mkdir(
        parents=True,
        exist_ok=True
    )

    tensorboard_folder.mkdir(
        parents=True,
        exist_ok=True
    )

    # Define output file paths.
    model_path = (model_folder / "uav_ppo")

    monitor_path = (log_folder / "ppo_training")

    # Save the observation and reward normalization statistics.
    vec_normalize_path = (model_folder / "vec_normalize.pkl")

    # ---------------------------------------------------------
    # 3. Select training device
    # ---------------------------------------------------------

    # Use GPU when CUDA is available.
    # Otherwise, use CPU.
    device = (
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("Training device:", device)

    print("Training seed:", training_seed)

    print("Beamforming type:", cfg.beamforming_type)

    # ---------------------------------------------------------
    # 4. Define PPO hyperparameters
    # ---------------------------------------------------------

    total_timesteps = 100_000

    learning_rate = 3e-4

    rollout_steps = 2048

    batch_size = 64

    discount_factor = 0.99

    gae_lambda = 0.95

    clipping_range = 0.2

    entropy_coefficient = 0.01

    value_function_coefficient = 0.5

    maximum_gradient_norm = 0.5

    # ---------------------------------------------------------
    # 5. Create the UAV environment
    # ---------------------------------------------------------

    # Create a function that constructs one monitored environment.
    def make_env() -> Monitor:
        """
        Create and return one monitored UAV environment.
        """

        base_env = UAVCommunicationEnv(cfg)

        monitored_env = Monitor(
            base_env,
            filename=str(
                monitor_path
            )
        )

        return monitored_env

    # Convert the standard Gymnasium environment into a Stable-Baselines3 vectorized environment.
    env = DummyVecEnv([make_env])

    # Normalize observations and rewards using running mean and variance statistics.
    env = VecNormalize(
        env,

        # Normalize the observation vector.
        norm_obs=True,

        # Normalize rewards used to train PPO.
        norm_reward=True,

        # Limit normalized observations to [-10, 10].
        clip_obs=10.0,

        # Limit normalized rewards to [-10, 10].
        clip_reward=10.0,

        # Must match the PPO discount factor.
        gamma=discount_factor
    )

    # ---------------------------------------------------------
    # 6. Create the PPO agent
    # ---------------------------------------------------------

    model = PPO(
        # Fully connected neural network policy.
        policy="MlpPolicy",

        # UAV Gymnasium environment.
        env=env,

        # Optimizer learning rate.
        learning_rate=learning_rate,

        # Number of environment steps collected before each PPO update.
        n_steps=rollout_steps,

        # Number of samples used in each gradient update.
        batch_size=batch_size,

        # Discount factor for future rewards.
        gamma=discount_factor,

        # Generalized Advantage Estimation parameter.
        gae_lambda=gae_lambda,

        # PPO policy clipping range.
        clip_range=clipping_range,

        # Weight of the entropy term.
        ent_coef=entropy_coefficient,

        # Weight of the value-function loss.
        vf_coef=value_function_coefficient,

        # Maximum gradient norm.
        max_grad_norm=maximum_gradient_norm,

        # Number of optimization epochs for each rollout buffer.
        n_epochs=10,

        # Neural network architecture:
        # two hidden layers with 64 neurons each for both actor and critic.
        policy_kwargs={
            "net_arch": {
                "pi": [64, 64],
                "vf": [64, 64]
            }
        },

        # TensorBoard logging folder.
        tensorboard_log=str(tensorboard_folder),

        # Random seed for reproducibility.
        seed=training_seed,

        # Display detailed training information.
        verbose=1,

        # CPU or CUDA.
        device=device
    )

    # ---------------------------------------------------------
    # 7. Display training configuration
    # ---------------------------------------------------------

    print()
    print("-" * 60)
    print("Training Configuration")
    print("-" * 60)

    print("Total timesteps:", total_timesteps)

    print("Episode length:", cfg.episode_length)

    print(
        "Approximate number of episodes:",
        total_timesteps // cfg.episode_length
    )

    print("Learning rate:", learning_rate)

    print("Rollout steps:", rollout_steps)

    print("Batch size:", batch_size)

    print("Discount factor:", discount_factor)

    print("GAE lambda:", gae_lambda)

    print("Clipping range:", clipping_range)

    print()
    print("-" * 60)
    print("Start Training")
    print("-" * 60)

    # ---------------------------------------------------------
    # 8. Train the PPO agent
    # ---------------------------------------------------------

    try:

        model.learn(
            total_timesteps=total_timesteps,
            tb_log_name="PPO_UAV_Normalized_Test",
            progress_bar=True
        )

    except KeyboardInterrupt:

        # Allow the user to stop training manually while still saving the current model.
        print()
        print("Training interrupted by user.")

    finally:

        # -----------------------------------------------------
        # 9. Save the trained model
        # -----------------------------------------------------

        # Save the trained PPO model.
        model.save(
            str(
                model_path
            )
        )

        # Save observation and reward normalization statistics.
        env.save(
            str(
                vec_normalize_path
            )
        )

        # Close the vectorized environment.
        env.close()

    # ---------------------------------------------------------
    # 10. Display output paths
    # ---------------------------------------------------------

    print()
    print("=" * 60)
    print("PPO Training Completed")
    print("=" * 60)

    print(
        "Saved model:",
        f"{model_path}.zip"
    )

    print(
        "VecNormalize statistics:",
        vec_normalize_path
    )

    print(
        "Monitor log:",
        f"{monitor_path}.monitor.csv"
    )

    print(
        "TensorBoard folder:",
        tensorboard_folder
    )


if __name__ == "__main__":

    main()