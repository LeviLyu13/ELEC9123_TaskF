"""
Main experiment entry point for ELEC9123 Design Task F.

This module connects the PPO training, evaluation, trajectory
benchmarking, analytical evaluation, and visualization modules.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable

from config import Config
from evaluate_path_loss import main as evaluate_path_loss_main
from evaluate_power_budget import main as evaluate_power_budget_main
from evaluate_ppo import main as evaluate_ppo_main
from train_ppo import main as train_ppo_main
from trajectory import (
    evaluate_all_trajectory_benchmarks,
    save_deterministic_episodes
)
from visualization import main as visualization_main


# Define all folders required by the project.
PROJECT_FOLDERS = (
    Path("models"),
    Path("logs"),
    Path("logs") / "tensorboard",
    Path("results"),
    Path("figures"),
    Path("report")
)


def create_project_folders() -> None:
    """
    Create all required project folders.

    Existing folders are preserved.
    """

    for folder_path in PROJECT_FOLDERS:

        folder_path.mkdir(
            parents=True,
            exist_ok=True
        )


def print_section(title: str) -> None:
    """
    Print a formatted section heading.

    Parameters
    ----------
    title:
        Name of the experiment section.
    """

    print()
    print("=" * 60)
    print(title)
    print("=" * 60)


def run_stage(
    stage_name: str,
    stage_function: Callable[[], object]
) -> object:
    """
    Run one experiment stage and report its status.

    Parameters
    ----------
    stage_name:
        Readable name of the experiment stage.

    stage_function:
        Function executed for the current stage.

    Returns
    -------
    object
        Value returned by the stage function.
    """

    print_section(
        stage_name
    )

    try:

        stage_result = stage_function()

    except Exception as error:

        print()
        print(
            f"{stage_name}: Failed"
        )

        print(
            f"Error type: {type(error).__name__}"
        )

        print(
            f"Error message: {error}"
        )

        raise

    print()
    print(
        f"{stage_name}: Completed"
    )

    return stage_result


def train_workflow() -> None:
    """
    Train and save the PPO model.

    This workflow may take several minutes.
    """

    run_stage(
        stage_name="PPO Training",
        stage_function=train_ppo_main
    )


def analytical_workflow() -> None:
    """
    Generate analytical received-power data.

    The generated data are used by Plot 1 to Plot 4.
    """

    run_stage(
        stage_name=(
            "Received Power versus Communication Distance"
        ),
        stage_function=evaluate_path_loss_main
    )

    run_stage(
        stage_name=(
            "Received Power versus Transmit Power Budget"
        ),
        stage_function=evaluate_power_budget_main
    )


def evaluation_workflow(
    cfg: Config
) -> None:
    """
    Evaluate the PPO policy and all trajectory benchmarks.

    Parameters
    ----------
    cfg:
        Global Task F configuration.
    """

    # Evaluate the trained PPO model first.
    #
    # This stage generates:
    # ppo_evaluation.csv
    # ppo_actions.npy
    # ppo_trajectory.npy
    # user_positions.npy
    # ppo_evaluation_summary.json
    # optimized_trajectories.npy
    # optimized_user_positions.npy
    run_stage(
        stage_name="PPO Policy Evaluation",
        stage_function=evaluate_ppo_main
    )

    # Generate the deterministic trajectories and user positions for 16 independently seeded episodes.
    run_stage(
        stage_name=(
            "Deterministic Trajectories "
            "for 16 Episodes"
        ),
        stage_function=lambda: (
            save_deterministic_episodes(
                cfg
            )
        )
    )

    # Evaluate the four trajectory and beamforming combinations:
    #
    # 1. Deterministic trajectory with random beamforming.
    # 2. Deterministic trajectory with MRT beamforming.
    # 3. PPO-optimized trajectory with random beamforming.
    # 4. PPO-optimized trajectory with MRT beamforming.
    run_stage(
        stage_name=(
            "Four Trajectory and Beamforming Benchmarks"
        ),
        stage_function=lambda: (
            evaluate_all_trajectory_benchmarks(
                cfg
            )
        )
    )


def visualization_workflow() -> None:
    """
    Generate Plot 1 to Plot 11 using saved result data.
    """

    run_stage(
        stage_name="Plot 1 to Plot 11",
        stage_function=visualization_main
    )


def all_workflow(
    cfg: Config
) -> None:
    """
    Run the complete experiment without retraining PPO.

    Parameters
    ----------
    cfg:
        Global Task F configuration.
    """

    analytical_workflow()

    evaluation_workflow(
        cfg
    )

    visualization_workflow()


def full_workflow(
    cfg: Config
) -> None:
    """
    Retrain PPO and then run the complete experiment.

    Parameters
    ----------
    cfg:
        Global Task F configuration.
    """

    train_workflow()

    all_workflow(
        cfg
    )


def parse_arguments() -> argparse.Namespace:
    """
    Read the command-line mode selected by the user.

    Returns
    -------
    argparse.Namespace
        Parsed command-line arguments.
    """

    # Create the command-line argument parser.
    parser = argparse.ArgumentParser(
        description=(
            "Run the ELEC9123 Design Task F UAV communication experiment."
        ),
        epilog=(
            "Available modes:\n"
            "\n"
            "  train\n"
            "    Train a new PPO model and save the model, "
            "normalization statistics, and training logs.\n"
            "\n"
            "  evaluate\n"
            "    Load the existing PPO model, evaluate the "
            "optimized policy, generate 16 trajectory episodes, "
            "and calculate all four benchmark cases.\n"
            "\n"
            "  visualize\n"
            "    Load the existing CSV, NPY, and training-log "
            "files and generate Plot 1 to Plot 11. "
            "No model training or evaluation is performed.\n"
            "\n"
            "  all\n"
            "    Generate the analytical received-power data, "
            "evaluate the existing PPO model, calculate all "
            "benchmark cases, and generate Plot 1 to Plot 11. "
            "The PPO model is not retrained.\n"
            "\n"
            "  full\n"
            "    Retrain the PPO model and then run the complete "
            "analytical, evaluation, benchmark, and visualization "
            "workflow.\n"
        ),
        formatter_class=(
            argparse.RawTextHelpFormatter
        )
    )

    # Add the experiment-mode argument.
    parser.add_argument(
        "--mode",
        type=str,
        choices=(
            "train",
            "evaluate",
            "visualize",
            "all",
            "full"
        ),
        default="all",
        help=(
            "Select the experiment workflow. "
            "The default mode is 'all'."
        )
    )

    # Parse and return the command-line arguments.
    return parser.parse_args()


def main() -> None:
    """
    Run the selected Task F experiment workflow.
    """

    # Read the command-line mode.
    arguments = parse_arguments()

    # Create the global configuration.
    cfg = Config()

    # Ensure that all output folders exist.
    create_project_folders()

    print()
    print("=" * 60)
    print("ELEC9123 Design Task F")
    print("=" * 60)

    print(
        f"Selected mode: {arguments.mode}"
    )

    # Select the requested workflow.
    if arguments.mode == "train":

        train_workflow()

    elif arguments.mode == "evaluate":

        evaluation_workflow(
            cfg
        )

    elif arguments.mode == "visualize":

        visualization_workflow()

    elif arguments.mode == "all":

        all_workflow(
            cfg
        )

    elif arguments.mode == "full":

        full_workflow(
            cfg
        )

    else:

        raise ValueError(
            "Unsupported experiment mode: "
            f"{arguments.mode}"
        )

    print_section(
        "Task F Workflow Completed"
    )

    print(
        f"Completed mode: {arguments.mode}"
    )


if __name__ == "__main__":

    main()