"""
utils.py Provide common utility functions for Design Task F.

1. Defines the discrete UAV action names.
2. Creates the standard project folders.
3. Checks whether required files exist.
4. Converts NumPy values into JSON-compatible values.
5. Saves JSON, CSV, and NumPy files.
6. Validates action sequences.
7. Validates UAV trajectories.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# =====================================================
# UAV Action Names
# =====================================================

ACTION_NAMES = {
    0: "Hover",
    1: "Right",
    2: "Left",
    3: "Forward",
    4: "Backward"
}

# =====================================================
# Create Project Folders
# =====================================================

def create_project_folders(project_root: str | Path = ".") -> dict[str, Path]:
    """
    The function creates:
    models/
    logs/
    results/
    figures/
    report/
    """

    # Convert the project root into a Path object.
    root = Path(project_root)

    # Define the standard Task F folders.
    folders = {
        "models": (root / "models"),
        "logs": (root / "logs"),
        "results": (root / "results"),
        "figures": (root / "figures"),
        "report": (root / "report")
    }

    # Create every folder if it does not already exist.
    for folder in folders.values():

        folder.mkdir(
            parents=True,
            exist_ok=True
        )

    return folders

# =====================================================
# Check Required File
# =====================================================

def require_file(file_path: str | Path) -> Path:
    """
    Check whether a required file exists.
    Return the Path object if the file exists.
    Raise FileNotFoundError if the file does not exist.
    """

    # Convert the input into a Path object.
    path = Path(file_path)

    # Check whether the path points to an existing file.
    if not path.is_file():

        raise FileNotFoundError(
            "Required file was not found: "
            f"{path}"
        )

    return path

# =====================================================
# Convert Values for JSON
# =====================================================

def convert_to_json_compatible(value: Any) -> Any:
    """
    Convert NumPy and Path objects into standard Python objects that can be written to a JSON file.
    """

    # Convert a NumPy array into a Python list.
    if isinstance(
        value,
        np.ndarray
    ):
        return value.tolist()

    # Convert a NumPy integer into a Python integer.
    if isinstance(
        value,
        np.integer
    ):
        return int(
            value
        )

    # Convert a NumPy floating-point number into a Python float.
    if isinstance(
        value,
        np.floating
    ):
        return float(
            value
        )

    # Convert a NumPy Boolean into a Python Boolean.
    if isinstance(
        value,
        np.bool_
    ):
        return bool(
            value
        )

    # Convert a Path object into a string.
    if isinstance(
        value,
        Path
    ):
        return str(
            value
        )

    # Recursively convert all values inside a dictionary.
    if isinstance(
        value,
        dict
    ):
        return {
            str(key): convert_to_json_compatible(item)
            for key, item in value.items()
        }

    # Recursively convert all values inside a list or tuple.
    if isinstance(
        value,
        (
            list,
            tuple
        )
    ):
        return [
            convert_to_json_compatible(item)
            for item in value
        ]

    # Return standard Python values without modification.
    return value

# =====================================================
# Save JSON File
# =====================================================

def save_json(data: Any, file_path: str | Path) -> Path:
    """
    Save data as an indented UTF-8 JSON file.
    """

    # Convert the output path into a Path object.
    path = Path(file_path)

    # Create the parent folder if required.
    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Convert all NumPy values before saving.
    json_data = convert_to_json_compatible(data)

    # Open the output JSON file.
    with path.open(
        mode="w",
        encoding="utf-8"
    ) as output_file:

        # Write the converted data to the JSON file.
        json.dump(
            json_data,
            output_file,
            indent=4
        )

    return path

# =====================================================
# Save CSV File
# =====================================================

def save_csv(dataframe: pd.DataFrame, file_path: str | Path) -> Path:
    """
    Save a Pandas DataFrame as a CSV file.
    """

    # Convert the output path into a Path object.
    path = Path(file_path)

    # Create the parent folder if required.
    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save the DataFrame without its index column.
    dataframe.to_csv(
        path,
        index=False
    )

    return path

# =====================================================
# Save NumPy File
# =====================================================

def save_numpy(array: np.ndarray, file_path: str | Path) -> Path:
    """
    Save a NumPy array as an NPY file.
    """

    # Convert the output path into a Path object.
    path = Path(file_path)

    # Create the parent folder if required.
    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Convert the input into an array and save it.
    np.save(
        path,
        np.asarray(
            array
        )
    )

    return path

# =====================================================
# Validate Action Sequence
# =====================================================

def validate_actions(actions: np.ndarray, expected_steps: int | None = None) -> np.ndarray:
    """
    Validate a Discrete(5) UAV action sequence.
    0: Hover
    1: Right
    2: Left
    3: Forward
    4: Backward
    """

    # Convert the input into a one-dimensional integer array.
    action_array = np.asarray(
        actions,
        dtype=int
    )

    # Check that the action array is one-dimensional.
    if action_array.ndim != 1:

        raise ValueError(
            "The action array must be one-dimensional."
        )

    # Check the expected number of actions if provided.
    if (
        expected_steps is not None
        and len(action_array) != expected_steps
    ):

        raise ValueError(
            "Unexpected action count: "
            f"expected {expected_steps}, "
            f"received {len(action_array)}."
        )

    # Find any action values outside the valid range.
    invalid_actions = action_array[
        (action_array < 0)
        |
        (action_array > 4)
    ]

    # Raise an error if invalid actions were detected.
    if invalid_actions.size > 0:

        raise ValueError(
            "Invalid actions detected: "
            f"{np.unique(invalid_actions)}"
        )

    return action_array

# =====================================================
# Validate UAV Trajectory
# =====================================================

def validate_trajectory(
    trajectory: np.ndarray,
    start_position: np.ndarray,
    end_position: np.ndarray,
    step_distance: float,
    expected_steps: int | None = None,
    tolerance: float = 1e-9
) -> dict[str, Any]:
    """
    Validate a complete UAV trajectory.
    The function checks:
    1. Trajectory shape.
    2. Number of trajectory points.
    3. Initial UAV position.
    4. Final UAV position.
    5. Axis-only movement.
    6. Fixed UAV altitude.
    7. Horizontal step distance.
    """

    # Convert the trajectory into a floating-point array.
    trajectory_array = np.asarray(
        trajectory,
        dtype=float
    )

    # Convert the configured start position into an array.
    start = np.asarray(
        start_position,
        dtype=float
    )

    # Convert the configured terminal position into an array.
    end = np.asarray(
        end_position,
        dtype=float
    )

    # Check that each trajectory point contains x, y, and z.
    if (
        trajectory_array.ndim != 2
        or trajectory_array.shape[1] != 3
    ):

        raise ValueError(
            "The trajectory must have shape "
            "(number_of_points, 3)."
        )

    # A trajectory with N actions must contain N + 1 positions.
    if (
        expected_steps is not None
        and len(trajectory_array) != expected_steps + 1
    ):

        raise ValueError(
            "Unexpected trajectory length: "
            f"expected {expected_steps + 1}, "
            f"received {len(trajectory_array)}."
        )

    # Check the initial UAV position.
    if not np.allclose(
        trajectory_array[0],
        start,
        atol=tolerance
    ):

        raise ValueError(
            "The trajectory does not start at the configured start position."
        )

    # Check the final UAV position.
    if not np.allclose(
        trajectory_array[-1],
        end,
        atol=tolerance
    ):

        raise ValueError(
            "The trajectory does not finish at the configured end position."
        )

    # Calculate the movement between consecutive positions.
    movements = np.diff(
        trajectory_array,
        axis=0
    )

    # Check whether movement occurred along the x-axis.
    moved_in_x = (
        np.abs(
            movements[:, 0]
        )
        > tolerance
    )

    # Check whether movement occurred along the y-axis.
    moved_in_y = (
        np.abs(
            movements[:, 1]
        )
        > tolerance
    )

    # Count movements that changed both x and y.
    diagonal_count = int(
        np.sum(
            moved_in_x
            &
            moved_in_y
        )
    )

    # Diagonal movement is not allowed.
    if diagonal_count > 0:

        raise ValueError(
            "Diagonal movements detected: "
            f"{diagonal_count}"
        )

    # Check that the UAV altitude remains constant.
    if not np.allclose(
        movements[:, 2],
        0.0,
        atol=tolerance
    ):

        raise ValueError(
            "The UAV altitude changes inside the trajectory."
        )

    # Calculate the horizontal movement distance at every step.
    horizontal_step_distances = np.linalg.norm(
        movements[:, :2],
        axis=1
    )

    # A valid step must either hover or move one-step distance.
    valid_step_distances = (
        np.isclose(
            horizontal_step_distances,
            0.0,
            atol=tolerance
        )
        |
        np.isclose(
            horizontal_step_distances,
            step_distance,
            atol=tolerance
        )
    )

    # Check whether any invalid movement distance was detected.
    if not np.all(valid_step_distances):

        invalid_distances = np.unique(
            horizontal_step_distances[
                ~valid_step_distances
            ]
        )

        raise ValueError(
            "Invalid horizontal step distances detected: "
            f"{invalid_distances}"
        )

    # Count the number of hovering steps.
    hover_steps = int(
        np.sum(
            np.isclose(
                horizontal_step_distances,
                0.0,
                atol=tolerance
            )
        )
    )

    # Count the number of movement steps.
    movement_steps = int(
        np.sum(
            np.isclose(
                horizontal_step_distances,
                step_distance,
                atol=tolerance
            )
        )
    )

    # Calculate the final three-dimensional position error.
    final_position_error = float(
        np.linalg.norm(
            trajectory_array[-1]
            - end
        )
    )

    # Return a numerical trajectory summary.
    trajectory_summary = {
        "number_of_points": len(
            trajectory_array
        ),
        "number_of_steps": len(
            movements
        ),
        "hover_steps": hover_steps,
        "movement_steps": movement_steps,
        "diagonal_steps": diagonal_count,
        "final_position_error_m": final_position_error
    }

    return trajectory_summary

# =====================================================
# Module Test
# =====================================================

if __name__ == "__main__":

    print()
    print("=" * 60)
    print("Task F Utility Module Test")
    print("=" * 60)

    # Create the standard project folders.
    project_folders = create_project_folders()

    print("Project folders:", project_folders)

    # Create a short valid action sequence.
    test_actions = np.array(
        [
            0,
            1,
            1,
            3,
            3
        ],
        dtype=int
    )

    # Validate the test action sequence.
    validated_actions = validate_actions(
        test_actions,
        expected_steps=5
    )

    print("Validated actions:", validated_actions)

    # Create a short valid UAV trajectory.
    test_trajectory = np.array(
        [
            [0.0, 0.0, 50.0],
            [0.0, 0.0, 50.0],
            [10.0, 0.0, 50.0],
            [20.0, 0.0, 50.0],
            [20.0, 10.0, 50.0],
            [20.0, 20.0, 50.0]
        ],
        dtype=float
    )

    # Validate the test trajectory.
    trajectory_summary = validate_trajectory(
        trajectory=test_trajectory,
        start_position=np.array(
            [0.0, 0.0, 50.0],
            dtype=float
        ),
        end_position=np.array(
            [20.0, 20.0, 50.0],
            dtype=float
        ),
        step_distance=10.0,
        expected_steps=5
    )

    print("Trajectory summary:", trajectory_summary)

    print()
    print("=" * 60)
    print("Utility Module Test Completed")
    print("=" * 60)