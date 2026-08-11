"""
Generate received-power data for Plot 1 and Plot 2.

Plot 1:
    Received power in Watts versus communication distance for different path-loss exponents.

Plot 2:
    Received power in dBW versus communication distance for different path-loss exponents.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from config import Config
from channel_model import (
    calculate_received_power,
    watt_to_dbw
)

# =====================================================
# Path-Loss Experiment Parameters
# =====================================================

# Define the path-loss exponents used in Plot 1 and Plot 2.
PATH_LOSS_EXPONENTS = (
    2.0,
    2.5,
    3.0,
    3.5
)

# Define the minimum communication distance (m).
MINIMUM_DISTANCE_M = 50.0

# Define the maximum communication distance (m).
MAXIMUM_DISTANCE_M = 150.0

# Define the number of distance samples.
NUMBER_OF_DISTANCE_SAMPLES = 200

# =====================================================
# Communication Distance Generation
# =====================================================

def generate_communication_distances() -> np.ndarray:
    """
    Generate logarithmically spaced communication distances.

    A logarithmic distance range is used because the horizontal axis of Plot 1 and Plot 2 will use a logarithmic scale.
    """

    communication_distances = np.logspace(
        np.log10(MINIMUM_DISTANCE_M),
        np.log10(MAXIMUM_DISTANCE_M),
        NUMBER_OF_DISTANCE_SAMPLES
    )

    return communication_distances

# =====================================================
# Path-Loss Data Generation
# =====================================================

def generate_path_loss_data(
    cfg: Config
) -> pd.DataFrame:
    """
    Generate received-power data for different path-loss exponents.

    The received power is calculated under ideal MRT beamforming.
    Therefore, the ideal transmit-array gain is equal to the number of transmit antennas.
    """

    # Generate the communication-distance samples.
    communication_distances = (
        generate_communication_distances()
    )

    # Create the first column of the output table.
    experiment_data = {
        "distance_m": communication_distances
    }

    # Calculate received power for every path-loss exponent.
    for path_loss_exponent in PATH_LOSS_EXPONENTS:

        # Calculate received power in Watts.
        received_power_w = calculate_received_power(
            distances=communication_distances,
            transmit_power_w=cfg.transmit_power_w,
            cfg=cfg,
            path_loss_exponent=path_loss_exponent,
            num_users=1
        )

        # Convert received power from Watts to dBW.
        received_power_dbw = watt_to_dbw(
            received_power_w
        )

        # Create readable CSV column names.
        exponent_label = str(
            path_loss_exponent
        ).replace(
            ".",
            "_"
        )

        received_power_w_column = (
            f"received_power_w_eta_{exponent_label}"
        )

        received_power_dbw_column = (
            f"received_power_dbw_eta_{exponent_label}"
        )

        # Add the calculated results to the output table.
        experiment_data[
            received_power_w_column
        ] = received_power_w

        experiment_data[
            received_power_dbw_column
        ] = received_power_dbw

    # Convert the complete dictionary into a DataFrame.
    path_loss_dataframe = pd.DataFrame(
        experiment_data
    )

    return path_loss_dataframe

# =====================================================
# Path-Loss Data Validation
# =====================================================

def validate_path_loss_data(
    path_loss_dataframe: pd.DataFrame
) -> None:
    """
    Validate the generated path-loss experiment data.
    """

    # Check the expected number of rows.
    if len(path_loss_dataframe) != (
        NUMBER_OF_DISTANCE_SAMPLES
    ):

        raise ValueError(
            "Unexpected number of distance samples: "
            f"{len(path_loss_dataframe)}"
        )

    # Check whether any value is missing.
    if path_loss_dataframe.isnull().any().any():

        raise ValueError(
            "The generated path-loss data contains missing values."
        )

    # Convert the complete DataFrame to a NumPy array.
    numerical_data = path_loss_dataframe.to_numpy(
        dtype=float
    )

    # Check whether every value is finite.
    if not np.all(
        np.isfinite(numerical_data)
    ):

        raise ValueError(
            "The generated path-loss data contains non-finite values."
        )

    # Extract the distance column.
    communication_distances = (
        path_loss_dataframe[
            "distance_m"
        ].to_numpy(
            dtype=float
        )
    )

    # Check whether every distance is positive.
    if not np.all(
        communication_distances > 0.0
    ):

        raise ValueError(
            "Communication distances must be positive."
        )

    # Check whether distances are strictly increasing.
    if not np.all(
        np.diff(communication_distances) > 0.0
    ):

        raise ValueError(
            "Communication distances must be strictly increasing."
        )

    # Validate every received-power column.
    received_power_columns = [
        column_name
        for column_name
        in path_loss_dataframe.columns
        if column_name.startswith(
            "received_power_w_"
        )
    ]

    for column_name in received_power_columns:

        received_power_w = (
            path_loss_dataframe[
                column_name
            ].to_numpy(
                dtype=float
            )
        )

        # Received power must always be positive.
        if not np.all(
            received_power_w > 0.0
        ):

            raise ValueError(
                "Received power must be positive in column: "
                f"{column_name}"
            )

        # Received power must decrease as distance increases.
        if not np.all(
            np.diff(received_power_w) < 0.0
        ):

            raise ValueError(
                "Received power must decrease with distance in column: "
                f"{column_name}"
            )

# =====================================================
# Path-Loss Data Saving
# =====================================================

def save_path_loss_data(
    path_loss_dataframe: pd.DataFrame,
    output_path: Path
) -> None:
    """
    Save the path-loss experiment data as a CSV file.
    """

    # Create the parent folder when it does not exist.
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save the DataFrame without its row index.
    path_loss_dataframe.to_csv(
        output_path,
        index=False
    )

# =====================================================
# Experiment Summary
# =====================================================

def print_experiment_summary(
    cfg: Config,
    path_loss_dataframe: pd.DataFrame,
    output_path: Path
) -> None:
    """
    Print a summary of the completed path-loss experiment.
    """

    print("=" * 60)
    print("Path-Loss Experiment Completed")
    print("=" * 60)

    print(
        f"Transmit power: "
        f"{cfg.transmit_power_w} W"
    )

    print(
        f"Number of transmit antennas: "
        f"{cfg.num_antennas}"
    )

    print(
        "Beamforming assumption: "
        "Ideal MRT transmit-array gain"
    )

    print(
        f"Distance range: "
        f"{MINIMUM_DISTANCE_M} m "
        f"to {MAXIMUM_DISTANCE_M} m"
    )

    print(
        f"Number of distance samples: "
        f"{NUMBER_OF_DISTANCE_SAMPLES}"
    )

    print(
        "Path-loss exponents: "
        f"{PATH_LOSS_EXPONENTS}"
    )

    print(
        f"Generated table shape: "
        f"{path_loss_dataframe.shape}"
    )

    print(
        f"Output file: "
        f"{output_path}"
    )

    print(
        "=" * 60
    )

# =====================================================
# Main Path-Loss Experiment
# =====================================================

def main() -> None:
    """
    Run the complete path-loss experiment.
    """

    # Create the global simulation configuration.
    cfg = Config()

    # Define the output CSV path.
    output_path = (
        Path("results")
        / "received_power_distance.csv"
    )

    # Generate the received-power experiment data.
    path_loss_dataframe = (
        generate_path_loss_data(
            cfg
        )
    )

    # Validate the generated results before saving.
    validate_path_loss_data(
        path_loss_dataframe
    )

    # Save the validated experiment data.
    save_path_loss_data(
        path_loss_dataframe,
        output_path
    )

    # Display the completed experiment summary.
    print_experiment_summary(
        cfg,
        path_loss_dataframe,
        output_path
    )


# =====================================================
# Module Execution
# =====================================================

if __name__ == "__main__":

    main()