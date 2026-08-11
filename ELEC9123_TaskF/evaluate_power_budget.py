"""
Generate received-power data for Plot 3 and Plot 4.

Plot 3:
    Received power in Watts versus transmit power budget for different numbers of users.

Plot 4:
    Received power in dBW versus transmit power budget for different numbers of users.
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
# Power-Budget Experiment Parameters
# =====================================================

# Define the numbers of users used in Plot 3 and Plot 4.
NUMBER_OF_USERS_VALUES = (
    1,
    2,
    3,
    4
)

# Define the minimum transmit power budget (W).
MINIMUM_TRANSMIT_POWER_W = 0.05

# Define the maximum transmit power budget (W).
MAXIMUM_TRANSMIT_POWER_W = 1.0

# Define the number of transmit-power samples.
NUMBER_OF_POWER_SAMPLES = 100

# Define the reference communication distance (m).
REFERENCE_DISTANCE_M = 100.0

# =====================================================
# Transmit-Power Generation
# =====================================================

def generate_transmit_power_budgets() -> np.ndarray:
    """
    Generate linearly spaced transmit-power budgets.
    """

    transmit_power_budgets = np.linspace(
        MINIMUM_TRANSMIT_POWER_W,
        MAXIMUM_TRANSMIT_POWER_W,
        NUMBER_OF_POWER_SAMPLES
    )

    return transmit_power_budgets

# =====================================================
# Power-Budget Data Generation
# =====================================================

def generate_power_budget_data(
    cfg: Config
) -> pd.DataFrame:
    """
    Generate received-power data for different numbers of users.

    The total transmit power is equally allocated among all users.
    The received power is calculated at a fixed communication distance under ideal MRT beamforming.
    """

    # Generate the transmit-power samples.
    transmit_power_budgets = (
        generate_transmit_power_budgets()
    )

    # Create the first column of the output table.
    experiment_data = {
        "transmit_power_w": transmit_power_budgets
    }

    # Calculate received power for every number of users.
    for number_of_users in NUMBER_OF_USERS_VALUES:

        # Calculate received power in Watts.
        received_power_w = calculate_received_power(
            distances=REFERENCE_DISTANCE_M,
            transmit_power_w=transmit_power_budgets,
            cfg=cfg,
            path_loss_exponent=cfg.path_loss_exponent,
            num_users=number_of_users
        )

        # Convert received power from Watts to dBW.
        received_power_dbw = watt_to_dbw(
            received_power_w
        )

        # Create readable CSV column names.
        received_power_w_column = (
            f"received_power_w_k_{number_of_users}"
        )

        received_power_dbw_column = (
            f"received_power_dbw_k_{number_of_users}"
        )

        # Add the calculated results to the output table.
        experiment_data[
            received_power_w_column
        ] = received_power_w

        experiment_data[
            received_power_dbw_column
        ] = received_power_dbw

    # Convert the complete dictionary into a DataFrame.
    power_budget_dataframe = pd.DataFrame(
        experiment_data
    )

    return power_budget_dataframe

# =====================================================
# Power-Budget Data Validation
# =====================================================

def validate_power_budget_data(
    power_budget_dataframe: pd.DataFrame
) -> None:
    """
    Validate the generated power-budget experiment data.
    """

    # Check the expected number of rows.
    if len(power_budget_dataframe) != (
        NUMBER_OF_POWER_SAMPLES
    ):

        raise ValueError(
            "Unexpected number of transmit-power samples: "
            f"{len(power_budget_dataframe)}"
        )

    # Check whether any value is missing.
    if power_budget_dataframe.isnull().any().any():

        raise ValueError(
            "The generated power-budget data contains missing values."
        )

    # Convert the complete DataFrame to a NumPy array.
    numerical_data = power_budget_dataframe.to_numpy(
        dtype=float
    )

    # Check whether every value is finite.
    if not np.all(
        np.isfinite(numerical_data)
    ):

        raise ValueError(
            "The generated power-budget data contains non-finite values."
        )

    # Extract the transmit-power column.
    transmit_power_budgets = (
        power_budget_dataframe[
            "transmit_power_w"
        ].to_numpy(
            dtype=float
        )
    )

    # Check whether every transmit-power value is positive.
    if not np.all(
        transmit_power_budgets > 0.0
    ):

        raise ValueError(
            "Transmit-power budgets must be positive."
        )

    # Check whether transmit-power values are strictly increasing.
    if not np.all(
        np.diff(transmit_power_budgets) > 0.0
    ):

        raise ValueError(
            "Transmit-power budgets must be strictly increasing."
        )

    # Validate the received-power results for every user count.
    for number_of_users in NUMBER_OF_USERS_VALUES:

        received_power_w_column = (
            f"received_power_w_k_{number_of_users}"
        )

        received_power_dbw_column = (
            f"received_power_dbw_k_{number_of_users}"
        )

        # Extract the received power in Watts.
        received_power_w = (
            power_budget_dataframe[
                received_power_w_column
            ].to_numpy(
                dtype=float
            )
        )

        # Extract the received power in dBW.
        received_power_dbw = (
            power_budget_dataframe[
                received_power_dbw_column
            ].to_numpy(
                dtype=float
            )
        )

        # Received power in Watts must always be positive.
        if not np.all(
            received_power_w > 0.0
        ):

            raise ValueError(
                "Received power must be positive in column: "
                f"{received_power_w_column}"
            )

        # Received power must increase with transmit power.
        if not np.all(
            np.diff(received_power_w) > 0.0
        ):

            raise ValueError(
                "Received power must increase with transmit power in column: "
                f"{received_power_w_column}"
            )

        # Validate the conversion from Watts to dBW.
        expected_received_power_dbw = watt_to_dbw(
            received_power_w
        )

        if not np.allclose(
            received_power_dbw,
            expected_received_power_dbw,
            rtol=1e-10,
            atol=1e-12
        ):

            raise ValueError(
                "Incorrect Watt-to-dBW conversion in column: "
                f"{received_power_dbw_column}"
            )

    # Check whether received power decreases when more users share the same total transmit-power budget.
    for lower_user_count, higher_user_count in zip(
        NUMBER_OF_USERS_VALUES[:-1],
        NUMBER_OF_USERS_VALUES[1:]
    ):

        lower_user_count_power = (
            power_budget_dataframe[
                f"received_power_w_k_{lower_user_count}"
            ].to_numpy(
                dtype=float
            )
        )

        higher_user_count_power = (
            power_budget_dataframe[
                f"received_power_w_k_{higher_user_count}"
            ].to_numpy(
                dtype=float
            )
        )

        if not np.all(
            lower_user_count_power
            > higher_user_count_power
        ):

            raise ValueError(
                "Received power must decrease when the number of users increases."
            )

# =====================================================
# Power-Budget Data Saving
# =====================================================

def save_power_budget_data(
    power_budget_dataframe: pd.DataFrame,
    output_path: Path
) -> None:
    """
    Save the power-budget experiment data as a CSV file.
    """

    # Create the parent folder when it does not exist.
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save the DataFrame without its row index.
    power_budget_dataframe.to_csv(
        output_path,
        index=False
    )

# =====================================================
# Experiment Summary
# =====================================================

def print_experiment_summary(
    cfg: Config,
    power_budget_dataframe: pd.DataFrame,
    output_path: Path
) -> None:
    """
    Print a summary of the completed power-budget experiment.
    """

    print("=" * 60)
    print("Power-Budget Experiment Completed")
    print("=" * 60)

    print(
        f"Transmit-power range: "
        f"{MINIMUM_TRANSMIT_POWER_W} W "
        f"to {MAXIMUM_TRANSMIT_POWER_W} W"
    )

    print(
        f"Number of power samples: "
        f"{NUMBER_OF_POWER_SAMPLES}"
    )

    print(
        f"Reference distance: "
        f"{REFERENCE_DISTANCE_M} m"
    )

    print(
        f"Path-loss exponent: "
        f"{cfg.path_loss_exponent}"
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
        "Numbers of users: "
        f"{NUMBER_OF_USERS_VALUES}"
    )

    print(
        "Power allocation: "
        "Equal power allocation among users"
    )

    print(
        f"Generated table shape: "
        f"{power_budget_dataframe.shape}"
    )

    print(
        f"Output file: "
        f"{output_path}"
    )

    print("=" * 60)

# =====================================================
# Main Power-Budget Experiment
# =====================================================

def main() -> None:
    """
    Run the complete power-budget experiment.
    """

    # Create the global simulation configuration.
    cfg = Config()

    # Define the output CSV path.
    output_path = (
        Path("results")
        / "received_power_transmit.csv"
    )

    # Generate the received-power experiment data.
    power_budget_dataframe = (
        generate_power_budget_data(
            cfg
        )
    )

    # Validate the generated results before saving.
    validate_power_budget_data(
        power_budget_dataframe
    )

    # Save the validated experiment data.
    save_power_budget_data(
        power_budget_dataframe,
        output_path
    )

    # Display the completed experiment summary.
    print_experiment_summary(
        cfg,
        power_budget_dataframe,
        output_path
    )

# =====================================================
# Module Execution
# =====================================================

if __name__ == "__main__":

    main()