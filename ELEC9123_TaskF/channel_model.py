import numpy as np

from config import Config

# =====================================================
# User Position Generation
# =====================================================

def generate_user_positions(
    cfg: Config,
    seed: int | None = None
) -> np.ndarray:
    """
    Generate ground-user positions uniformly in the XY plane.
    """

    # Use the configured seed when no alternative episode seed is provided.
    if seed is None:

        seed = cfg.random_seed

    # Create an independent random-number generator.
    rng = np.random.default_rng(seed)

    # Generate user X coordinates.
    users_x = rng.uniform(
        cfg.x_min,
        cfg.x_max,
        cfg.num_users
    )

    # Generate user Y coordinates.
    users_y = rng.uniform(
        cfg.y_min,
        cfg.y_max,
        cfg.num_users
    )

    # Place every communication user on the ground.
    users_z = np.zeros(
        cfg.num_users
    )

    # Combine X, Y and Z coordinates.
    user_positions = np.column_stack(
        (
            users_x,
            users_y,
            users_z
        )
    )

    return user_positions

# =====================================================
# Wavelength Calculation
# =====================================================

def calculate_wavelength(cfg: Config) -> float:
    """Calculate the carrier wavelength."""

    speed_of_light = 3e8

    wavelength = (speed_of_light / cfg.carrier_frequency_hz)

    return wavelength

# =====================================================
# Antenna Spacing
# =====================================================

def calculate_antenna_spacing(cfg: Config) -> float:
    """Calculate half-wavelength antenna spacing."""

    wavelength = calculate_wavelength(cfg)

    antenna_spacing = wavelength / 2

    return antenna_spacing

# =====================================================
# ULA Position Generation
# =====================================================

def generate_ula_positions(uav_position: np.ndarray, cfg: Config) -> np.ndarray:
    """Generate the 3D positions of all ULA antenna elements."""

    uav_position = np.asarray(uav_position, dtype=float)

    antenna_spacing = calculate_antenna_spacing(cfg)

    antenna_indices = (np.arange(cfg.num_antennas) - (cfg.num_antennas - 1) / 2)

    y_offsets = (antenna_indices * antenna_spacing)

    antenna_positions = np.repeat(
        uav_position[None, :],
        cfg.num_antennas,
        axis=0
    )

    antenna_positions[:, 1] += y_offsets

    return antenna_positions

# =====================================================
# Distance Calculation
# =====================================================

def calculate_distances(antenna_positions: np.ndarray, user_positions: np.ndarray) -> np.ndarray:
    """Calculate distances from every antenna to every user."""

    antenna_positions = np.asarray(antenna_positions, dtype=float)

    user_positions = np.asarray(user_positions, dtype=float)

    displacement = (user_positions[:, None, :] - antenna_positions[None, :, :])

    distances = np.linalg.norm(displacement, axis=2)

    distances = np.maximum(distances, 1e-9)

    return distances

# =====================================================
# Reference Gain Calculation
# =====================================================

def calculate_reference_gain(wavelength: float) -> float:
    """Calculate the free-space power gain at 1 metre."""

    reference_gain = ( wavelength / (4 * np.pi) ) ** 2

    return reference_gain

# =====================================================
# Path-Gain Calculation
# =====================================================

def calculate_path_gain(
    distances: np.ndarray,
    path_loss_exponent: float,
    reference_gain: float
) -> np.ndarray:
    """Calculate the large-scale channel power gain."""

    path_gain = ( reference_gain / np.power(distances, path_loss_exponent) )

    return path_gain

# =====================================================
# Calculate Received Signal Power #####################
# =====================================================

def calculate_received_power(
    distances: float | np.ndarray,
    transmit_power_w: float | np.ndarray,
    cfg: Config,
    path_loss_exponent: float | None = None,
    num_users: int = 1
) -> np.ndarray:
    """
    Calculate the approximate received signal power for a communication user.

    The total transmit power is divided equally among all users. MRT array gain is approximated by the
    number of transmit antennas.
    """

    # Convert the input distances into a NumPy array.
    distance_array = np.asarray(
        distances,
        dtype=float
    )

    # Convert transmit-power input into a NumPy array.
    transmit_power_array = np.asarray(
        transmit_power_w,
        dtype=float
    )

    # Check that every link distance is positive.
    if np.any(
        distance_array <= 0.0
    ):

        raise ValueError("All link distances must be positive.")

    # Check that the transmit-power budget is positive.
    if np.any(
            transmit_power_array <= 0.0
    ):

        raise ValueError("The transmit power must be positive.")

    # Check that the number of users is valid.
    if num_users <= 0:

        raise ValueError("The number of users must be positive.")

    # Use the configured PLE if no alternative is provided.
    if path_loss_exponent is None:

        selected_path_loss_exponent = (
            cfg.path_loss_exponent
        )

    else:

        selected_path_loss_exponent = (
            path_loss_exponent
        )

    # Check that the selected PLE is positive.
    if selected_path_loss_exponent <= 0.0:

        raise ValueError("The path-loss exponent must be positive.")

    # Calculate the carrier wavelength.
    wavelength = calculate_wavelength(
        cfg
    )

    # Calculate the free-space reference gain.
    reference_gain = calculate_reference_gain(
        wavelength
    )

    # Calculate the path gain for every distance.
    path_gain = calculate_path_gain(
        distances=distance_array,
        path_loss_exponent=selected_path_loss_exponent,
        reference_gain=reference_gain
    )

    # Divide the total transmit power equally among users.
    power_per_user = (
        transmit_power_w
        /
        num_users
    )

    # Approximate the MRT transmit-array gain.
    transmit_array_gain = (
        cfg.num_antennas
    )

    # Calculate the received signal power.
    received_power_w = (
        power_per_user
        *
        transmit_array_gain
        *
        path_gain
    )

    return received_power_w

# =====================================================
# Convert Watts to dBW
# =====================================================

def watt_to_dbw(
    power_w: np.ndarray | float
) -> np.ndarray:
    """
    Convert power from Watts to dBW.
    """

    # Convert the input into a NumPy array.
    power_array = np.asarray(
        power_w,
        dtype=float
    )

    # Prevent logarithm of zero.
    safe_power_array = np.maximum(
        power_array,
        1e-30
    )

    # Convert Watts into dBW.
    power_dbw = (
        10.0
        *
        np.log10(
            safe_power_array
        )
    )

    return power_dbw

# =====================================================
# LoS Phase Calculation
# =====================================================

def calculate_los_phase(
    distances: np.ndarray,
    wavelength: float
) -> np.ndarray:
    """Calculate the LoS propagation phase."""

    phase = np.exp(-1j * 2 * np.pi * distances / wavelength)

    return phase

# =====================================================
# LoS Channel Matrix
# =====================================================

def generate_los_channel_matrix(
    uav_position: np.ndarray,
    user_positions: np.ndarray,
    cfg: Config,
    path_loss_exponent: float | None = None
) -> np.ndarray:
    """Generate the LoS channel matrix for all users."""

    if path_loss_exponent is None:
        path_loss_exponent = cfg.path_loss_exponent

    wavelength = calculate_wavelength(cfg)

    antenna_positions = generate_ula_positions(
        uav_position,
        cfg
    )

    distances = calculate_distances(
        antenna_positions,
        user_positions
    )

    reference_gain = calculate_reference_gain(
        wavelength
    )

    path_gain = calculate_path_gain(
        distances,
        path_loss_exponent,
        reference_gain
    )

    phase = calculate_los_phase(
        distances,
        wavelength
    )

    channel_matrix = (np.sqrt(path_gain) * phase)

    return channel_matrix


# =====================================================
# Module Test
# =====================================================

if __name__ == "__main__":

    cfg = Config()

    user_positions = generate_user_positions(
        cfg
    )

    uav_position = np.asarray(
        cfg.start_position,
        dtype=float
    )

    channel_matrix = generate_los_channel_matrix(
        uav_position,
        user_positions,
        cfg
    )

    print("User positions:")
    print(user_positions)

    print("\nUAV position:")
    print(uav_position)

    print("\nChannel matrix shape:")
    print(channel_matrix.shape)

    print("\nChannel matrix:")
    print(channel_matrix)

    print("\nChannel matrix dtype:")
    print(channel_matrix.dtype)

    print("\nChannel matrix magnitude:")
    print(np.abs(channel_matrix))