import numpy as np

from config import (
    Config,
    dbm_to_watt
)

from channel_model import (generate_user_positions,generate_los_channel_matrix)

# =====================================================
# MRT Beamformer Generation
# =====================================================

def generate_mrt_beamformers(
    channel_matrix: np.ndarray
) -> np.ndarray:
    """Generate normalized MRT beamforming vectors for all users."""

    channel_matrix = np.asarray(channel_matrix,dtype=complex)

    beamformers = np.conjugate(channel_matrix)

    beamformer_norms = np.linalg.norm(beamformers,axis=1,keepdims=True)

    beamformer_norms = np.maximum(beamformer_norms,1e-12)

    beamformers = ( beamformers / beamformer_norms )

    return beamformers

# =====================================================
# Random Beamformer Generation
# =====================================================

def generate_random_beamformers(
    num_users: int,
    num_antennas: int,
    beamformer_seed: int | None = None
) -> np.ndarray:
    """Generate normalized random complex beamforming vectors."""

    rng = np.random.default_rng(beamformer_seed)

    real_part = rng.standard_normal(
        (num_users, num_antennas)
    )

    imaginary_part = rng.standard_normal(
        (num_users, num_antennas)
    )

    beamformers = ( real_part + 1j * imaginary_part )

    beamformer_norms = np.linalg.norm(beamformers,axis=1,keepdims=True)

    beamformer_norms = np.maximum(beamformer_norms,1e-12)

    beamformers = ( beamformers / beamformer_norms)

    return beamformers

# =====================================================
# SINR and Data-Rate Calculation
# =====================================================

def calculate_sinr_and_rate(
    channel_matrix: np.ndarray,
    beamformers: np.ndarray,
    transmit_power_w: float,
    noise_power_w: float,
    bandwidth_hz = None
) -> tuple[np.ndarray, np.ndarray]:
    """Calculate the SINR and achievable rate for every user."""

    channel_matrix = np.asarray(
        channel_matrix,
        dtype=complex
    )

    beamformers = np.asarray(
        beamformers,
        dtype=complex
    )

    num_users = channel_matrix.shape[0]

    if beamformers.shape != channel_matrix.shape:
        raise ValueError("channel_matrix and beamformers must have the same shape.")

    if transmit_power_w < 0:
        raise ValueError("transmit_power_w must be non-negative.")

    if noise_power_w <= 0:
        raise ValueError("noise_power_w must be positive.")

    power_per_user = ( transmit_power_w / num_users )

    sinr = np.zeros(
        num_users,
        dtype=float
    )

    rates = np.zeros(
        num_users,
        dtype=float
    )

    for user_index in range(num_users):

        user_channel = channel_matrix[user_index, :]

        desired_beamformer = beamformers[user_index, :]

        desired_amplitude = np.dot(
            user_channel,
            desired_beamformer
        )

        desired_power = (power_per_user * np.abs(desired_amplitude) ** 2)

        """initialize interference power"""
        interference_power = 0.0

        for interfering_user_index in range(num_users):

            """skip the current user's own beam"""
            if interfering_user_index == user_index:
                continue

            interfering_beamformer = beamformers[interfering_user_index,:]

            interference_amplitude = np.dot(
                user_channel,
                interfering_beamformer
            )

            interference_power += (
                power_per_user
                *
                np.abs(interference_amplitude) ** 2
            )

        sinr[user_index] = (
            desired_power
            /
            (
                interference_power
                +
                noise_power_w
            )
        )

        spectral_efficiency = np.log2(
            1.0 + sinr[user_index]
        )

        if bandwidth_hz is None:
            rates[user_index] = spectral_efficiency
        else:
            rates[user_index] = (
                    bandwidth_hz
                    * spectral_efficiency
            )

    return sinr, rates


# =====================================================
# Sum-Rate Calculation
# =====================================================

def calculate_sum_rate(
    rates: np.ndarray
) -> float:
    """Calculate the total achievable sum rate."""

    rates = np.asarray(
        rates,
        dtype=float
    )

    sum_rate = np.sum(
        rates
    )

    return float(sum_rate)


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

    mrt_beamformers = generate_mrt_beamformers(
        channel_matrix
    )

    random_beamformers = generate_random_beamformers(
        cfg.num_users,
        cfg.num_antennas,
        cfg.random_seed
    )

    noise_power_w = dbm_to_watt(
        cfg.noise_power_dbm
    )

    mrt_sinr, mrt_rates = calculate_sinr_and_rate(
        channel_matrix,
        mrt_beamformers,
        cfg.transmit_power_w,
        noise_power_w,
        cfg.bandwidth_hz
    )

    random_sinr, random_rates = calculate_sinr_and_rate(
        channel_matrix,
        random_beamformers,
        cfg.transmit_power_w,
        noise_power_w,
        cfg.bandwidth_hz
    )

    mrt_sum_rate = calculate_sum_rate(
        mrt_rates
    )

    random_sum_rate = calculate_sum_rate(
        random_rates
    )

    print("Channel matrix shape:")
    print(channel_matrix.shape)

    print("\nMRT beamformer shape:")
    print(mrt_beamformers.shape)

    print("\nMRT beamformer norms:")
    print(
        np.linalg.norm(
            mrt_beamformers,
            axis=1
        )
    )

    print("\nMRT SINR:")
    print(mrt_sinr)

    print("\nMRT user rates (bit/s/Hz):")
    print(mrt_rates)

    print("\nMRT sum rate (bit/s/Hz):")
    print(mrt_sum_rate)

    print("\nRandom SINR:")
    print(random_sinr)

    print("\nRandom user rates (bit/s/Hz):")
    print(random_rates)

    print("\nRandom sum rate (bit/s/Hz):")
    print(random_sum_rate)