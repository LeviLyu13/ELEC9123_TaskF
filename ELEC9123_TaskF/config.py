from dataclasses import dataclass

@dataclass
class Config:
    """
        Store all simulation parameters used in Design Task F.
    """

    # =====================================================
    # Environment Parameters
    # =====================================================

    # Simulation area boundaries (m)
    x_min = 0.0
    x_max = 100.0
    y_min = 0.0
    y_max = 100.0

    # Ground level and fixed UAV altitude (m)
    z_min = 0.0
    uav_height = 50.0

    # =====================================================
    # UAV Parameters
    # =====================================================

    # Initial and final UAV locations
    start_position = (0.0, 0.0, 50.0)
    end_position = (80.0, 80.0, 50.0)

    # Episode duration (steps)
    episode_length = 250

    # Simulation time interval (s)
    time_step = 1.0

    # UAV speed constraints (m/s)
    min_speed = 10.0
    max_speed = 30.0

    # =====================================================
    # Communication Parameters
    # =====================================================

    # Number of ground users (K)
    num_users = 2

    # Number of transmit antennas (Nt)
    num_antennas = 8

    # Total transmit power budget (W)
    transmit_power_w = 0.5

    # Receiver noise power (dB)
    noise_power_dbm = -100.0

    # Path-loss exponent
    path_loss_exponent = 2.5

    # Carrier frequency (Hz)
    carrier_frequency_hz = 2.4e9

    # Bandwidth
    bandwidth_hz = None

    # Beamforming method:
    # "mrt" or "random"
    beamforming_type = "mrt"
    #beamforming_type = "random"

    # =====================================================
    # Reinforcement Learning Parameters
    # =====================================================

    # Minimum / Maximum movement distance in one step (m)
    min_step_distance = min_speed * time_step
    max_step_distance = max_speed * time_step

    # =====================================================
    # Random Seed
    # =====================================================

    # Random seed for reproducibility
    random_seed = 9123

    # Random beamformer seed
    beamformer_seed = 2026

    # Random environment seed
    environment_seed = 716

# =====================================================
# Unit Conversion: dBm_to_Watt Conversion
# =====================================================

def dbm_to_watt(
    value_dbm: float
) -> float:
    """Convert power from dBm to Watt."""

    return float( 10 ** ((value_dbm - 30.0) / 10.0))

# =====================================================
# Module Test
# =====================================================

if __name__ == "__main__":
    cfg = Config()

    print(cfg.num_users)  # 2
    print(cfg.max_speed)  # 30.0
    print(cfg.start_position)  # (0.0, 0.0, 50.0)
