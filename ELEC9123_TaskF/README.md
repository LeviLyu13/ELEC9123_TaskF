# ELEC9123 Design Task F  
## UAV Trajectory Optimization and Multi-User Beamforming

This project investigates UAV trajectory optimization and beamforming for a multi-user wireless communication system.

A UAV equipped with a uniform linear antenna array serves two ground users.
The project compares deterministic and PPO-optimized UAV trajectories under Maximum Ratio Transmission (MRT) and random beamforming.

----------------------------------------------------------------------

## 1. Main Objectives

The project performs the following tasks:

1. Model the UAV-to-ground-user Line-of-Sight channel.
2. Implement MRT and random beamforming.
3. Construct a deterministic UAV trajectory.
4. Train a PPO agent to optimize the UAV trajectory.
5. Evaluate four trajectory and beamforming benchmark cases.
6. Generate 16 user-position realizations for trajectory visualization.
7. Produce Plot 1 to Plot 11 for result analysis.

----------------------------------------------------------------------

## 2. Project Structure

```text
ELEC9123_TaskF/
│
├── main.py
├── requirements.txt
├── README.md
├── config.py
├── environment.py
├── channel_model.py
├── beamforming.py
├── trajectory.py
├── train_ppo.py
├── evaluate_ppo.py
├── evaluate_path_loss.py
├── evaluate_power_budget.py
├── visualization.py
├── utils.py
│
├── models/
│   ├── uav_ppo.zip
│   └── vec_normalize.pkl
│
├── logs/
│   ├── ppo_training.monitor.csv
│   └── tensorboard/
│
├── results/
│   ├── received_power_distance.csv
│   ├── received_power_transmit.csv
│   ├── ppo_evaluation.csv
│   ├── ppo_evaluation_summary.json
│   ├── ppo_actions.npy
│   ├── ppo_trajectory.npy
│   ├── user_positions.npy
│   ├── deterministic_actions.npy
│   ├── deterministic_trajectory.npy
│   ├── deterministic_trajectories.npy
│   ├── deterministic_user_positions.npy
│   ├── optimized_trajectory.npy
│   ├── optimized_trajectories.npy
│   ├── optimized_user_positions.npy
│   ├── deterministic_mrt.csv
│   ├── deterministic_random.csv
│   ├── optimized_mrt.csv
│   └── optimized_random.csv
│
├── figures/
│   ├── plot1.png
│   ├── plot2.png
│   ├── ...
│   └── plot11.png
│
└── report/
