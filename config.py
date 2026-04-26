"""
config.py — Central configuration for Smart Delivery Bot project.

All hyperparameters and environment settings are defined here for easy
experimentation. Modify these values to test different grid sizes,
reward structures, and training regimes.
"""

import os

# ─────────────────────────────────────────────────────────────────────
# Directory paths
# ─────────────────────────────────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(PROJECT_ROOT, "saved_models")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")

# Create directories if they don't exist
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────
# Environment settings
# ─────────────────────────────────────────────────────────────────────
GRID_SIZE = 10                  # NxN grid city
MAX_STEPS = 200                 # Maximum steps per episode (fuel limit)
OBSTACLE_DENSITY = 0.15         # Fraction of cells that are obstacles
TRAFFIC_DENSITY = 0.10          # Fraction of cells that are traffic zones

# Reward structure
REWARD_DESTINATION = 100.0      # Reaching the delivery destination
REWARD_STEP = -0.5              # Small penalty per step (encourages efficiency)
REWARD_TRAFFIC = -3.0           # Penalty for entering a traffic zone
REWARD_WALL_HIT = -2.0          # Penalty for hitting a wall / invalid move
REWARD_OUT_OF_FUEL = -50.0      # Penalty for running out of fuel
REWARD_CLOSER = 0.5             # Shaping: reward for moving closer to goal
REWARD_FARTHER = -0.5           # Shaping: penalty for moving away from goal

# ─────────────────────────────────────────────────────────────────────
# Q-Learning hyperparameters
# ─────────────────────────────────────────────────────────────────────
QL_LEARNING_RATE = 0.1
QL_DISCOUNT_FACTOR = 0.99
QL_EPSILON_START = 1.0
QL_EPSILON_END = 0.01
QL_EPSILON_DECAY = 0.9995
QL_NUM_EPISODES = 5000

# ─────────────────────────────────────────────────────────────────────
# DQN hyperparameters
# ─────────────────────────────────────────────────────────────────────
DQN_LEARNING_RATE = 1e-3
DQN_DISCOUNT_FACTOR = 0.99
DQN_EPSILON_START = 1.0
DQN_EPSILON_END = 0.01
DQN_EPSILON_DECAY = 0.998
DQN_NUM_EPISODES = 3000
DQN_BATCH_SIZE = 64
DQN_REPLAY_BUFFER_SIZE = 50000
DQN_TARGET_UPDATE_FREQ = 10     # Update target network every N episodes
DQN_HIDDEN_SIZE = 128           # Hidden layer size for Q-network
DQN_MIN_REPLAY_SIZE = 500       # Minimum experiences before training starts

# ─────────────────────────────────────────────────────────────────────
# Visualization
# ─────────────────────────────────────────────────────────────────────
PLOT_SMOOTHING_WINDOW = 50      # Rolling average window for reward plots
RENDER_DELAY = 0.15             # Seconds between frames in live rendering

# ─────────────────────────────────────────────────────────────────────
# Pygame live visualization
# ─────────────────────────────────────────────────────────────────────
PG_CELL_SIZE = 64               # Pixel size of each grid cell
PG_STATS_WIDTH = 340            # Width of the right-side stats panel
PG_FPS_TRAIN = 0                # 0 = uncapped speed during training
PG_FPS_DEMO = 8                 # Frame rate during demo episodes
PG_DEMO_EVERY = 50              # Run a live demo episode every N training episodes
PG_DEMO_FPS_FAST = 30           # FPS for periodic training demos (faster)

