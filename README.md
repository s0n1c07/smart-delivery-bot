# Smart Delivery Bot in a Dynamic Grid City

A reinforcement learning project where an autonomous delivery bot learns to navigate optimal routes in a configurable 2D grid city. The bot must dodge obstacles, avoid traffic zones, and manage fuel — learning from scratch via **Q-Learning** and **Deep Q-Network (DQN)**.

<p align="center">
  <img src="results/training_dashboard.png" width="700" alt="Training Dashboard">
</p>

---

## Project Structure

```
smart-delivery-bot/
├── config.py                   # Central configuration (hyperparams, rewards, paths)
├── train.py                    # Headless training pipeline (Q-Learning + DQN)
├── live_train.py               # Live Pygame training with real-time visualization
├── evaluate.py                 # Model evaluation and comparison
├── visualize.py                # Standalone visualization tool (Matplotlib)
├── requirements.txt            # Python dependencies
├── README.md                   # Project documentation
├── .gitignore
│
├── env/
│   ├── __init__.py
│   └── grid_city_env.py        # Custom Gymnasium environment
│
├── agents/
│   ├── __init__.py
│   ├── q_learning_agent.py     # Tabular Q-Learning agent
│   └── dqn_agent.py            # Deep Q-Network agent (PyTorch)
│
├── utils/
│   ├── __init__.py
│   ├── replay_buffer.py        # Experience replay buffer for DQN
│   ├── visualization.py        # Matplotlib plotting and rendering
│   └── pygame_renderer.py      # Real-time Pygame renderer with stats panel
│
├── saved_models/               # Trained model checkpoints
│   ├── q_learning_agent.pkl    # Q-table (pickle)
│   └── dqn_agent.pth           # DQN network weights (PyTorch)
│
└── results/                    # Generated plots and visualizations
    ├── training_dashboard.png
    ├── q_learning_training_rewards.png
    ├── dqn_training_rewards.png
    ├── ql_vs_dqn_comparison.png
    ├── grid_layout.png
    ├── ql_episode_trajectory.png
    └── dqn_episode_trajectory.png
```

---

## Algorithms

### Q-Learning (Tabular)
- Classic temporal-difference control algorithm
- Epsilon-greedy exploration with exponential decay
- Q-table stored as a dictionary for sparse state spaces
- **Achieved 78% success rate** over 5,000 episodes

### Deep Q-Network (DQN)
- Two-layer fully connected neural network (PyTorch)
- **Experience Replay** — uniform random sampling from a circular buffer
- **Target Network** — periodic hard updates for training stability
- **Huber Loss** — smooth L1 loss for robustness to outliers
- **Gradient Clipping** — prevents exploding gradients

---

## Environment Details

| Feature           | Description                                      |
|-------------------|--------------------------------------------------|
| **Grid Size**     | Configurable (default 10x10)                     |
| **Cell Types**    | Road, Obstacle, Traffic Zone, Start, Goal        |
| **Actions**       | Up, Down, Left, Right (4 discrete)               |
| **Observations**  | Flattened grid + normalized agent/goal positions  |
| **Fuel Limit**    | Max 200 steps per episode                        |
| **Pathfinding**   | BFS validation ensures solvable maps             |

<p align="center">
  <img src="results/grid_layout.png" width="400" alt="Grid City Layout">
</p>

### Reward Structure

| Event                      | Reward  |
|----------------------------|---------|
| Reach destination          | +100.0  |
| Each step                  | -0.5    |
| Enter traffic zone         | -3.0    |
| Hit wall / obstacle        | -2.0    |
| Move closer to goal        | +0.5    |
| Move away from goal        | -0.5    |
| Run out of fuel            | -50.0   |

---

## Training Results (Full Run)

| Metric                  | Q-Learning (5,000 eps) | DQN (3,000 eps) |
|-------------------------|------------------------|-----------------|
| **Avg Reward (last 100)** | -61.9                 | -423.3          |
| **Success Rate**         | 78%                    | ~0%             |
| **Training Time**        | ~20 min                | ~65 min (CPU)   |

> **Note:** Q-Learning excels on this task because the tabular approach perfectly memorizes (state, action) values for the discrete grid. DQN, with its function approximation, struggles with the randomly re-generated grids each episode — a known challenge for vanilla DQN without more advanced techniques (Double DQN, Dueling, Prioritized Replay).

<p align="center">
  <img src="results/ql_vs_dqn_comparison.png" width="700" alt="Q-Learning vs DQN Comparison">
</p>

---

## Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/YOUR_USERNAME/smart-delivery-bot.git
cd smart-delivery-bot
pip install -r requirements.txt
```

### 2. Train (Headless)

```bash
python train.py                   # Train both agents
python train.py --agent ql        # Q-Learning only
python train.py --agent dqn       # DQN only
python train.py --episodes 2000   # Custom episode count
```

### 3. Train with Live Pygame Visualization

```bash
python live_train.py              # Train both with live grid + stats window
python live_train.py --agent ql   # Q-Learning only with live viz
python live_train.py --demo       # Watch a trained agent navigate (no training)
```

The Pygame window shows:
- Real-time grid with agent movement during periodic demo episodes
- Live stats panel (episode, reward, epsilon, success rate)
- Embedded reward graph
- Progress bar

### 4. Evaluate

```bash
python evaluate.py                # Evaluate both trained agents
python evaluate.py --agent dqn --episodes 50
```

### 5. Visualize

```bash
python visualize.py               # Render grid + agent trajectories
python visualize.py --grid-only   # Just the environment layout
```

---

## Configuration

All hyperparameters are centralized in [`config.py`](config.py):

```python
# Environment
GRID_SIZE = 10
MAX_STEPS = 200
OBSTACLE_DENSITY = 0.15
TRAFFIC_DENSITY = 0.10

# Q-Learning
QL_LEARNING_RATE = 0.1
QL_NUM_EPISODES = 5000

# DQN
DQN_LEARNING_RATE = 1e-3
DQN_NUM_EPISODES = 3000
DQN_BATCH_SIZE = 64
DQN_TARGET_UPDATE_FREQ = 10
```

---

## Tech Stack

| Tool          | Purpose                                  |
|---------------|------------------------------------------|
| **Python 3.8+** | Core language                          |
| **Gymnasium**    | Custom environment with full API       |
| **PyTorch**      | DQN neural network                     |
| **NumPy**        | Numerical operations                   |
| **Matplotlib**   | Training plots and grid snapshots      |
| **Pygame**       | Real-time live visualization           |
| **tqdm**         | Training progress bars                 |

---

## Author

Built as a portfolio project demonstrating reinforcement learning fundamentals — from tabular methods to deep RL — in a practical delivery optimization scenario.
