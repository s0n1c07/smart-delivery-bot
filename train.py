"""
train.py — Main training script for Smart Delivery Bot.

Trains both Q-Learning and DQN agents on the Grid City environment,
saves models, and generates performance visualizations.

Usage:
    python train.py                  # Train both agents
    python train.py --agent ql       # Train Q-Learning only
    python train.py --agent dqn      # Train DQN only
    python train.py --episodes 2000  # Override episode count
"""

import argparse
import time
import sys
import os
import numpy as np
from tqdm import tqdm

# Force UTF-8 output on Windows
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

import config
from env.grid_city_env import GridCityEnv
from agents.q_learning_agent import QLearningAgent
from agents.dqn_agent import DQNAgent
from utils.visualization import (
    plot_rewards,
    plot_comparison,
    plot_metrics_dashboard,
    render_episode,
)


def train_q_learning(num_episodes: int = config.QL_NUM_EPISODES) -> dict:
    """
    Train the Q-Learning agent.

    Returns:
        Dictionary with reward history, step counts, and success flags.
    """
    print("\n" + "=" * 60)
    print("  Training Q-Learning Agent")
    print("=" * 60)

    env = GridCityEnv()
    agent = QLearningAgent()

    rewards_history = []
    steps_history = []
    success_history = []

    pbar = tqdm(range(1, num_episodes + 1), desc="Q-Learning", ncols=90)

    for episode in pbar:
        obs, info = env.reset()
        state = env.get_state_tuple()
        total_reward = 0.0
        done = False

        while not done:
            action = agent.select_action(state)
            obs, reward, terminated, truncated, info = env.step(action)
            next_state = env.get_state_tuple()
            done = terminated or truncated

            agent.update(state, action, reward, next_state, done)
            state = next_state
            total_reward += reward

        agent.decay_epsilon()
        rewards_history.append(total_reward)
        steps_history.append(info["steps"])
        success_history.append(info.get("reached_goal", False))

        # Progress bar update
        if episode % 100 == 0:
            avg_reward = np.mean(rewards_history[-100:])
            avg_sr = np.mean(success_history[-100:]) * 100
            pbar.set_postfix(
                {"avg_R": f"{avg_reward:.1f}", "SR%": f"{avg_sr:.0f}", "eps": f"{agent.epsilon:.3f}"}
            )

    # Save model
    agent.save()

    # Plot rewards
    plot_rewards(rewards_history, title="Q-Learning Training Rewards")

    # Render a demo episode
    agent.epsilon = 0.0  # Greedy for evaluation
    render_episode(env, agent, agent_type="ql")

    print(f"\n[Q-Learning] Training complete!")
    print(f"  Final avg reward (last 100): {np.mean(rewards_history[-100:]):.2f}")
    print(f"  Final success rate (last 100): {np.mean(success_history[-100:])*100:.1f}%")
    print(f"  Q-table entries: {agent.get_q_table_size()}")

    return {
        "rewards": rewards_history,
        "steps": steps_history,
        "success": success_history,
    }


def train_dqn(num_episodes: int = config.DQN_NUM_EPISODES) -> dict:
    """
    Train the DQN agent.

    Returns:
        Dictionary with reward history, step counts, and success flags.
    """
    print("\n" + "=" * 60)
    print("  Training DQN Agent")
    print("=" * 60)

    env = GridCityEnv()
    obs_dim = env.observation_space.shape[0]
    agent = DQNAgent(obs_dim=obs_dim)

    rewards_history = []
    steps_history = []
    success_history = []
    losses = []

    pbar = tqdm(range(1, num_episodes + 1), desc="DQN", ncols=90)

    for episode in pbar:
        obs, info = env.reset()
        total_reward = 0.0
        episode_loss = []
        done = False

        while not done:
            action = agent.select_action(obs)
            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            agent.store_transition(obs, action, reward, next_obs, done)
            loss = agent.train_step()
            if loss is not None:
                episode_loss.append(loss)

            obs = next_obs
            total_reward += reward

        agent.decay_epsilon()

        # Update target network periodically
        if episode % config.DQN_TARGET_UPDATE_FREQ == 0:
            agent.update_target_network()

        rewards_history.append(total_reward)
        steps_history.append(info["steps"])
        success_history.append(info.get("reached_goal", False))
        if episode_loss:
            losses.append(np.mean(episode_loss))

        # Progress bar update
        if episode % 100 == 0:
            avg_reward = np.mean(rewards_history[-100:])
            avg_sr = np.mean(success_history[-100:]) * 100
            pbar.set_postfix(
                {"avg_R": f"{avg_reward:.1f}", "SR%": f"{avg_sr:.0f}", "eps": f"{agent.epsilon:.3f}"}
            )

    # Save model
    agent.save()

    # Plot rewards
    plot_rewards(rewards_history, title="DQN Training Rewards")

    # Render a demo episode
    agent.epsilon = 0.0  # Greedy for evaluation
    render_episode(env, agent, agent_type="dqn")

    print(f"\n[DQN] Training complete!")
    print(f"  Final avg reward (last 100): {np.mean(rewards_history[-100:]):.2f}")
    print(f"  Final success rate (last 100): {np.mean(success_history[-100:])*100:.1f}%")
    print(f"  Replay buffer size: {len(agent.replay_buffer)}")

    return {
        "rewards": rewards_history,
        "steps": steps_history,
        "success": success_history,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Train Smart Delivery Bot agents in the Grid City.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python train.py                  # Train Q-Learning + DQN
  python train.py --agent ql       # Train Q-Learning only
  python train.py --agent dqn      # Train DQN only
  python train.py --episodes 1000  # Custom episode count
        """,
    )
    parser.add_argument(
        "--agent",
        type=str,
        choices=["ql", "dqn", "both"],
        default="both",
        help="Which agent to train (default: both).",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=None,
        help="Override number of training episodes.",
    )
    args = parser.parse_args()

    print("+" + "=" * 58 + "+")
    print("|     Smart Delivery Bot in a Dynamic Grid City           |")
    print("|     Reinforcement Learning Training Pipeline            |")
    print("+" + "=" * 58 + "+")
    print(f"  Grid size     : {config.GRID_SIZE}x{config.GRID_SIZE}")
    print(f"  Max steps     : {config.MAX_STEPS}")
    print(f"  Obstacles     : {config.OBSTACLE_DENSITY*100:.0f}%")
    print(f"  Traffic zones : {config.TRAFFIC_DENSITY*100:.0f}%")
    print(f"  Results dir   : {config.RESULTS_DIR}")
    print(f"  Models dir    : {config.MODELS_DIR}")

    start_time = time.time()
    ql_results = None
    dqn_results = None

    # --- Train Q-Learning ---
    if args.agent in ("ql", "both"):
        ql_episodes = args.episodes if args.episodes else config.QL_NUM_EPISODES
        ql_results = train_q_learning(ql_episodes)

    # --- Train DQN ---
    if args.agent in ("dqn", "both"):
        dqn_episodes = args.episodes if args.episodes else config.DQN_NUM_EPISODES
        dqn_results = train_dqn(dqn_episodes)

    # --- Comparison plots (if both trained) ---
    if ql_results and dqn_results:
        plot_comparison(ql_results["rewards"], dqn_results["rewards"])
        plot_metrics_dashboard(
            ql_results["rewards"],
            dqn_results["rewards"],
            ql_results["steps"],
            dqn_results["steps"],
            ql_results["success"],
            dqn_results["success"],
        )

    elapsed = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"  All training complete in {elapsed:.1f}s")
    print(f"  Check {config.RESULTS_DIR} for plots and visualizations.")
    print(f"  Check {config.MODELS_DIR} for saved models.")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
