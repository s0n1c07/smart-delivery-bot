"""
visualize.py — Standalone visualization entry point.

Generates grid snapshots, agent trail visualizations, and training
plots from saved models without retraining.

Usage:
    python visualize.py                    # Render both agents
    python visualize.py --agent ql         # Render Q-Learning only
    python visualize.py --agent dqn        # Render DQN only
    python visualize.py --grid-only        # Just render an empty grid
"""

import argparse
import os
import sys
import numpy as np

# Force UTF-8 output on Windows
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

import config
from env.grid_city_env import GridCityEnv
from agents.q_learning_agent import QLearningAgent
from agents.dqn_agent import DQNAgent
from utils.visualization import render_episode, render_grid_snapshot


def render_empty_grid() -> str:
    """Generate a snapshot of the grid without the agent's trajectory."""
    env = GridCityEnv()
    obs, info = env.reset(seed=42)
    grid = env.get_grid_copy()
    path = render_grid_snapshot(
        grid,
        env.agent_pos,
        title="Grid City — Environment Layout",
        save_path=os.path.join(config.RESULTS_DIR, "grid_layout.png"),
    )
    print(f"[Viz] Grid layout saved → {path}")
    return path


def render_trained_agent(agent_type: str) -> None:
    """Load a trained agent and render an evaluation episode."""
    env = GridCityEnv()

    if agent_type == "ql":
        model_path = os.path.join(config.MODELS_DIR, "q_learning_agent.pkl")
        if not os.path.exists(model_path):
            print(f"[WARN] No Q-Learning model found at {model_path}. Train first.")
            return
        agent = QLearningAgent()
        agent.load(model_path)
        agent.epsilon = 0.0
    else:
        model_path = os.path.join(config.MODELS_DIR, "dqn_agent.pth")
        if not os.path.exists(model_path):
            print(f"[WARN] No DQN model found at {model_path}. Train first.")
            return
        obs_dim = env.observation_space.shape[0]
        agent = DQNAgent(obs_dim=obs_dim)
        agent.load(model_path)
        agent.epsilon = 0.0

    save_path = os.path.join(config.RESULTS_DIR, f"{agent_type}_trajectory.png")
    img_path, reward, steps, success = render_episode(
        env, agent, agent_type=agent_type, save_path=save_path
    )

    status = "Delivered!" if success else "Failed"
    print(f"[Viz] {agent_type.upper()} trajectory: {status} | Steps: {steps} | Reward: {reward:.1f}")
    print(f"      Saved → {img_path}")


def main():
    parser = argparse.ArgumentParser(description="Visualize the Grid City and trained agents.")
    parser.add_argument(
        "--agent",
        type=str,
        choices=["ql", "dqn", "both"],
        default="both",
        help="Which agent to visualize.",
    )
    parser.add_argument(
        "--grid-only",
        action="store_true",
        help="Only render the grid layout (no agent trajectory).",
    )
    args = parser.parse_args()

    print("+" + "=" * 58 + "+")
    print("|     Smart Delivery Bot -- Visualization                  |")
    print("+" + "=" * 58 + "+")

    # Always render the grid layout
    render_empty_grid()

    if not args.grid_only:
        if args.agent in ("ql", "both"):
            render_trained_agent("ql")
        if args.agent in ("dqn", "both"):
            render_trained_agent("dqn")

    print(f"\n  All visualizations saved to: {config.RESULTS_DIR}")


if __name__ == "__main__":
    main()
