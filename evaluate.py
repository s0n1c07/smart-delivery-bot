"""
evaluate.py — Evaluate trained agents and visualize their behavior.

Loads saved models and runs evaluation episodes to demonstrate the
trained agent's performance on the Grid City environment.

Usage:
    python evaluate.py                 # Evaluate both agents
    python evaluate.py --agent ql      # Evaluate Q-Learning only
    python evaluate.py --agent dqn     # Evaluate DQN only
    python evaluate.py --episodes 20   # Run 20 evaluation episodes
"""

import argparse
import numpy as np
import os
import sys

# Force UTF-8 output on Windows
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

import config
from env.grid_city_env import GridCityEnv
from agents.q_learning_agent import QLearningAgent
from agents.dqn_agent import DQNAgent
from utils.visualization import render_episode, render_grid_snapshot


def evaluate_agent(
    agent,
    agent_type: str,
    num_episodes: int = 10,
) -> dict:
    """
    Evaluate a trained agent over multiple episodes.

    Args:
        agent        : trained Q-Learning or DQN agent.
        agent_type   : "ql" or "dqn".
        num_episodes : number of evaluation episodes.

    Returns:
        Dict with avg_reward, avg_steps, success_rate.
    """
    env = GridCityEnv()
    rewards = []
    steps = []
    successes = []

    label = "Q-Learning" if agent_type == "ql" else "DQN"
    print(f"\n--- Evaluating {label} ({num_episodes} episodes) ---")

    for ep in range(1, num_episodes + 1):
        obs, info = env.reset(seed=ep * 42)
        total_reward = 0.0
        done = False

        while not done:
            if agent_type == "ql":
                state = env.get_state_tuple()
                action = agent.select_action(state)
            else:
                action = agent.select_action(obs)

            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            done = terminated or truncated

        reached_goal = info.get("reached_goal", False)
        rewards.append(total_reward)
        steps.append(info["steps"])
        successes.append(reached_goal)

        status = "[OK]" if reached_goal else "[X]"
        print(f"  Episode {ep:3d}: {status}  Steps={info['steps']:3d}  Reward={total_reward:7.1f}")

    avg_reward = np.mean(rewards)
    avg_steps = np.mean(steps)
    success_rate = np.mean(successes) * 100

    print(f"\n  [{label}] Summary:")
    print(f"    Avg Reward    : {avg_reward:.2f}")
    print(f"    Avg Steps     : {avg_steps:.1f}")
    print(f"    Success Rate  : {success_rate:.1f}%")

    # Render one best episode snapshot
    best_idx = int(np.argmax(rewards))
    save_path = os.path.join(config.RESULTS_DIR, f"{agent_type}_eval_best.png")
    render_episode(
        env, agent, agent_type=agent_type, save_path=save_path
    )

    return {
        "avg_reward": avg_reward,
        "avg_steps": avg_steps,
        "success_rate": success_rate,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate trained Delivery Bot agents.")
    parser.add_argument(
        "--agent",
        type=str,
        choices=["ql", "dqn", "both"],
        default="both",
        help="Which agent to evaluate.",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=10,
        help="Number of evaluation episodes.",
    )
    args = parser.parse_args()

    print("+" + "=" * 58 + "+")
    print("|     Smart Delivery Bot -- Evaluation                     |")
    print("+" + "=" * 58 + "+")

    results = {}

    if args.agent in ("ql", "both"):
        ql_model_path = os.path.join(config.MODELS_DIR, "q_learning_agent.pkl")
        if os.path.exists(ql_model_path):
            agent = QLearningAgent()
            agent.load(ql_model_path)
            agent.epsilon = 0.0  # Fully greedy
            results["ql"] = evaluate_agent(agent, "ql", args.episodes)
        else:
            print(f"\n[WARN] Q-Learning model not found at {ql_model_path}")
            print("       Run `python train.py --agent ql` first.")

    if args.agent in ("dqn", "both"):
        dqn_model_path = os.path.join(config.MODELS_DIR, "dqn_agent.pth")
        if os.path.exists(dqn_model_path):
            env = GridCityEnv()
            obs_dim = env.observation_space.shape[0]
            agent = DQNAgent(obs_dim=obs_dim)
            agent.load(dqn_model_path)
            agent.epsilon = 0.0  # Fully greedy
            results["dqn"] = evaluate_agent(agent, "dqn", args.episodes)
        else:
            print(f"\n[WARN] DQN model not found at {dqn_model_path}")
            print("       Run `python train.py --agent dqn` first.")

    if len(results) == 2:
        print("\n" + "=" * 50)
        print("  Comparison Summary")
        print("=" * 50)
        print(f"  {'Metric':<20} {'Q-Learning':>12} {'DQN':>12}")
        print(f"  {'-'*44}")
        print(f"  {'Avg Reward':<20} {results['ql']['avg_reward']:>12.2f} {results['dqn']['avg_reward']:>12.2f}")
        print(f"  {'Avg Steps':<20} {results['ql']['avg_steps']:>12.1f} {results['dqn']['avg_steps']:>12.1f}")
        print(f"  {'Success Rate (%)':<20} {results['ql']['success_rate']:>12.1f} {results['dqn']['success_rate']:>12.1f}")


if __name__ == "__main__":
    main()
