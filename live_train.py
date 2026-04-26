"""
live_train.py — Train agents with real-time Pygame visualization.

Opens a Pygame window that shows the grid city, agent movement (during
periodic demo episodes), and live training stats including a reward graph.

Training happens at full speed. Every PG_DEMO_EVERY episodes, the agent
runs a *visible* demo episode at a slower frame rate so you can watch it
navigate the grid. After all training is done, a final slow demo plays.

Usage:
    python live_train.py                    # Train both agents with live viz
    python live_train.py --agent ql         # Train Q-Learning only
    python live_train.py --agent dqn        # Train DQN only
    python live_train.py --demo             # Just watch a trained agent (no training)
    python live_train.py --episodes 2000    # Override episode count
"""

import argparse
import sys
import os
import time
import numpy as np

# Force UTF-8 output on Windows
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

import config
from env.grid_city_env import GridCityEnv
from agents.q_learning_agent import QLearningAgent
from agents.dqn_agent import DQNAgent
from utils.pygame_renderer import PygameRenderer
from utils.visualization import (
    plot_rewards,
    plot_comparison,
    plot_metrics_dashboard,
)


# ═══════════════════════════════════════════════════════════════════
# Live demo episode — visible agent movement
# ═══════════════════════════════════════════════════════════════════
def run_demo_episode(
    env: GridCityEnv,
    agent,
    agent_type: str,
    renderer: PygameRenderer,
    stats: dict,
    fps: int = config.PG_FPS_DEMO,
) -> tuple:
    """
    Run a single episode with live Pygame rendering (slow, visible).

    Returns:
        (total_reward, steps, reached_goal)
    """
    obs, info = env.reset()
    grid = env.get_grid_copy()
    trail = [env.agent_pos]
    total_reward = 0.0
    reached_goal = False

    # Set epsilon to 0 temporarily for demo (greedy policy)
    old_epsilon = getattr(agent, "epsilon", 0)
    agent.epsilon = 0.0

    for step in range(config.MAX_STEPS):
        if not renderer.running:
            break

        if agent_type == "ql":
            state = env.get_state_tuple()
            action = agent.select_action(state)
        else:
            action = agent.select_action(obs)

        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        trail.append(env.agent_pos)

        # Update demo stats
        demo_stats = {**stats}
        demo_stats["phase"] = "Demo"
        demo_stats["reward"] = total_reward
        demo_stats["steps"] = step + 1
        demo_stats["reached_goal"] = terminated

        if not renderer.render_frame(grid, env.agent_pos, demo_stats, trail=trail, fps=fps):
            break

        if terminated:
            reached_goal = True
            # Pause briefly on success so user can see
            import pygame
            pygame.time.wait(800)
            break
        if truncated:
            import pygame
            pygame.time.wait(400)
            break

    # Restore epsilon
    agent.epsilon = old_epsilon

    return total_reward, len(trail) - 1, reached_goal


# ═══════════════════════════════════════════════════════════════════
# Live training — Q-Learning
# ═══════════════════════════════════════════════════════════════════
def live_train_q_learning(
    num_episodes: int,
    renderer: PygameRenderer,
) -> dict:
    """
    Train Q-Learning with periodic live demo episodes in Pygame.
    """
    print("\n  [Q-Learning] Starting live training...")
    env = GridCityEnv()
    agent = QLearningAgent()

    rewards_history = []
    steps_history = []
    success_history = []
    best_reward = -float("inf")

    for episode in range(1, num_episodes + 1):
        if not renderer.running:
            print("  [Q-Learning] Window closed — stopping early.")
            break

        # --- Normal training episode (fast, no per-step rendering) ---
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
        reached = info.get("reached_goal", False)
        success_history.append(reached)
        best_reward = max(best_reward, total_reward)
        renderer.add_reward(total_reward)

        # Compute running stats
        recent = min(100, len(rewards_history))
        avg_reward = np.mean(rewards_history[-recent:])
        sr = np.mean(success_history[-recent:]) * 100

        stats = {
            "phase": "Training",
            "agent_type": "Q-Learning",
            "episode": episode,
            "total_episodes": num_episodes,
            "reward": total_reward,
            "avg_reward": avg_reward,
            "best_reward": best_reward,
            "steps": info["steps"],
            "epsilon": agent.epsilon,
            "success_rate": sr,
        }

        # Update the Pygame window every episode (just stats, no agent movement)
        grid = env.get_grid_copy()
        if not renderer.render_frame(grid, env.agent_pos, stats, fps=0):
            break

        # Print progress periodically
        if episode % 500 == 0:
            print(f"    Episode {episode}/{num_episodes}  |  Avg R: {avg_reward:.1f}  |  SR: {sr:.0f}%  |  eps: {agent.epsilon:.4f}")

        # --- Periodic demo episode (slow, visible) ---
        if episode % config.PG_DEMO_EVERY == 0 and renderer.running:
            demo_reward, demo_steps, demo_success = run_demo_episode(
                env, agent, "ql", renderer, stats, fps=config.PG_DEMO_FPS_FAST,
            )
            status = "Delivered!" if demo_success else "Failed"
            print(f"    [Demo @{episode}] {status}  Steps: {demo_steps}  Reward: {demo_reward:.1f}")

    # Save model
    agent.save()
    plot_rewards(rewards_history, title="Q-Learning Training Rewards")

    # Final slow demo
    if renderer.running:
        print("\n  [Q-Learning] Final demo episode...")
        agent.epsilon = 0.0
        stats["phase"] = "Final Demo"
        run_demo_episode(env, agent, "ql", renderer, stats, fps=config.PG_FPS_DEMO)

    print(f"  [Q-Learning] Done! Avg R (last 100): {np.mean(rewards_history[-100:]):.1f}  |  SR: {np.mean(success_history[-100:])*100:.0f}%")

    return {
        "rewards": rewards_history,
        "steps": steps_history,
        "success": success_history,
    }


# ═══════════════════════════════════════════════════════════════════
# Live training — DQN
# ═══════════════════════════════════════════════════════════════════
def live_train_dqn(
    num_episodes: int,
    renderer: PygameRenderer,
) -> dict:
    """
    Train DQN with periodic live demo episodes in Pygame.
    """
    print("\n  [DQN] Starting live training...")
    env = GridCityEnv()
    obs_dim = env.observation_space.shape[0]
    agent = DQNAgent(obs_dim=obs_dim)

    rewards_history = []
    steps_history = []
    success_history = []
    best_reward = -float("inf")

    # Reset mini-graph for DQN phase
    renderer.reward_history.clear()
    renderer.reward_avg.clear()

    for episode in range(1, num_episodes + 1):
        if not renderer.running:
            print("  [DQN] Window closed — stopping early.")
            break

        # --- Normal training episode (fast) ---
        obs, info = env.reset()
        total_reward = 0.0
        done = False

        while not done:
            action = agent.select_action(obs)
            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            agent.store_transition(obs, action, reward, next_obs, done)
            agent.train_step()
            obs = next_obs
            total_reward += reward

        agent.decay_epsilon()

        if episode % config.DQN_TARGET_UPDATE_FREQ == 0:
            agent.update_target_network()

        rewards_history.append(total_reward)
        steps_history.append(info["steps"])
        reached = info.get("reached_goal", False)
        success_history.append(reached)
        best_reward = max(best_reward, total_reward)
        renderer.add_reward(total_reward)

        recent = min(100, len(rewards_history))
        avg_reward = np.mean(rewards_history[-recent:])
        sr = np.mean(success_history[-recent:]) * 100

        stats = {
            "phase": "Training",
            "agent_type": "DQN",
            "episode": episode,
            "total_episodes": num_episodes,
            "reward": total_reward,
            "avg_reward": avg_reward,
            "best_reward": best_reward,
            "steps": info["steps"],
            "epsilon": agent.epsilon,
            "success_rate": sr,
        }

        grid = env.get_grid_copy()
        if not renderer.render_frame(grid, env.agent_pos, stats, fps=0):
            break

        if episode % 500 == 0:
            print(f"    Episode {episode}/{num_episodes}  |  Avg R: {avg_reward:.1f}  |  SR: {sr:.0f}%  |  eps: {agent.epsilon:.4f}")

        # --- Periodic demo episode ---
        if episode % config.PG_DEMO_EVERY == 0 and renderer.running:
            demo_reward, demo_steps, demo_success = run_demo_episode(
                env, agent, "dqn", renderer, stats, fps=config.PG_DEMO_FPS_FAST,
            )
            status = "Delivered!" if demo_success else "Failed"
            print(f"    [Demo @{episode}] {status}  Steps: {demo_steps}  Reward: {demo_reward:.1f}")

    # Save model
    agent.save()
    plot_rewards(rewards_history, title="DQN Training Rewards")

    # Final slow demo
    if renderer.running:
        print("\n  [DQN] Final demo episode...")
        agent.epsilon = 0.0
        stats["phase"] = "Final Demo"
        run_demo_episode(env, agent, "dqn", renderer, stats, fps=config.PG_FPS_DEMO)

    print(f"  [DQN] Done! Avg R (last 100): {np.mean(rewards_history[-100:]):.1f}  |  SR: {np.mean(success_history[-100:])*100:.0f}%")

    return {
        "rewards": rewards_history,
        "steps": steps_history,
        "success": success_history,
    }


# ═══════════════════════════════════════════════════════════════════
# Demo-only mode (watch trained agent)
# ═══════════════════════════════════════════════════════════════════
def demo_mode(agent_type: str, renderer: PygameRenderer):
    """Load a trained agent and run continuous demo episodes."""
    env = GridCityEnv()

    if agent_type == "ql":
        model_path = os.path.join(config.MODELS_DIR, "q_learning_agent.pkl")
        if not os.path.exists(model_path):
            print(f"  [ERROR] No Q-Learning model found. Train first with: python live_train.py --agent ql")
            return
        agent = QLearningAgent()
        agent.load(model_path)
        agent.epsilon = 0.0
        label = "Q-Learning"
    else:
        model_path = os.path.join(config.MODELS_DIR, "dqn_agent.pth")
        if not os.path.exists(model_path):
            print(f"  [ERROR] No DQN model found. Train first with: python live_train.py --agent dqn")
            return
        obs_dim = env.observation_space.shape[0]
        agent = DQNAgent(obs_dim=obs_dim)
        agent.load(model_path)
        agent.epsilon = 0.0
        label = "DQN"

    print(f"\n  Watching {label} agent... (close window or ESC to stop)")
    ep = 0
    total_success = 0

    while renderer.running:
        ep += 1
        stats = {
            "phase": "Demo",
            "agent_type": label,
            "episode": ep,
            "total_episodes": 0,
            "reward": 0,
            "avg_reward": 0,
            "best_reward": 0,
            "steps": 0,
            "epsilon": 0.0,
            "success_rate": (total_success / ep * 100) if ep > 0 else 0,
        }

        reward, steps, success = run_demo_episode(
            env, agent, agent_type, renderer, stats, fps=config.PG_FPS_DEMO,
        )
        if success:
            total_success += 1
        renderer.add_reward(reward)

        status = "Delivered!" if success else "Failed"
        print(f"    Demo #{ep}: {status}  Steps: {steps}  Reward: {reward:.1f}")

        if not renderer.running:
            break
        # Brief pause between episodes
        import pygame
        pygame.time.wait(500)


# ═══════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(
        description="Train Smart Delivery Bot with live Pygame visualization.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python live_train.py                    # Train both with live viz
  python live_train.py --agent ql         # Train Q-Learning with viz
  python live_train.py --agent dqn        # Train DQN with viz
  python live_train.py --demo             # Watch trained agent
  python live_train.py --demo --agent ql  # Watch Q-Learning agent
  python live_train.py --episodes 1000    # Custom episode count
        """,
    )
    parser.add_argument("--agent", type=str, choices=["ql", "dqn", "both"], default="both")
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--demo", action="store_true", help="Watch trained agent (no training).")
    args = parser.parse_args()

    print("+" + "=" * 58 + "+")
    print("|  Smart Delivery Bot — Live Pygame Training               |")
    print("+" + "=" * 58 + "+")
    print(f"  Grid: {config.GRID_SIZE}x{config.GRID_SIZE}  |  Obstacles: {config.OBSTACLE_DENSITY*100:.0f}%  |  Traffic: {config.TRAFFIC_DENSITY*100:.0f}%")

    renderer = PygameRenderer()

    try:
        if args.demo:
            # Demo mode
            target = args.agent if args.agent != "both" else "dqn"
            demo_mode(target, renderer)
        else:
            # Training mode
            start_time = time.time()
            ql_results = None
            dqn_results = None

            if args.agent in ("ql", "both") and renderer.running:
                ql_eps = args.episodes or config.QL_NUM_EPISODES
                ql_results = live_train_q_learning(ql_eps, renderer)

            if args.agent in ("dqn", "both") and renderer.running:
                dqn_eps = args.episodes or config.DQN_NUM_EPISODES
                dqn_results = live_train_dqn(dqn_eps, renderer)

            # Generate comparison plots if both trained
            if ql_results and dqn_results:
                plot_comparison(ql_results["rewards"], dqn_results["rewards"])
                plot_metrics_dashboard(
                    ql_results["rewards"], dqn_results["rewards"],
                    ql_results["steps"], dqn_results["steps"],
                    ql_results["success"], dqn_results["success"],
                )

            elapsed = time.time() - start_time
            print(f"\n  Training complete in {elapsed:.1f}s")
            print(f"  Plots:  {config.RESULTS_DIR}")
            print(f"  Models: {config.MODELS_DIR}")

            # Keep window open after training
            if renderer.running:
                print("\n  Training done! Close the window or press ESC to exit.")
                while renderer.running:
                    renderer.handle_events()
                    renderer.clock.tick(10)

    finally:
        renderer.close()


if __name__ == "__main__":
    main()
