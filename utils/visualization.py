"""
visualization.py — Plotting and rendering utilities for training analysis
                    and agent behavior visualization.

Functions:
    plot_rewards()         — Plot episode rewards with smoothing
    plot_comparison()      — Compare Q-Learning vs DQN performance
    render_episode()       — Animate the agent moving through the grid
    render_grid_snapshot() — Single-frame snapshot of the grid state
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors
import os
from typing import List, Optional, Tuple

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


# ─── Color scheme for cell types ──────────────────────────────────
CELL_COLORS = {
    0: "#E8E8E8",   # Empty road  — light gray
    1: "#2D2D2D",   # Obstacle    — dark charcoal
    2: "#FFA726",   # Traffic     — amber
    3: "#42A5F5",   # Start       — blue
    4: "#66BB6A",   # Goal        — green
}

AGENT_COLOR = "#EF5350"   # Red marker for the bot
TRAIL_COLOR = "#CE93D8"   # Light purple for visited trail


def plot_rewards(
    rewards: List[float],
    title: str = "Training Rewards",
    window: int = config.PLOT_SMOOTHING_WINDOW,
    save_path: Optional[str] = None,
    show: bool = False,
) -> str:
    """
    Plot per-episode rewards with a rolling-average overlay.

    Args:
        rewards   : list of episode reward totals.
        title     : plot title.
        window    : smoothing window for rolling average.
        save_path : if provided, save the figure here; else auto-generate.
        show      : whether to call plt.show().

    Returns:
        Path to the saved figure.
    """
    fig, ax = plt.subplots(figsize=(12, 5))

    episodes = np.arange(1, len(rewards) + 1)

    # Raw rewards (semi-transparent)
    ax.plot(episodes, rewards, alpha=0.25, color="#5C6BC0", linewidth=0.8, label="Raw")

    # Rolling average
    if len(rewards) >= window:
        smoothed = np.convolve(rewards, np.ones(window) / window, mode="valid")
        ax.plot(
            episodes[window - 1:],
            smoothed,
            color="#E53935",
            linewidth=2,
            label=f"Rolling avg ({window})",
        )

    ax.set_xlabel("Episode", fontsize=12)
    ax.set_ylabel("Total Reward", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    if save_path is None:
        safe_title = title.lower().replace(" ", "_").replace("-", "_")
        save_path = os.path.join(config.RESULTS_DIR, f"{safe_title}.png")

    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"[Viz] Reward plot saved → {save_path}")

    if show:
        plt.show()
    plt.close(fig)
    return save_path


def plot_comparison(
    ql_rewards: List[float],
    dqn_rewards: List[float],
    window: int = config.PLOT_SMOOTHING_WINDOW,
    save_path: Optional[str] = None,
    show: bool = False,
) -> str:
    """
    Side-by-side and overlay comparison of Q-Learning vs DQN reward curves.
    """
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))

    for ax, rewards, label, color in [
        (axes[0], ql_rewards, "Q-Learning", "#1565C0"),
        (axes[1], dqn_rewards, "DQN", "#C62828"),
    ]:
        episodes = np.arange(1, len(rewards) + 1)
        ax.plot(episodes, rewards, alpha=0.2, color=color, linewidth=0.5)
        if len(rewards) >= window:
            smoothed = np.convolve(rewards, np.ones(window) / window, mode="valid")
            ax.plot(episodes[window - 1:], smoothed, color=color, linewidth=2)
        ax.set_title(label, fontsize=13, fontweight="bold")
        ax.set_xlabel("Episode")
        ax.set_ylabel("Total Reward")
        ax.grid(True, alpha=0.3)

    fig.suptitle(
        "Q-Learning vs DQN — Training Performance",
        fontsize=15,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()

    if save_path is None:
        save_path = os.path.join(config.RESULTS_DIR, "ql_vs_dqn_comparison.png")

    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"[Viz] Comparison plot saved → {save_path}")

    if show:
        plt.show()
    plt.close(fig)
    return save_path


def plot_metrics_dashboard(
    ql_rewards: List[float],
    dqn_rewards: List[float],
    ql_steps: List[int],
    dqn_steps: List[int],
    ql_success: List[bool],
    dqn_success: List[bool],
    window: int = config.PLOT_SMOOTHING_WINDOW,
    save_path: Optional[str] = None,
    show: bool = False,
) -> str:
    """
    Comprehensive 2×2 dashboard: rewards, steps, success rate, epsilon.
    """
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))

    # --- Panel 1: Rewards ---
    ax = axes[0, 0]
    for rewards, label, color in [
        (ql_rewards, "Q-Learning", "#1565C0"),
        (dqn_rewards, "DQN", "#C62828"),
    ]:
        if len(rewards) >= window:
            smoothed = np.convolve(rewards, np.ones(window) / window, mode="valid")
            ax.plot(smoothed, color=color, linewidth=2, label=label)
    ax.set_title("Smoothed Rewards", fontweight="bold")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Reward")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # --- Panel 2: Steps per episode ---
    ax = axes[0, 1]
    for steps, label, color in [
        (ql_steps, "Q-Learning", "#1565C0"),
        (dqn_steps, "DQN", "#C62828"),
    ]:
        if len(steps) >= window:
            smoothed = np.convolve(steps, np.ones(window) / window, mode="valid")
            ax.plot(smoothed, color=color, linewidth=2, label=label)
    ax.set_title("Steps per Episode", fontweight="bold")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Steps")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # --- Panel 3: Success rate (rolling) ---
    ax = axes[1, 0]
    for success, label, color in [
        (ql_success, "Q-Learning", "#1565C0"),
        (dqn_success, "DQN", "#C62828"),
    ]:
        success_float = np.array(success, dtype=np.float32)
        if len(success_float) >= window:
            smoothed = np.convolve(success_float, np.ones(window) / window, mode="valid")
            ax.plot(smoothed * 100, color=color, linewidth=2, label=label)
    ax.set_title("Success Rate (%)", fontweight="bold")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Success %")
    ax.set_ylim(-5, 105)
    ax.legend()
    ax.grid(True, alpha=0.3)

    # --- Panel 4: Final stats bar chart ---
    ax = axes[1, 1]
    ql_avg = np.mean(ql_rewards[-100:]) if len(ql_rewards) >= 100 else np.mean(ql_rewards)
    dqn_avg = np.mean(dqn_rewards[-100:]) if len(dqn_rewards) >= 100 else np.mean(dqn_rewards)
    ql_sr = np.mean(ql_success[-100:]) * 100 if len(ql_success) >= 100 else np.mean(ql_success) * 100
    dqn_sr = np.mean(dqn_success[-100:]) * 100 if len(dqn_success) >= 100 else np.mean(dqn_success) * 100

    x = np.arange(2)
    width = 0.3
    bars1 = ax.bar(x - width / 2, [ql_avg, ql_sr], width, label="Q-Learning", color="#1565C0", alpha=0.8)
    bars2 = ax.bar(x + width / 2, [dqn_avg, dqn_sr], width, label="DQN", color="#C62828", alpha=0.8)
    ax.set_title("Last 100 Episodes — Summary", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(["Avg Reward", "Success Rate (%)"])
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")

    # Add value labels on bars
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.annotate(
                f"{height:.1f}",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    fig.suptitle(
        "Smart Delivery Bot — Training Dashboard",
        fontsize=16,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])

    if save_path is None:
        save_path = os.path.join(config.RESULTS_DIR, "training_dashboard.png")

    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"[Viz] Dashboard saved → {save_path}")

    if show:
        plt.show()
    plt.close(fig)
    return save_path


def render_grid_snapshot(
    grid: np.ndarray,
    agent_pos: Tuple[int, int],
    trail: Optional[List[Tuple[int, int]]] = None,
    title: str = "Grid City",
    save_path: Optional[str] = None,
    show: bool = False,
) -> str:
    """
    Render a single snapshot of the grid with the agent position.

    Args:
        grid      : 2D array of cell types.
        agent_pos : (row, col) of the delivery bot.
        trail     : list of (row, col) positions visited so far.
        title     : figure title.
        save_path : path to save the image.
        show      : whether to display interactively.

    Returns:
        Path to the saved image.
    """
    grid_size = grid.shape[0]
    fig, ax = plt.subplots(figsize=(8, 8))

    # Draw cells
    for r in range(grid_size):
        for c in range(grid_size):
            cell_type = int(grid[r, c])
            color = CELL_COLORS.get(cell_type, "#FFFFFF")
            rect = plt.Rectangle(
                (c, grid_size - 1 - r), 1, 1,
                facecolor=color,
                edgecolor="#BDBDBD",
                linewidth=0.5,
            )
            ax.add_patch(rect)

    # Draw trail
    if trail:
        for r, c in trail:
            rect = plt.Rectangle(
                (c, grid_size - 1 - r), 1, 1,
                facecolor=TRAIL_COLOR,
                edgecolor="#BDBDBD",
                linewidth=0.5,
                alpha=0.5,
            )
            ax.add_patch(rect)

    # Draw agent
    ax.add_patch(
        plt.Circle(
            (agent_pos[1] + 0.5, grid_size - 1 - agent_pos[0] + 0.5),
            0.35,
            facecolor=AGENT_COLOR,
            edgecolor="white",
            linewidth=2,
            zorder=10,
        )
    )

    # Grid formatting
    ax.set_xlim(0, grid_size)
    ax.set_ylim(0, grid_size)
    ax.set_aspect("equal")
    ax.set_xticks(np.arange(0, grid_size + 1))
    ax.set_yticks(np.arange(0, grid_size + 1))
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.grid(True, color="#BDBDBD", linewidth=0.5)
    ax.set_title(title, fontsize=14, fontweight="bold", pad=10)

    # Legend
    legend_patches = [
        mpatches.Patch(color=CELL_COLORS[0], label="Road"),
        mpatches.Patch(color=CELL_COLORS[1], label="Obstacle"),
        mpatches.Patch(color=CELL_COLORS[2], label="Traffic"),
        mpatches.Patch(color=CELL_COLORS[3], label="Start"),
        mpatches.Patch(color=CELL_COLORS[4], label="Goal"),
        mpatches.Patch(color=AGENT_COLOR, label="Bot"),
        mpatches.Patch(color=TRAIL_COLOR, label="Trail"),
    ]
    ax.legend(
        handles=legend_patches,
        loc="upper left",
        bbox_to_anchor=(1.02, 1),
        fontsize=9,
        framealpha=0.9,
    )

    fig.tight_layout()

    if save_path is None:
        safe_title = title.lower().replace(" ", "_")
        save_path = os.path.join(config.RESULTS_DIR, f"{safe_title}.png")

    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return save_path


def render_episode(
    env,
    agent,
    agent_type: str = "dqn",
    max_steps: int = config.MAX_STEPS,
    save_path: Optional[str] = None,
    show: bool = False,
) -> Tuple[str, float, int, bool]:
    """
    Run one episode with the trained agent and save a final snapshot
    showing the agent's complete trail through the grid.

    Args:
        env        : GridCityEnv instance.
        agent      : trained agent (Q-Learning or DQN).
        agent_type : "ql" or "dqn".
        max_steps  : maximum steps.
        save_path  : path for saving the snapshot.
        show       : display interactively.

    Returns:
        (save_path, total_reward, steps, reached_goal)
    """
    obs, info = env.reset()
    grid = env.get_grid_copy()
    trail = [env.agent_pos]
    total_reward = 0.0
    reached_goal = False

    for step in range(max_steps):
        if agent_type == "ql":
            state = env.get_state_tuple()
            action = agent.select_action(state)
        else:
            action = agent.select_action(obs)

        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        trail.append(env.agent_pos)

        if terminated:
            reached_goal = True
            break
        if truncated:
            break

    title = (
        f"{'Q-Learning' if agent_type == 'ql' else 'DQN'} - "
        f"{'Delivered!' if reached_goal else 'Failed'} | "
        f"Steps: {len(trail)-1} | Reward: {total_reward:.1f}"
    )

    # Generate a clean filename if none provided
    if save_path is None:
        save_path = os.path.join(
            config.RESULTS_DIR, f"{agent_type}_episode_trajectory.png"
        )

    img_path = render_grid_snapshot(
        grid, env.agent_pos, trail=trail, title=title,
        save_path=save_path, show=show,
    )

    return img_path, total_reward, len(trail) - 1, reached_goal

