"""
q_learning_agent.py — Tabular Q-Learning agent for the Grid City environment.

Uses an epsilon-greedy policy with decaying exploration to learn a
Q-table mapping (state, action) → expected return.
"""

import numpy as np
import pickle
import os
from typing import Tuple, Optional

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


class QLearningAgent:
    """
    Tabular Q-Learning agent.

    State representation: (agent_row, agent_col) tuple — works because
    the grid layout is fixed within an episode.

    Attributes:
        grid_size   : int   — dimension of the grid
        n_actions   : int   — number of possible actions (4)
        q_table     : dict  — maps (state, action) → Q-value
        lr          : float — learning rate (alpha)
        gamma       : float — discount factor
        epsilon     : float — current exploration rate
        epsilon_min : float — minimum exploration rate
        epsilon_decay : float — multiplicative decay per episode
    """

    def __init__(
        self,
        grid_size: int = config.GRID_SIZE,
        n_actions: int = 4,
        lr: float = config.QL_LEARNING_RATE,
        gamma: float = config.QL_DISCOUNT_FACTOR,
        epsilon: float = config.QL_EPSILON_START,
        epsilon_min: float = config.QL_EPSILON_END,
        epsilon_decay: float = config.QL_EPSILON_DECAY,
    ):
        self.grid_size = grid_size
        self.n_actions = n_actions
        self.lr = lr
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

        # Q-table: default value 0.0 for unseen (state, action) pairs
        self.q_table: dict = {}

    # ─── Core methods ──────────────────────────────────────────────
    def _get_q(self, state: Tuple[int, int], action: int) -> float:
        """Retrieve Q-value; defaults to 0.0 for unseen pairs."""
        return self.q_table.get((state, action), 0.0)

    def select_action(self, state: Tuple[int, int]) -> int:
        """
        Epsilon-greedy action selection.

        With probability epsilon, pick a random action; otherwise
        pick the action with the highest Q-value for the given state.
        """
        if np.random.random() < self.epsilon:
            return np.random.randint(self.n_actions)

        q_values = [self._get_q(state, a) for a in range(self.n_actions)]
        return int(np.argmax(q_values))

    def update(
        self,
        state: Tuple[int, int],
        action: int,
        reward: float,
        next_state: Tuple[int, int],
        done: bool,
    ) -> None:
        """
        One-step Q-Learning update:
            Q(s, a) ← Q(s, a) + α [r + γ max_a' Q(s', a') - Q(s, a)]
        """
        current_q = self._get_q(state, action)

        if done:
            target = reward
        else:
            max_next_q = max(
                self._get_q(next_state, a) for a in range(self.n_actions)
            )
            target = reward + self.gamma * max_next_q

        self.q_table[(state, action)] = current_q + self.lr * (target - current_q)

    def decay_epsilon(self) -> None:
        """Decay exploration rate after each episode."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    # ─── Save / Load ──────────────────────────────────────────────
    def save(self, filepath: Optional[str] = None) -> str:
        """Serialize the Q-table to a pickle file."""
        if filepath is None:
            filepath = os.path.join(config.MODELS_DIR, "q_learning_agent.pkl")
        with open(filepath, "wb") as f:
            pickle.dump(
                {
                    "q_table": self.q_table,
                    "epsilon": self.epsilon,
                    "grid_size": self.grid_size,
                },
                f,
            )
        print(f"[Q-Learning] Model saved → {filepath}")
        return filepath

    def load(self, filepath: Optional[str] = None) -> None:
        """Load a Q-table from a pickle file."""
        if filepath is None:
            filepath = os.path.join(config.MODELS_DIR, "q_learning_agent.pkl")
        with open(filepath, "rb") as f:
            data = pickle.load(f)
        self.q_table = data["q_table"]
        self.epsilon = data["epsilon"]
        self.grid_size = data["grid_size"]
        print(f"[Q-Learning] Model loaded ← {filepath}")

    # ─── Utilities ────────────────────────────────────────────────
    def get_q_table_size(self) -> int:
        """Return the number of entries in the Q-table."""
        return len(self.q_table)

    def __repr__(self) -> str:
        return (
            f"QLearningAgent(grid={self.grid_size}, ε={self.epsilon:.4f}, "
            f"entries={self.get_q_table_size()})"
        )
