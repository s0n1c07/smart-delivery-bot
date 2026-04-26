"""
dqn_agent.py — Deep Q-Network agent for the Grid City environment.

Implements a standard DQN with:
  • Two-layer fully connected Q-network
  • Target network with periodic hard updates
  • Experience replay buffer
  • Epsilon-greedy exploration with decay
"""

import numpy as np
import os
from typing import Optional

import torch
import torch.nn as nn
import torch.optim as optim

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from utils.replay_buffer import ReplayBuffer


# ─── Q-Network architecture ──────────────────────────────────────
class QNetwork(nn.Module):
    """
    Fully connected Q-network.

    Architecture:
        Input  → Linear(hidden) → ReLU → Linear(hidden) → ReLU → Linear(n_actions)
    """

    def __init__(self, input_dim: int, n_actions: int, hidden_size: int = config.DQN_HIDDEN_SIZE):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ─── DQN Agent ────────────────────────────────────────────────────
class DQNAgent:
    """
    Deep Q-Network agent with experience replay and target network.

    Attributes:
        device         : torch.device
        policy_net     : QNetwork — the online network (updated every step)
        target_net     : QNetwork — the target network (updated periodically)
        optimizer      : Adam optimizer
        replay_buffer  : ReplayBuffer
        epsilon        : current exploration rate
    """

    def __init__(
        self,
        obs_dim: int,
        n_actions: int = 4,
        hidden_size: int = config.DQN_HIDDEN_SIZE,
        lr: float = config.DQN_LEARNING_RATE,
        gamma: float = config.DQN_DISCOUNT_FACTOR,
        epsilon: float = config.DQN_EPSILON_START,
        epsilon_min: float = config.DQN_EPSILON_END,
        epsilon_decay: float = config.DQN_EPSILON_DECAY,
        buffer_size: int = config.DQN_REPLAY_BUFFER_SIZE,
        batch_size: int = config.DQN_BATCH_SIZE,
        target_update_freq: int = config.DQN_TARGET_UPDATE_FREQ,
    ):
        self.n_actions = n_actions
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq

        # Device selection
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[DQN] Using device: {self.device}")

        # Build networks
        self.policy_net = QNetwork(obs_dim, n_actions, hidden_size).to(self.device)
        self.target_net = QNetwork(obs_dim, n_actions, hidden_size).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()  # target net is never trained directly

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.loss_fn = nn.SmoothL1Loss()  # Huber loss — more stable than MSE

        # Replay buffer
        self.replay_buffer = ReplayBuffer(buffer_size)

    # ─── Action selection ─────────────────────────────────────────
    def select_action(self, state: np.ndarray) -> int:
        """
        Epsilon-greedy action selection using the policy network.
        """
        if np.random.random() < self.epsilon:
            return np.random.randint(self.n_actions)

        with torch.no_grad():
            state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.policy_net(state_t)
            return int(q_values.argmax(dim=1).item())

    # ─── Experience storage ───────────────────────────────────────
    def store_transition(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        """Push a transition into the replay buffer."""
        self.replay_buffer.push(state, action, reward, next_state, done)

    # ─── Training step ────────────────────────────────────────────
    def train_step(self) -> Optional[float]:
        """
        Sample a mini-batch from the replay buffer and perform one
        gradient descent step on the policy network.

        Returns the loss value, or None if the buffer is too small.
        """
        if len(self.replay_buffer) < max(self.batch_size, config.DQN_MIN_REPLAY_SIZE):
            return None

        # Sample mini-batch
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(
            self.batch_size
        )

        states_t = torch.FloatTensor(states).to(self.device)
        actions_t = torch.LongTensor(actions).to(self.device)
        rewards_t = torch.FloatTensor(rewards).to(self.device)
        next_states_t = torch.FloatTensor(next_states).to(self.device)
        dones_t = torch.FloatTensor(dones).to(self.device)

        # Current Q-values for chosen actions
        current_q = self.policy_net(states_t).gather(1, actions_t.unsqueeze(1)).squeeze(1)

        # Target Q-values (from frozen target network)
        with torch.no_grad():
            max_next_q = self.target_net(next_states_t).max(dim=1)[0]
            target_q = rewards_t + self.gamma * max_next_q * (1.0 - dones_t)

        # Compute loss and backpropagate
        loss = self.loss_fn(current_q, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=1.0)
        self.optimizer.step()

        return loss.item()

    # ─── Target network update ────────────────────────────────────
    def update_target_network(self) -> None:
        """Hard copy policy network weights to target network."""
        self.target_net.load_state_dict(self.policy_net.state_dict())

    def decay_epsilon(self) -> None:
        """Decay exploration rate after each episode."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    # ─── Save / Load ──────────────────────────────────────────────
    def save(self, filepath: Optional[str] = None) -> str:
        """Save the policy network and training state."""
        if filepath is None:
            filepath = os.path.join(config.MODELS_DIR, "dqn_agent.pth")
        torch.save(
            {
                "policy_net": self.policy_net.state_dict(),
                "target_net": self.target_net.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "epsilon": self.epsilon,
            },
            filepath,
        )
        print(f"[DQN] Model saved → {filepath}")
        return filepath

    def load(self, filepath: Optional[str] = None) -> None:
        """Load a previously saved model."""
        if filepath is None:
            filepath = os.path.join(config.MODELS_DIR, "dqn_agent.pth")
        checkpoint = torch.load(filepath, map_location=self.device, weights_only=True)
        self.policy_net.load_state_dict(checkpoint["policy_net"])
        self.target_net.load_state_dict(checkpoint["target_net"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.epsilon = checkpoint["epsilon"]
        print(f"[DQN] Model loaded ← {filepath}")

    def __repr__(self) -> str:
        return (
            f"DQNAgent(ε={self.epsilon:.4f}, buffer={len(self.replay_buffer)}, "
            f"device={self.device})"
        )
