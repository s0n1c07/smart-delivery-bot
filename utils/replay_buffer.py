"""
replay_buffer.py — Experience Replay Buffer for DQN.

Stores (state, action, reward, next_state, done) transitions and
supports uniform random sampling for mini-batch training.
"""

import numpy as np
from collections import deque
from typing import Tuple


class ReplayBuffer:
    """
    Fixed-size circular buffer that stores experience tuples and
    provides random mini-batch sampling.

    Attributes:
        capacity : int   — maximum number of transitions stored.
        buffer   : deque — internal storage with automatic eviction.
    """

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.buffer = deque(maxlen=capacity)

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        """Add a single transition to the buffer."""
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int) -> Tuple[np.ndarray, ...]:
        """
        Sample a random mini-batch of transitions.

        Returns:
            states      — (batch_size, obs_dim)
            actions     — (batch_size,)
            rewards     — (batch_size,)
            next_states — (batch_size, obs_dim)
            dones       — (batch_size,)   (boolean mask)
        """
        indices = np.random.choice(len(self.buffer), size=batch_size, replace=False)
        batch = [self.buffer[i] for i in indices]

        states = np.array([t[0] for t in batch], dtype=np.float32)
        actions = np.array([t[1] for t in batch], dtype=np.int64)
        rewards = np.array([t[2] for t in batch], dtype=np.float32)
        next_states = np.array([t[3] for t in batch], dtype=np.float32)
        dones = np.array([t[4] for t in batch], dtype=np.float32)

        return states, actions, rewards, next_states, dones

    def __len__(self) -> int:
        return len(self.buffer)
