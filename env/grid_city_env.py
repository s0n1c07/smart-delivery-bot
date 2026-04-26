"""
grid_city_env.py — Custom Gymnasium environment for the Smart Delivery Bot.

The environment models a 2D grid city where an autonomous delivery bot
must navigate from a start position to a delivery destination while
avoiding obstacles, minimizing time in traffic zones, and managing fuel.

Cell types:
    0 = Empty road
    1 = Obstacle / blocked road
    2 = Traffic zone (passable, but penalized)
    3 = Start position
    4 = Delivery destination

Actions:
    0 = Up, 1 = Down, 2 = Left, 3 = Right
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from typing import Optional, Tuple, Dict, Any

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


class GridCityEnv(gym.Env):
    """
    A configurable grid-city delivery environment.

    The agent (delivery bot) starts at a fixed position and must reach
    the delivery destination in the fewest steps possible while avoiding
    obstacles and traffic zones, all within a fuel (step) budget.

    Observation: Flat vector of length (grid_size * grid_size + 4)
        - One-hot-like grid encoding (flattened)
        - Agent row, agent col (normalized to [0, 1])
        - Goal row, goal col  (normalized to [0, 1])

    Reward shaping uses Manhattan distance to encourage the agent to
    move toward the goal, on top of tile-type penalties.
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 10}

    def __init__(
        self,
        grid_size: int = config.GRID_SIZE,
        max_steps: int = config.MAX_STEPS,
        obstacle_density: float = config.OBSTACLE_DENSITY,
        traffic_density: float = config.TRAFFIC_DENSITY,
        render_mode: Optional[str] = None,
        seed: Optional[int] = None,
    ):
        super().__init__()

        self.grid_size = grid_size
        self.max_steps = max_steps
        self.obstacle_density = obstacle_density
        self.traffic_density = traffic_density
        self.render_mode = render_mode

        # Action space: 0=Up, 1=Down, 2=Left, 3=Right
        self.action_space = spaces.Discrete(4)

        # Observation: flattened grid + agent position + goal position
        obs_size = grid_size * grid_size + 4
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(obs_size,), dtype=np.float32
        )

        # Direction vectors for [Up, Down, Left, Right]
        self._action_to_delta = {
            0: (-1, 0),   # Up
            1: (1, 0),    # Down
            2: (0, -1),   # Left
            3: (0, 1),    # Right
        }

        # Internal state (initialized on reset)
        self.grid = None
        self.agent_pos = None
        self.goal_pos = None
        self.start_pos = None
        self.steps_taken = 0

        # Random number generator
        self._rng = np.random.default_rng(seed)

    # ─── Grid generation ───────────────────────────────────────────
    def _generate_grid(self) -> np.ndarray:
        """
        Build a random grid with obstacles and traffic zones,
        ensuring a valid path exists from start to goal.
        """
        grid = np.zeros((self.grid_size, self.grid_size), dtype=np.int32)

        # Place start (top-left region) and goal (bottom-right region)
        self.start_pos = (0, 0)
        self.goal_pos = (self.grid_size - 1, self.grid_size - 1)
        grid[self.start_pos] = 3
        grid[self.goal_pos] = 4

        # Candidate cells (everything except start and goal)
        candidates = [
            (r, c)
            for r in range(self.grid_size)
            for c in range(self.grid_size)
            if (r, c) not in (self.start_pos, self.goal_pos)
        ]
        self._rng.shuffle(candidates)

        total_cells = len(candidates)
        n_obstacles = int(total_cells * self.obstacle_density)
        n_traffic = int(total_cells * self.traffic_density)

        # Place obstacles first
        obstacle_cells = candidates[:n_obstacles]
        for r, c in obstacle_cells:
            grid[r, c] = 1

        # Place traffic zones next (on remaining empty cells)
        traffic_placed = 0
        for r, c in candidates[n_obstacles:]:
            if traffic_placed >= n_traffic:
                break
            grid[r, c] = 2
            traffic_placed += 1

        # Verify reachability via BFS; if unreachable, regenerate
        if not self._is_reachable(grid):
            return self._generate_grid()

        return grid

    def _is_reachable(self, grid: np.ndarray) -> bool:
        """BFS to check if goal is reachable from start (obstacles block)."""
        visited = set()
        queue = [self.start_pos]
        visited.add(self.start_pos)

        while queue:
            r, c = queue.pop(0)
            if (r, c) == self.goal_pos:
                return True
            for dr, dc in self._action_to_delta.values():
                nr, nc = r + dr, c + dc
                if (
                    0 <= nr < self.grid_size
                    and 0 <= nc < self.grid_size
                    and (nr, nc) not in visited
                    and grid[nr, nc] != 1  # not an obstacle
                ):
                    visited.add((nr, nc))
                    queue.append((nr, nc))
        return False

    # ─── Observation encoding ──────────────────────────────────────
    def _get_obs(self) -> np.ndarray:
        """
        Build a flat observation vector:
          - Normalized grid (cell values / 4.0)
          - Normalized agent (row, col)
          - Normalized goal  (row, col)
        """
        grid_flat = self.grid.flatten().astype(np.float32) / 4.0
        agent_norm = np.array(
            [self.agent_pos[0] / self.grid_size,
             self.agent_pos[1] / self.grid_size],
            dtype=np.float32,
        )
        goal_norm = np.array(
            [self.goal_pos[0] / self.grid_size,
             self.goal_pos[1] / self.grid_size],
            dtype=np.float32,
        )
        return np.concatenate([grid_flat, agent_norm, goal_norm])

    def _manhattan_distance(self, pos: Tuple[int, int]) -> int:
        """Manhattan distance from pos to the goal."""
        return abs(pos[0] - self.goal_pos[0]) + abs(pos[1] - self.goal_pos[1])

    # ─── Gymnasium API ─────────────────────────────────────────────
    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[dict] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset the environment to a fresh episode."""
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        self.grid = self._generate_grid()
        self.agent_pos = self.start_pos
        self.steps_taken = 0

        obs = self._get_obs()
        info = {"steps": 0, "distance": self._manhattan_distance(self.agent_pos)}
        return obs, info

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """
        Execute one action and return (obs, reward, terminated, truncated, info).

        Terminated = True  when the agent reaches the goal.
        Truncated  = True  when the agent runs out of fuel (max steps).
        """
        assert self.action_space.contains(action), f"Invalid action: {action}"

        old_dist = self._manhattan_distance(self.agent_pos)
        dr, dc = self._action_to_delta[action]
        new_r = self.agent_pos[0] + dr
        new_c = self.agent_pos[1] + dc

        reward = config.REWARD_STEP  # base step cost
        terminated = False
        truncated = False

        # Check boundaries and obstacles
        if (
            new_r < 0
            or new_r >= self.grid_size
            or new_c < 0
            or new_c >= self.grid_size
        ):
            # Hit the wall — stay in place, receive penalty
            reward += config.REWARD_WALL_HIT
        elif self.grid[new_r, new_c] == 1:
            # Hit an obstacle — stay in place, receive penalty
            reward += config.REWARD_WALL_HIT
        else:
            # Valid move
            self.agent_pos = (new_r, new_c)
            cell = self.grid[new_r, new_c]

            if cell == 4:
                # Reached the destination!
                reward += config.REWARD_DESTINATION
                terminated = True
            elif cell == 2:
                # Traffic zone
                reward += config.REWARD_TRAFFIC

            # Distance-based reward shaping
            new_dist = self._manhattan_distance(self.agent_pos)
            if new_dist < old_dist:
                reward += config.REWARD_CLOSER
            elif new_dist > old_dist:
                reward += config.REWARD_FARTHER

        self.steps_taken += 1

        # Fuel check
        if self.steps_taken >= self.max_steps and not terminated:
            reward += config.REWARD_OUT_OF_FUEL
            truncated = True

        obs = self._get_obs()
        info = {
            "steps": self.steps_taken,
            "distance": self._manhattan_distance(self.agent_pos),
            "reached_goal": terminated,
        }

        return obs, reward, terminated, truncated, info

    # ─── State for Q-Learning (discrete) ──────────────────────────
    def get_state_tuple(self) -> Tuple[int, int]:
        """Return agent position as a hashable state for tabular Q-learning."""
        return self.agent_pos

    def get_grid_copy(self) -> np.ndarray:
        """Return a copy of the current grid (useful for visualization)."""
        return self.grid.copy()

    # ─── Rendering ─────────────────────────────────────────────────
    def render(self):
        """Render is handled externally by visualize.py."""
        pass

    def close(self):
        """Cleanup (no-op for this environment)."""
        pass
