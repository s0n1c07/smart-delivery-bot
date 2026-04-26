"""
pygame_renderer.py — Real-time Pygame visualization for the Grid City.

Renders the grid world, agent movement, trail, and a live stats panel
showing training progress (episode, reward, epsilon, success rate, etc.).

Design:
    ┌─────────────────────┬────────────────┐
    │                     │  STATS PANEL   │
    │   Grid City View    │  Episode: 42   │
    │                     │  Reward: -12.5 │
    │                     │  Epsilon: 0.8  │
    │                     │  ...           │
    │                     │  [Reward Graph]│
    └─────────────────────┴────────────────┘
"""

import pygame
import numpy as np
import os
import sys
from typing import List, Tuple, Optional, Dict
from collections import deque

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


# ═══════════════════════════════════════════════════════════════════
# Color palette (RGB)
# ═══════════════════════════════════════════════════════════════════
COLORS = {
    # Cell types
    "road":       (232, 232, 232),
    "obstacle":   (45,  45,  45),
    "traffic":    (255, 167, 38),
    "start":      (66,  165, 245),
    "goal":       (102, 187, 106),
    # Agent
    "agent":      (239, 83,  80),
    "agent_ring": (255, 255, 255),
    "trail":      (206, 147, 216),
    # UI
    "bg":         (18,  18,  24),
    "panel_bg":   (28,  28,  38),
    "text":       (230, 230, 240),
    "text_dim":   (140, 140, 160),
    "accent":     (100, 181, 246),
    "success":    (102, 187, 106),
    "fail":       (239, 83,  80),
    "grid_line":  (189, 189, 189),
    "graph_bg":   (38,  38,  50),
    "graph_line": (100, 181, 246),
    "graph_avg":  (239, 83,  80),
    "divider":    (60,  60,  80),
    "header_bg":  (35,  35,  50),
}

CELL_COLOR_MAP = {
    0: COLORS["road"],
    1: COLORS["obstacle"],
    2: COLORS["traffic"],
    3: COLORS["start"],
    4: COLORS["goal"],
}


class PygameRenderer:
    """
    Real-time Pygame renderer for the Grid City environment.

    Features:
        - Live grid rendering with cell type coloring
        - Agent position with animated trail
        - Right-side stats panel with training metrics
        - Mini reward graph embedded in the panel
        - Phase indicator (Training / Demo / Done)
    """

    def __init__(
        self,
        grid_size: int = config.GRID_SIZE,
        cell_size: int = config.PG_CELL_SIZE,
        stats_width: int = config.PG_STATS_WIDTH,
    ):
        self.grid_size = grid_size
        self.cell_size = cell_size
        self.stats_width = stats_width

        # Window dimensions
        self.grid_pixel = grid_size * cell_size
        self.win_w = self.grid_pixel + stats_width
        self.win_h = self.grid_pixel

        # Initialize Pygame
        pygame.init()
        pygame.display.set_caption("Smart Delivery Bot — Grid City")
        self.screen = pygame.display.set_mode((self.win_w, self.win_h))
        self.clock = pygame.time.Clock()

        # Fonts
        self.font_title = pygame.font.SysFont("Segoe UI", 22, bold=True)
        self.font_label = pygame.font.SysFont("Segoe UI", 15)
        self.font_value = pygame.font.SysFont("Segoe UI", 17, bold=True)
        self.font_small = pygame.font.SysFont("Segoe UI", 12)
        self.font_phase = pygame.font.SysFont("Segoe UI", 20, bold=True)

        # Reward history for mini-graph
        self.reward_history: deque = deque(maxlen=200)
        self.reward_avg: deque = deque(maxlen=200)

        # State
        self.running = True

    # ─── Event handling ────────────────────────────────────────────
    def handle_events(self) -> bool:
        """
        Process Pygame events. Returns False if the user closed the window.
        """
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
                return False
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    self.running = False
                    return False
        return True

    # ─── Grid drawing ──────────────────────────────────────────────
    def _draw_grid(
        self,
        grid: np.ndarray,
        agent_pos: Tuple[int, int],
        trail: Optional[List[Tuple[int, int]]] = None,
    ):
        """Render the grid cells, trail, and agent."""
        cs = self.cell_size

        # Draw cells
        for r in range(self.grid_size):
            for c in range(self.grid_size):
                cell_type = int(grid[r, c])
                color = CELL_COLOR_MAP.get(cell_type, COLORS["road"])
                rect = pygame.Rect(c * cs, r * cs, cs, cs)
                pygame.draw.rect(self.screen, color, rect)
                pygame.draw.rect(self.screen, COLORS["grid_line"], rect, 1)

        # Draw trail
        if trail:
            trail_surface = pygame.Surface((cs, cs), pygame.SRCALPHA)
            trail_surface.fill((*COLORS["trail"], 100))  # Semi-transparent
            for r, c in trail:
                self.screen.blit(trail_surface, (c * cs, r * cs))

        # Draw agent (circle with white ring)
        center_x = agent_pos[1] * cs + cs // 2
        center_y = agent_pos[0] * cs + cs // 2
        radius = cs // 2 - 6
        pygame.draw.circle(self.screen, COLORS["agent_ring"], (center_x, center_y), radius + 3)
        pygame.draw.circle(self.screen, COLORS["agent"], (center_x, center_y), radius)

    # ─── Stats panel ──────────────────────────────────────────────
    def _draw_stats_panel(self, stats: Dict):
        """
        Draw the stats panel on the right side of the window.

        Expected stats keys:
            phase, agent_type, episode, total_episodes,
            reward, avg_reward, epsilon, success_rate,
            steps, best_reward, reached_goal
        """
        x0 = self.grid_pixel
        w = self.stats_width
        h = self.win_h

        # Panel background
        pygame.draw.rect(self.screen, COLORS["panel_bg"], (x0, 0, w, h))
        pygame.draw.line(self.screen, COLORS["divider"], (x0, 0), (x0, h), 2)

        y = 12
        cx = x0 + w // 2  # center x of panel

        # ── Title ──
        title_surf = self.font_title.render("DELIVERY BOT", True, COLORS["accent"])
        self.screen.blit(title_surf, (cx - title_surf.get_width() // 2, y))
        y += 32

        # ── Phase badge ──
        phase = stats.get("phase", "Training")
        agent_label = stats.get("agent_type", "").upper()
        phase_text = f"{agent_label} - {phase}" if agent_label else phase
        phase_color = COLORS["success"] if phase == "Demo" else COLORS["accent"]
        if phase == "Complete":
            phase_color = COLORS["success"]

        badge_surf = self.font_phase.render(phase_text, True, phase_color)
        badge_rect = badge_surf.get_rect(centerx=cx, top=y)
        # Badge background
        padding = 8
        bg_rect = badge_rect.inflate(padding * 2, padding)
        pygame.draw.rect(self.screen, COLORS["header_bg"], bg_rect, border_radius=6)
        pygame.draw.rect(self.screen, phase_color, bg_rect, 2, border_radius=6)
        self.screen.blit(badge_surf, badge_rect)
        y += 44

        # ── Divider ──
        pygame.draw.line(self.screen, COLORS["divider"], (x0 + 16, y), (x0 + w - 16, y), 1)
        y += 12

        # ── Stat rows ──
        def draw_stat(label: str, value: str, color=COLORS["text"]):
            nonlocal y
            lbl = self.font_label.render(label, True, COLORS["text_dim"])
            val = self.font_value.render(value, True, color)
            self.screen.blit(lbl, (x0 + 16, y))
            self.screen.blit(val, (x0 + w - 20 - val.get_width(), y))
            y += 26

        episode = stats.get("episode", 0)
        total = stats.get("total_episodes", 0)
        draw_stat("Episode", f"{episode} / {total}")
        draw_stat("Reward", f"{stats.get('reward', 0):.1f}")
        draw_stat("Avg Reward", f"{stats.get('avg_reward', 0):.1f}", COLORS["accent"])
        draw_stat("Best Reward", f"{stats.get('best_reward', 0):.1f}", COLORS["success"])
        draw_stat("Steps", f"{stats.get('steps', 0)}")
        draw_stat("Epsilon", f"{stats.get('epsilon', 0):.4f}")

        sr = stats.get("success_rate", 0)
        sr_color = COLORS["success"] if sr >= 50 else COLORS["fail"] if sr < 20 else COLORS["text"]
        draw_stat("Success Rate", f"{sr:.1f}%", sr_color)

        # ── Delivery status ──
        if "reached_goal" in stats:
            y += 4
            if stats["reached_goal"]:
                status_surf = self.font_value.render("DELIVERED!", True, COLORS["success"])
            else:
                status_surf = self.font_value.render("FAILED", True, COLORS["fail"])
            self.screen.blit(status_surf, (cx - status_surf.get_width() // 2, y))
            y += 30
        else:
            y += 10

        # ── Divider ──
        pygame.draw.line(self.screen, COLORS["divider"], (x0 + 16, y), (x0 + w - 16, y), 1)
        y += 10

        # ── Mini reward graph ──
        graph_label = self.font_small.render("Reward History", True, COLORS["text_dim"])
        self.screen.blit(graph_label, (cx - graph_label.get_width() // 2, y))
        y += 18

        graph_x = x0 + 16
        graph_w = w - 32
        graph_h = 120
        graph_rect = pygame.Rect(graph_x, y, graph_w, graph_h)
        pygame.draw.rect(self.screen, COLORS["graph_bg"], graph_rect, border_radius=4)
        pygame.draw.rect(self.screen, COLORS["divider"], graph_rect, 1, border_radius=4)

        if len(self.reward_history) > 1:
            rewards = list(self.reward_history)
            min_r = min(rewards)
            max_r = max(rewards)
            r_range = max_r - min_r if max_r != min_r else 1.0

            # Raw reward line
            points = []
            for i, r in enumerate(rewards):
                px = graph_x + 4 + (i / max(len(rewards) - 1, 1)) * (graph_w - 8)
                py = y + graph_h - 4 - ((r - min_r) / r_range) * (graph_h - 8)
                points.append((px, py))
            if len(points) >= 2:
                pygame.draw.lines(self.screen, (*COLORS["graph_line"], 80), False, points, 1)

            # Rolling average line
            if len(self.reward_avg) > 1:
                avg_points = []
                avgs = list(self.reward_avg)
                for i, r in enumerate(avgs):
                    px = graph_x + 4 + (i / max(len(avgs) - 1, 1)) * (graph_w - 8)
                    py = y + graph_h - 4 - ((r - min_r) / r_range) * (graph_h - 8)
                    avg_points.append((px, py))
                if len(avg_points) >= 2:
                    pygame.draw.lines(self.screen, COLORS["graph_avg"], False, avg_points, 2)

        y += graph_h + 10

        # ── Legend for graph ──
        # Raw reward dot
        pygame.draw.circle(self.screen, COLORS["graph_line"], (x0 + 30, y + 6), 4)
        leg1 = self.font_small.render("Raw", True, COLORS["text_dim"])
        self.screen.blit(leg1, (x0 + 40, y))
        # Avg reward dot
        pygame.draw.circle(self.screen, COLORS["graph_avg"], (x0 + 90, y + 6), 4)
        leg2 = self.font_small.render("Avg (50)", True, COLORS["text_dim"])
        self.screen.blit(leg2, (x0 + 100, y))
        y += 24

        # ── Progress bar ──
        if total > 0:
            pygame.draw.line(self.screen, COLORS["divider"], (x0 + 16, y), (x0 + w - 16, y), 1)
            y += 10
            prog_label = self.font_small.render("Progress", True, COLORS["text_dim"])
            self.screen.blit(prog_label, (x0 + 16, y))
            y += 16
            bar_x = x0 + 16
            bar_w = w - 32
            bar_h = 14
            pct = min(episode / total, 1.0)
            pygame.draw.rect(self.screen, COLORS["graph_bg"], (bar_x, y, bar_w, bar_h), border_radius=7)
            fill_w = int(bar_w * pct)
            if fill_w > 0:
                pygame.draw.rect(self.screen, COLORS["accent"], (bar_x, y, fill_w, bar_h), border_radius=7)
            pct_text = self.font_small.render(f"{pct*100:.0f}%", True, COLORS["text"])
            self.screen.blit(pct_text, (bar_x + bar_w // 2 - pct_text.get_width() // 2, y - 1))
            y += 24

        # ── Key hints ──
        y = h - 30
        hint = self.font_small.render("ESC = Quit", True, COLORS["text_dim"])
        self.screen.blit(hint, (cx - hint.get_width() // 2, y))

    # ─── High-level render methods ─────────────────────────────────
    def render_frame(
        self,
        grid: np.ndarray,
        agent_pos: Tuple[int, int],
        stats: Dict,
        trail: Optional[List[Tuple[int, int]]] = None,
        fps: int = 0,
    ) -> bool:
        """
        Render one frame: grid + stats panel.

        Args:
            grid      : 2D cell-type array.
            agent_pos : (row, col).
            stats     : dict of training metrics.
            trail     : list of visited (row, col).
            fps       : target frame rate (0 = uncapped).

        Returns:
            False if user closed the window, True otherwise.
        """
        if not self.running:
            return False

        if not self.handle_events():
            return False

        self.screen.fill(COLORS["bg"])
        self._draw_grid(grid, agent_pos, trail)
        self._draw_stats_panel(stats)

        pygame.display.flip()

        if fps > 0:
            self.clock.tick(fps)

        return True

    def add_reward(self, reward: float):
        """Append a reward to the history for the mini-graph."""
        self.reward_history.append(reward)
        # Compute rolling average
        window = 50
        if len(self.reward_history) >= window:
            avg = np.mean(list(self.reward_history)[-window:])
        else:
            avg = np.mean(list(self.reward_history))
        self.reward_avg.append(avg)

    def close(self):
        """Shut down Pygame."""
        pygame.quit()
        self.running = False
