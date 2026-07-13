"""
Milestone 5 – Congestion-Aware Cost (Rolling Heatmap)
======================================================
Tracks how often each cell has been occupied over a sliding window of the
last K simulation steps.  This rolling heatmap is normalised to [0, 1]
and injected into the space-time A* cost function as a small additive penalty.

Design decisions:
- **Not a learned model**: the heatmap is purely a frequency count over recent
  history, similar to how a human dispatcher might say "route around the busy
  intersection near picking station 3".  No gradient, no neural network.
- **Rolling window (K steps)**: a window of K=50 steps captures short-term
  congestion patterns without over-reacting to transient hotspots.  Using the
  full history would wash out recent congestion as the simulation grows long.
- **Small penalty weight (default 0.3)**: the penalty adds at most 0.3 steps
  of cost to the most-congested cell.  This keeps the heuristic admissible in
  spirit (paths will be at most ~30 % longer than necessary) while steering
  robots away from bottlenecks without rerouting them dramatically.
- **Normalisation per step**: we divide by the number of robots, so the
  congestion value reflects "fraction of robots that have been here" rather
  than raw counts that grow with fleet size.

How it interacts with space-time A*:
  edge_cost = 1.0 + congestion_weight × congestion_map[(row, col)]
  The heuristic (Manhattan distance) remains the same, so the heuristic is
  still admissible (never overestimates the true cost).
"""

from __future__ import annotations

from collections import deque

import numpy as np


class CongestionTracker:
    """
    Maintains a rolling heatmap of cell usage frequency.

    Usage:
        tracker = CongestionTracker(grid_size=30, window=50, n_robots=10)
        # After each simulation step:
        tracker.record_step([robot.position for robot in robots])
        # Before replanning:
        cmap = tracker.congestion_map()
        planner.set_congestion_map(cmap)
    """

    def __init__(
        self,
        grid_size: int,
        window: int = 50,
        n_robots: int = 1,
    ) -> None:
        self.grid_size = grid_size
        self.window = window
        self.n_robots = max(1, n_robots)

        # Each entry in the deque is a (row, col) set of occupied cells at
        # that step.  We keep at most `window` entries.
        self._history: deque[set[tuple[int, int]]] = deque(maxlen=window)

        # Running count array for O(1) map queries.
        # _counts[r][c] = number of recent steps during which (r,c) was occupied.
        self._counts: np.ndarray = np.zeros((grid_size, grid_size), dtype=np.int32)

    def record_step(self, positions: list[tuple[int, int]]) -> None:
        """Record the positions of all robots at the current step."""
        current: set[tuple[int, int]] = set(positions)

        # If the window is full, subtract the oldest entry first.
        if len(self._history) == self.window:
            oldest = self._history[0]  # Will be evicted by deque's maxlen.
            for r, c in oldest:
                self._counts[r, c] -= 1

        for r, c in current:
            self._counts[r, c] += 1

        self._history.append(current)

    def congestion_map(self) -> dict[tuple[int, int], float]:
        """
        Return a dict mapping (row, col) → congestion score in [0, 1].

        Score = count / (window × n_robots / n_robots) = count / window.
        Since each step at most n_robots robots occupy cells, the maximum
        possible count for a cell is window × 1 (all robots always there —
        impossible in practice but it defines the upper bound).

        We normalise by (window × 1) so perfectly uncongested = 0, maximum
        possible congestion = 1.
        """
        if not self._history:
            return {}

        max_count = max(1, len(self._history))  # Avoid division by zero early on.
        cmap: dict[tuple[int, int], float] = {}
        for r in range(self.grid_size):
            for c in range(self.grid_size):
                count = self._counts[r, c]
                if count > 0:
                    cmap[(r, c)] = min(1.0, count / max_count)
        return cmap
