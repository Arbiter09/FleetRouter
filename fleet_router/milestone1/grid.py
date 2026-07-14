"""
Milestone 1 – Grid World
========================
Represents the warehouse floor as an N×N boolean grid where True = free cell.

Design decisions:
- Obstacles are generated randomly and then connectivity is verified with BFS.
  We keep regenerating until the free cells form a single connected component.
  This guarantees every robot can always reach every task, which is a necessary
  precondition for correctness in later milestones.
- Obstacle density is capped at 20 % of the floor so connectivity is easy to
  satisfy without many regeneration attempts.
- We expose helpers (neighbors, is_free) that the planners in later milestones
  will call rather than reaching into the grid array directly, giving us one
  place to change the movement model if needed.
- manhattan_distance is a module-level utility so both A* implementations can
  import it without circular dependencies.
"""

from __future__ import annotations

import random
from collections import deque
from typing import Iterator

import numpy as np


def manhattan_distance(a: tuple[int, int], b: tuple[int, int]) -> int:
    """Manhattan (L1) distance between two grid cells."""
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


class Grid:
    """N×N warehouse floor with static obstacles."""

    def __init__(
        self,
        size: int = 30,
        obstacle_fraction: float = 0.15,
        rng: random.Random | None = None,
    ) -> None:
        """
        Parameters
        ----------
        size:
            Side length of the square grid.
        obstacle_fraction:
            Fraction of cells to mark as obstacles.  Kept ≤ 0.20 so that a
            single connected component is almost always achievable quickly.
        rng:
            Optional seeded Random instance for reproducibility.
        """
        if size < 5:
            raise ValueError("Grid must be at least 5×5")
        if not 0.0 <= obstacle_fraction <= 0.20:
            raise ValueError("obstacle_fraction must be in [0, 0.20]")

        self.size = size
        self.obstacle_fraction = obstacle_fraction
        self._rng = rng or random.Random()

        # _free[row][col] == True means the cell is traversable.
        self._free: np.ndarray = self._generate()

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------

    def _generate(self) -> np.ndarray:
        """Repeatedly generate a random obstacle layout until the free cells
        are fully connected.  In practice this converges in 1–3 attempts for
        obstacle_fraction ≤ 0.15."""
        n = self.size
        total = n * n
        n_obstacles = int(total * self.obstacle_fraction)

        for _ in range(1000):
            free = np.ones((n, n), dtype=bool)
            indices = list(range(total))
            self._rng.shuffle(indices)
            for idx in indices[:n_obstacles]:
                free[idx // n, idx % n] = False

            if self._is_connected(free):
                return free

        raise RuntimeError(
            "Could not generate a fully connected grid after 1000 attempts. "
            "Try reducing obstacle_fraction."
        )

    @staticmethod
    def _is_connected(free: np.ndarray) -> bool:
        """BFS connectivity check: all free cells must be reachable from the
        first free cell found.  O(N²) — acceptable for grids up to ~100×100."""
        n = free.shape[0]
        # Find a starting cell.
        start = None
        for r in range(n):
            for c in range(n):
                if free[r, c]:
                    start = (r, c)
                    break
            if start:
                break
        if start is None:
            return False  # No free cells at all.

        visited: set[tuple[int, int]] = set()
        queue: deque[tuple[int, int]] = deque([start])
        visited.add(start)
        while queue:
            r, c = queue.popleft()
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < n and 0 <= nc < n and free[nr, nc] and (nr, nc) not in visited:
                    visited.add((nr, nc))
                    queue.append((nr, nc))

        n_free = int(free.sum())
        return len(visited) == n_free

    # ------------------------------------------------------------------
    # Public interface used by planners and tests
    # ------------------------------------------------------------------

    def is_free(self, row: int, col: int) -> bool:
        """Return True if (row, col) is inside the grid and not an obstacle."""
        return (
            0 <= row < self.size
            and 0 <= col < self.size
            and bool(self._free[row, col])
        )

    def neighbors(self, row: int, col: int) -> Iterator[tuple[int, int]]:
        """Yield the up/down/left/right neighbors of (row, col) that are free.
        We do NOT include the cell itself here; callers model a 'wait' action
        by considering the current cell separately."""
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = row + dr, col + dc
            if self.is_free(nr, nc):
                yield nr, nc

    def free_cells(self) -> list[tuple[int, int]]:
        """Return a list of all free (row, col) pairs.  Used by the task
        generator and the robot spawner to pick random positions."""
        return [(r, c) for r in range(self.size) for c in range(self.size) if self._free[r, c]]

    def n_free(self) -> int:
        """Number of traversable cells (useful for density analysis)."""
        return int(self._free.sum())

    def n_obstacles(self) -> int:
        """Number of obstacle cells."""
        return self.size * self.size - self.n_free()

    def obstacle_density(self) -> float:
        """Actual fraction of cells that are obstacles."""
        return self.n_obstacles() / (self.size * self.size)

    def array(self) -> np.ndarray:
        """Return a read-only view of the underlying boolean array."""
        view = self._free.view()
        view.flags.writeable = False
        return view

    def __repr__(self) -> str:
        return (
            f"Grid(size={self.size}, free={self.n_free()}, "
            f"obstacles={self.n_obstacles()}, "
            f"density={self.obstacle_density():.2%})"
        )
