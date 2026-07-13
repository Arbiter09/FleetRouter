"""
Milestone 2 – Static A* (single-robot, grid-only)
===================================================
Standard A* on the 2D grid, treating obstacles as impassable and completely
ignoring other robots.  This is the building block for the naive planner and
is later re-used (with extensions) for space-time A* in Milestone 3.

Why A* over BFS?
- BFS finds a shortest path but explores O(N²) nodes uniformly.
- A* uses the Manhattan-distance heuristic to focus the search toward the
  goal, reducing explored nodes substantially on open warehouse floors.
- The heuristic is admissible (never overestimates real distance on a grid
  where diagonal moves are not allowed), so A* is guaranteed to find the
  optimal path.

Time complexity:  O(N² log N) worst case (with a heap), O(N²) space.
For a 30×30 grid this is trivial; it matters more at 100×100+.
"""

from __future__ import annotations

import heapq
from typing import Optional


def manhattan(a: tuple[int, int], b: tuple[int, int]) -> int:
    """Manhattan distance between two grid cells (the A* heuristic)."""
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def astar(
    start: tuple[int, int],
    goal: tuple[int, int],
    neighbors_fn,  # Callable[[int,int], Iterable[tuple[int,int]]]
) -> Optional[list[tuple[int, int]]]:
    """
    Find a shortest path from 'start' to 'goal' using A*.

    Parameters
    ----------
    start, goal:
        (row, col) cells on the grid.
    neighbors_fn:
        A callable that takes (row, col) and returns an iterable of
        free neighbouring cells.  The planner injects grid.neighbors so
        that the search automatically respects obstacles.

    Returns
    -------
    A list of cells from start (exclusive) to goal (inclusive), or None
    if no path exists (which should never happen on a connected grid).
    """
    if start == goal:
        return []

    # Each heap entry: (f_score, g_score, cell, parent)
    # We store g explicitly because Python's heapq is a min-heap on the
    # first element; f = g + h.
    open_heap: list[tuple[int, int, tuple[int, int], Optional[tuple[int, int]]]] = []
    heapq.heappush(open_heap, (manhattan(start, goal), 0, start, None))

    # came_from maps cell → parent cell so we can reconstruct the path.
    came_from: dict[tuple[int, int], Optional[tuple[int, int]]] = {}
    g_score: dict[tuple[int, int], int] = {start: 0}

    while open_heap:
        f, g, current, parent = heapq.heappop(open_heap)

        if current in came_from:
            continue  # Already settled with a lower g; skip this stale entry.
        came_from[current] = parent

        if current == goal:
            return _reconstruct(came_from, goal)

        for nb in neighbors_fn(current[0], current[1]):
            tentative_g = g + 1  # Each move costs exactly 1 step.
            if tentative_g < g_score.get(nb, float("inf")):
                g_score[nb] = tentative_g
                f_nb = tentative_g + manhattan(nb, goal)
                heapq.heappush(open_heap, (f_nb, tentative_g, nb, current))

    return None  # No path found.


def _reconstruct(
    came_from: dict[tuple[int, int], Optional[tuple[int, int]]],
    goal: tuple[int, int],
) -> list[tuple[int, int]]:
    """Walk the came_from map backwards to rebuild the path from start to goal.
    Returns the path excluding start, including goal."""
    path: list[tuple[int, int]] = []
    node: Optional[tuple[int, int]] = goal
    while node is not None:
        path.append(node)
        node = came_from[node]
    path.reverse()
    return path[1:]  # Drop the start cell (robot is already there).
