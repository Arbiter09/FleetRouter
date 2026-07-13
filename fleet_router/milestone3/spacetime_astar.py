"""
Milestone 3 – Space-Time A*
============================
Extends classical A* from 2D (row, col) to 3D (row, col, time) by treating
time as an additional axis.  Robots plan paths through this 3D state space
and consult the shared ReservationTable to avoid cells already claimed by
peers at each specific time step.

Why space-time A* reduces collisions vs. the naive planner:
--------------------------------------------------------------
In the naive planner, robot B has no information about robot A's future
positions, so it picks what looks like the best path on the static grid.
Only when both arrive at the same cell at the same time do we detect a
conflict — and then we lose a step fixing it reactively.

Space-time A* gives robot B a complete look-ahead: the ReservationTable
encodes *exactly* where robot A will be at every future step.  Robot B
bakes those constraints into its search, choosing a slightly longer or
time-shifted path that never conflicts.  No run-time collision detection
needed for paths that were planned with the same table.

Remaining sources of replanning (not eliminated, but reduced):
- A new task arrives for robot A mid-flight → it replans → some previously
  reserved slots change → robots planned around the old slots may conflict.
  We handle this by clearing and re-reserving the affected robot's slots
  and triggering replanning for any robot whose path was invalidated.

Computational cost:
-------------------
State space:  N² × T_horizon nodes, where T_horizon is the maximum number
of steps we look ahead (capped at max_time_horizon below).  For N=30 and
horizon=200 that is 180,000 nodes — manageable with a heap.

Planning time per robot:  O(N² × T_horizon × log(N² × T_horizon)).
With a priority queue and the Manhattan heuristic this is fast in practice
(<< 1 ms for typical 30×30 scenarios).

Fleet scaling:  each robot is planned sequentially; the earlier robots
constrain the later ones.  Planning order matters — we plan higher-priority
robots first so they get optimal paths and lower-priority robots route around
them, which is the standard Prioritized Planning approach.
"""

from __future__ import annotations

import heapq
from typing import Optional

from fleet_router.milestone1.grid import Grid
from fleet_router.milestone3.reservation_table import ReservationTable


def spacetime_astar(
    start: tuple[int, int],
    goal: tuple[int, int],
    start_time: int,
    grid: Grid,
    table: ReservationTable,
    robot_id: int,
    max_time_horizon: int = 200,
    congestion_map: Optional["dict[tuple[int,int], float]"] = None,
    congestion_weight: float = 0.3,
) -> Optional[list[tuple[int, int]]]:
    """
    Find a collision-free path from 'start' to 'goal' using space-time A*.

    The search explores (row, col, t) triples.  A move is valid if:
      (a) the target cell is free on the static grid, AND
      (b) the target (cell, t+1) slot is not reserved by another robot, AND
      (c) there is no swap conflict (A→B while B→A in the same step).

    'Wait' is modelled as the robot staying in its current cell for one step;
    this adds the tuple (row, col, t+1) as a neighbour of (row, col, t).

    Parameters
    ----------
    congestion_map:
        Optional dict mapping (row, col) → float penalty in [0, 1].
        When provided (Milestone 5), the edge cost becomes 1 + weight × penalty,
        making congested cells slightly more expensive.  The heuristic remains
        admissible because penalty ≥ 0 only adds cost — we never underestimate.
    """
    if start == goal:
        return []

    h = _manhattan(start, goal)
    # (f, g, row, col, t, parent_key)
    open_heap: list = []
    heapq.heappush(open_heap, (h, 0, start[0], start[1], start_time, None))

    # came_from maps (row, col, t) → (parent_row, parent_col, parent_t) or None
    came_from: dict[tuple[int, int, int], Optional[tuple[int, int, int]]] = {}
    g_score: dict[tuple[int, int, int], float] = {(start[0], start[1], start_time): 0.0}

    while open_heap:
        f, g, r, c, t, parent = heapq.heappop(open_heap)
        state = (r, c, t)

        if state in came_from:
            continue
        came_from[state] = parent

        if (r, c) == goal:
            return _reconstruct_st(came_from, state, start_time)

        if t >= start_time + max_time_horizon:
            continue  # Prune: exceeded time horizon.

        # Generate successors: 4 moves + 1 wait.
        for nr, nc in list(grid.neighbors(r, c)) + [(r, c)]:
            nt = t + 1

            # Reservation check: skip if another robot is there at nt.
            if table.is_reserved(nr, nc, nt, exclude_robot=robot_id):
                continue
            # Swap conflict check.
            if table.is_swap_conflict(r, c, nr, nc, t, robot_id):
                continue

            # Edge cost: 1.0 + optional congestion penalty.
            edge_cost: float = 1.0
            if congestion_map is not None:
                edge_cost += congestion_weight * congestion_map.get((nr, nc), 0.0)

            tentative_g = g + edge_cost
            next_state = (nr, nc, nt)
            if tentative_g < g_score.get(next_state, float("inf")):
                g_score[next_state] = tentative_g
                f_next = tentative_g + _manhattan((nr, nc), goal)
                heapq.heappush(open_heap, (f_next, tentative_g, nr, nc, nt, state))

    return None  # No path found within time horizon.


def _manhattan(a: tuple[int, int], b: tuple[int, int]) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def _reconstruct_st(
    came_from: dict[tuple[int, int, int], Optional[tuple[int, int, int]]],
    goal_state: tuple[int, int, int],
    start_time: int,
) -> list[tuple[int, int]]:
    """Reconstruct the spatial path (without the time dimension) from the
    space-time came_from map.  Returns cells from start (exclusive) to goal."""
    path_states: list[tuple[int, int, int]] = []
    node = goal_state
    while node is not None:
        path_states.append(node)
        node = came_from[node]
    path_states.reverse()
    # Drop the start state (robot is already there), return only spatial coords.
    return [(r, c) for r, c, t in path_states[1:]]
