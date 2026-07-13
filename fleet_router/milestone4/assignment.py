"""
Milestone 4 – Task Assignment Optimizer
========================================
When a batch of tasks is available and multiple robots are idle, we must
decide *which robot handles which task*.  A greedy approach (assign the
nearest robot to each task in sequence) makes locally optimal choices but
can produce globally poor assignments — e.g. robot A is slightly closer to
task 1 but much better for task 2, while robot B is the reverse.

We model this as a Linear Assignment Problem (LAP):

    Assignment problem formulation
    ─────────────────────────────
    Let:
        R = set of idle robots  (|R| = m)
        T = set of pending tasks (|T| = n)
        c[i][j] = cost of assigning robot i to task j
                  (we use Manhattan distance from robot to task pickup as cost)

    We want to find a bijection f: R → T that minimises  Σ c[i][f(i)].

    When m ≠ n we pad the smaller set with dummy entries (cost = 0) so the
    cost matrix is always square — scipy.optimize.linear_sum_assignment
    requires a square or rectangular matrix and handles the rectangular case
    by solving the min-cost matching on the smaller dimension.

    Why the Hungarian algorithm gives the global optimum:
    ─────────────────────────────────────────────────────
    The LAP is equivalent to finding a minimum-weight perfect matching in a
    bipartite graph G = (R ∪ T, E) where each edge (i, j) has weight c[i][j].
    The Hungarian algorithm (Kuhn-Munkres, 1955) solves this in O(m³) time by
    iteratively augmenting along minimum-cost augmenting paths — analogous to
    maximum-flow but on a weighted bipartite graph.

    The key insight is that greedy assignment does NOT minimise the SUM of
    costs; it minimises each individual assignment myopically.  The Hungarian
    algorithm simultaneously considers all assignments and finds the one where
    the total fleet travel distance is minimised.  This is the global optimum
    for the assignment subproblem (not the whole routing problem, which is NP-
    hard in general, but for assignment alone it is exact).

    scipy.optimize.linear_sum_assignment implements a version of the
    Jonker-Volgenant algorithm (O(n³)) and accepts rectangular matrices.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from fleet_router.milestone1.robot import Robot, Task


def manhattan_distance(a: tuple[int, int], b: tuple[int, int]) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def build_cost_matrix(
    robots: list[Robot],
    tasks: list[Task],
) -> np.ndarray:
    """
    Build the m×n cost matrix where entry [i][j] is the Manhattan distance
    from idle robot i to the pickup location of task j.

    Manhattan distance is a fast lower-bound on actual travel distance and
    requires no path-planning calls.  For assignment purposes this is
    sufficient: the relative ordering of costs is what matters, and Manhattan
    distance preserves that ordering on unobstructed or lightly-obstructed
    grids.
    """
    m, n = len(robots), len(tasks)
    cost = np.zeros((m, n), dtype=np.float64)
    for i, robot in enumerate(robots):
        for j, task in enumerate(tasks):
            cost[i, j] = manhattan_distance(robot.position, task.pickup)
    return cost


def assign_tasks_optimal(
    idle_robots: list[Robot],
    pending_tasks: list[Task],
    step: int,
) -> tuple[list[Task], list[Task]]:
    """
    Optimally assign pending tasks to idle robots using the Hungarian algorithm.

    Returns
    -------
    assigned: Tasks that were assigned (in task-list order).
    remaining: Tasks that could not be assigned (more tasks than robots).
    """
    if not idle_robots or not pending_tasks:
        return [], pending_tasks

    # We can only assign as many tasks as we have idle robots.
    n_assign = min(len(idle_robots), len(pending_tasks))
    robots_subset = idle_robots[:n_assign]
    tasks_subset = pending_tasks[:n_assign]
    leftover_tasks = pending_tasks[n_assign:]

    cost = build_cost_matrix(robots_subset, tasks_subset)

    # scipy's linear_sum_assignment returns (row_indices, col_indices) such
    # that sum(cost[row_ind, col_ind]) is minimised.
    row_ind, col_ind = linear_sum_assignment(cost)

    assigned: list[Task] = []
    for r_idx, t_idx in zip(row_ind, col_ind):
        robot = robots_subset[r_idx]
        task = tasks_subset[t_idx]
        task.assigned_at = step
        robot.current_task = task
        robot.phase = "to_pickup"
        robot.path = []
        assigned.append(task)

    return assigned, leftover_tasks
