"""
Milestone 4 – Optimized Planner
=================================
Combines the coordinated space-time A* planner from Milestone 3 with the
optimal batch task assignment from Milestone 4.

The key change vs. Milestone 3's default FCFS assignment:
- Instead of assigning the first pending task to the first idle robot (FCFS),
  we collect all idle robots and all pending tasks at each step, build the
  cost matrix, and call linear_sum_assignment.
- This can meaningfully reduce total travel distance when the batch has 3+
  tasks and 3+ robots, because the global optimum often differs from the
  greedy choice.
"""

from __future__ import annotations

from fleet_router.milestone1.grid import Grid
from fleet_router.milestone1.robot import Robot, Task
from fleet_router.milestone3.coordinated_planner import CoordinatedPlanner
from fleet_router.milestone4.assignment import assign_tasks_optimal


class OptimizedPlanner(CoordinatedPlanner):
    """
    Space-time A* cooperative planner + Hungarian algorithm task assignment.
    Inherits all of CoordinatedPlanner's path planning; only overrides
    assign_tasks to use the global-optimum assignment instead of FCFS.
    """

    def assign_tasks(
        self,
        robots: list[Robot],
        pending: list[Task],
        step: int,
    ) -> list[Task]:
        """Use the Hungarian algorithm when there are idle robots and pending tasks."""
        idle = [r for r in robots if r.is_idle()]
        if not idle or not pending:
            return pending

        assigned, remaining = assign_tasks_optimal(idle, pending, step)

        # Clear the reservation table entries for newly assigned robots
        # so they can be replanned from their current positions.
        for task in assigned:
            for robot in robots:
                if robot.current_task is task:
                    self.table.clear(robot.robot_id)
                    break

        return remaining

    # plan_step is inherited from CoordinatedPlanner (space-time A*).
