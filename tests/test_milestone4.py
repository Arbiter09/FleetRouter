"""
Unit tests for Milestone 4: cost matrix and optimal assignment.
"""

import random

import numpy as np
import pytest

from fleet_router.milestone1.grid import Grid
from fleet_router.milestone1.robot import Robot, Task
from fleet_router.milestone4.assignment import (
    build_cost_matrix,
    assign_tasks_optimal,
    manhattan_distance,
)
from fleet_router.milestone4.optimized_planner import OptimizedPlanner


class TestAssignmentMath:

    def test_manhattan_distance(self):
        assert manhattan_distance((0, 0), (3, 4)) == 7
        assert manhattan_distance((5, 5), (5, 5)) == 0

    def test_cost_matrix_shape(self):
        robots = [Robot(robot_id=i, position=(i, 0)) for i in range(3)]
        tasks = [Task(task_id=j, pickup=(0, j), dropoff=(5, 5)) for j in range(4)]
        C = build_cost_matrix(robots, tasks)
        assert C.shape == (3, 4)

    def test_cost_matrix_values(self):
        r = Robot(robot_id=0, position=(0, 0))
        t = Task(task_id=0, pickup=(3, 4), dropoff=(9, 9))
        C = build_cost_matrix([r], [t])
        assert C[0, 0] == 7  # Manhattan((0,0),(3,4)) = 7

    def test_optimal_beats_greedy(self):
        """
        Construct a case where greedy assignment is suboptimal.

        Robots:  R0 at (0,0),  R1 at (5,0)
        Tasks:   T0 pickup (5,5),  T1 pickup (0,5)

        Greedy (nearest first):
          R0 → T1 (distance 5)   then  R1 → T0 (distance 5)   total = 10
        Same as optimal here, so let's use a trickier case:

        Robots:  R0 at (0,0),  R1 at (0,3)
        Tasks:   T0 pickup (0,5),  T1 pickup (0,1)

        Greedy by task order:
          T0 first: R0 dist=5, R1 dist=2 → assign R1 → T0
          T1 next:  R0 dist=1 → assign R0 → T1
          Total = 2 + 1 = 3

        Optimal:
          R0 → T1 (dist=1), R1 → T0 (dist=2) → total = 3 (same here)

        Use a clearer counter-example:
          R0(0,0), R1(0,10)
          T0 pickup(0,8), T1 pickup(0,2)

        Greedy (first robot to first task):
          R0 → T0: cost=8,  R1 → T1: cost=8,  total=16

        Optimal:
          R0 → T1: cost=2,  R1 → T0: cost=2,  total=4
        """
        r0 = Robot(robot_id=0, position=(0, 0))
        r1 = Robot(robot_id=1, position=(0, 10))
        t0 = Task(task_id=0, pickup=(0, 8), dropoff=(9, 9))
        t1 = Task(task_id=1, pickup=(0, 2), dropoff=(9, 9))

        # Greedy (FCFS: first robot to first task in list order).
        greedy_cost = manhattan_distance(r0.position, t0.pickup) + \
                      manhattan_distance(r1.position, t1.pickup)  # = 8 + 8 = 16

        # Optimal.
        C = build_cost_matrix([r0, r1], [t0, t1])
        from scipy.optimize import linear_sum_assignment
        ri, ci = linear_sum_assignment(C)
        optimal_cost = int(C[ri, ci].sum())

        assert optimal_cost < greedy_cost, (
            f"Optimal ({optimal_cost}) should be less than greedy ({greedy_cost})"
        )

    def test_assign_tasks_optimal_assigns_all(self):
        r0 = Robot(robot_id=0, position=(0, 0))
        r1 = Robot(robot_id=1, position=(5, 5))
        t0 = Task(task_id=0, pickup=(0, 5), dropoff=(9, 9))
        t1 = Task(task_id=1, pickup=(5, 0), dropoff=(9, 9))
        assigned, remaining = assign_tasks_optimal([r0, r1], [t0, t1], step=0)
        assert len(assigned) == 2
        assert remaining == []
        assert r0.current_task is not None
        assert r1.current_task is not None

    def test_more_tasks_than_robots_leaves_remainder(self):
        robots = [Robot(robot_id=0, position=(0, 0))]
        tasks = [
            Task(task_id=i, pickup=(i, i), dropoff=(9, 9)) for i in range(5)
        ]
        assigned, remaining = assign_tasks_optimal(robots, tasks, step=0)
        assert len(assigned) == 1
        assert len(remaining) == 4

    def test_no_idle_robots_returns_all_pending(self):
        assigned, remaining = assign_tasks_optimal([], [Task(0, (0,0), (1,1))], step=0)
        assert assigned == []
        assert len(remaining) == 1


class TestOptimizedPlanner:

    def test_planner_integration(self):
        rng = random.Random(5)
        grid = Grid(size=15, rng=rng)
        free = grid.free_cells()
        robots = [
            Robot(robot_id=i, position=free[i * 10], priority=i)
            for i in range(3)
        ]
        tasks = [
            Task(task_id=j, pickup=free[j * 15 + 5], dropoff=free[j * 15 + 10])
            for j in range(3)
        ]
        planner = OptimizedPlanner(grid)
        remaining = planner.assign_tasks(robots, tasks, step=0)
        assert remaining == []
        collisions = planner.plan_step(robots, step=0)
        assert collisions == 0
        for robot in robots:
            assert robot.current_task is not None
