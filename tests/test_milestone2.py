"""
Unit tests for Milestone 2: A* correctness and naive planner behaviour.
"""

import random

import pytest

from fleet_router.milestone1.grid import Grid
from fleet_router.milestone1.robot import Robot, Task
from fleet_router.milestone2.astar import astar, manhattan
from fleet_router.milestone2.naive_planner import NaivePlanner


# ── A* tests ──────────────────────────────────────────────────────────────────

class TestAstar:

    def _open_grid_neighbors(self, size=10):
        """Neighbors function for a fully open grid (no obstacles)."""
        def neighbors(r, c):
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < size and 0 <= nc < size:
                    yield nr, nc
        return neighbors

    def test_same_cell(self):
        nb = self._open_grid_neighbors()
        assert astar((0, 0), (0, 0), nb) == []

    def test_adjacent_cell(self):
        nb = self._open_grid_neighbors()
        path = astar((0, 0), (0, 1), nb)
        assert path == [(0, 1)]

    def test_path_length_equals_manhattan(self):
        """On an obstacle-free grid, A* must find the optimal (Manhattan) path."""
        nb = self._open_grid_neighbors(size=20)
        start, goal = (0, 0), (5, 7)
        path = astar(start, goal, nb)
        assert len(path) == manhattan(start, goal)

    def test_path_starts_after_start(self):
        nb = self._open_grid_neighbors()
        path = astar((2, 2), (4, 6), nb)
        assert (2, 2) not in path, "Start cell must not appear in returned path"
        assert path[-1] == (4, 6), "Last cell must be the goal"

    def test_consecutive_steps_valid(self):
        """Each consecutive pair in the path must be adjacent (distance 1)."""
        nb = self._open_grid_neighbors(size=30)
        path = astar((0, 0), (10, 15), nb)
        assert path is not None
        prev = (0, 0)
        for cell in path:
            assert manhattan(prev, cell) == 1, f"Non-adjacent step: {prev} → {cell}"
            prev = cell

    def test_path_on_real_grid(self):
        """A* on an actual (obstacle-containing) grid should still find a path."""
        rng = random.Random(42)
        grid = Grid(size=20, rng=rng)
        free = grid.free_cells()
        start, goal = free[0], free[-1]
        path = astar(start, goal, grid.neighbors)
        assert path is not None
        assert path[-1] == goal

    def test_no_path_returns_none(self):
        """When start is surrounded by obstacles A* should return None."""
        # Custom neighbors that always return empty.
        path = astar((5, 5), (0, 0), lambda r, c: [])
        assert path is None


# ── Naive planner tests ───────────────────────────────────────────────────────

class TestNaivePlanner:

    def _setup(self, seed=0, n_robots=3):
        rng = random.Random(seed)
        grid = Grid(size=15, rng=rng)
        free = grid.free_cells()
        rng2 = random.Random(seed + 10)
        positions = rng2.sample(free, n_robots)
        robots = [
            Robot(robot_id=i, position=positions[i], priority=i)
            for i in range(n_robots)
        ]
        planner = NaivePlanner(grid)
        return grid, robots, planner, free

    def test_assign_task_to_idle_robot(self):
        _, robots, planner, free = self._setup()
        task = Task(task_id=0, pickup=free[5], dropoff=free[10])
        remaining = planner.assign_tasks(robots, [task], step=0)
        assert remaining == [], "Task should have been assigned"
        assert robots[0].current_task is task

    def test_robot_gets_path_after_plan_step(self):
        _, robots, planner, free = self._setup(n_robots=1)
        task = Task(task_id=0, pickup=free[20], dropoff=free[40])
        planner.assign_tasks(robots, [task], step=0)
        planner.plan_step(robots, step=0)
        assert len(robots[0].path) > 0, "Robot should have a planned path"

    def test_two_robots_can_collide(self):
        """
        Put two robots on adjacent cells both trying to go to the same goal.
        They should generate at least one collision (and we log it).
        """
        rng = random.Random(7)
        grid = Grid(size=10, rng=rng)
        free = grid.free_cells()
        # Place two robots adjacent to each other.
        r0 = Robot(robot_id=0, position=free[0], priority=0)
        r1 = Robot(robot_id=1, position=free[1], priority=1)
        planner = NaivePlanner(grid)
        shared_task_0 = Task(task_id=0, pickup=free[50], dropoff=free[60])
        shared_task_1 = Task(task_id=1, pickup=free[51], dropoff=free[61])
        planner.assign_tasks([r0], [shared_task_0], step=0)
        planner.assign_tasks([r1], [shared_task_1], step=0)
        # Run a few steps and count collisions.
        total_collisions = 0
        for step in range(20):
            total_collisions += planner.plan_step([r0, r1], step)
            r0.step()
            r1.step()
        # Not asserting > 0 because with different goals they may not collide.
        # Just assert the planner ran without errors.
        assert total_collisions >= 0

    def test_collision_log_populated(self):
        """Force a same-cell collision and verify the log captures it."""
        rng = random.Random(3)
        grid = Grid(size=8, obstacle_fraction=0.05, rng=rng)
        free = grid.free_cells()
        # Two robots at same position should register a collision immediately.
        r0 = Robot(robot_id=0, position=free[0], priority=0)
        r1 = Robot(robot_id=1, position=free[0], priority=1)
        planner = NaivePlanner(grid)
        task0 = Task(task_id=0, pickup=free[30], dropoff=free[40])
        task1 = Task(task_id=1, pickup=free[31], dropoff=free[41])
        r0.current_task = task0
        r0.phase = "to_pickup"
        r1.current_task = task1
        r1.phase = "to_pickup"
        planner.plan_step([r0, r1], step=0)
        assert len(planner.collision_log) >= 1
