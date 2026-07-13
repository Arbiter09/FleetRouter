"""
Unit tests for Milestone 3: ReservationTable and space-time A*.
"""

import random

import pytest

from fleet_router.milestone1.grid import Grid
from fleet_router.milestone1.robot import Robot, Task
from fleet_router.milestone3.reservation_table import ReservationTable
from fleet_router.milestone3.spacetime_astar import spacetime_astar
from fleet_router.milestone3.coordinated_planner import CoordinatedPlanner


# ── Reservation table tests ───────────────────────────────────────────────────

class TestReservationTable:

    def test_reserve_and_check(self):
        table = ReservationTable()
        table.reserve(robot_id=0, path=[(0, 0), (0, 1), (0, 2)], start_time=0)
        assert table.is_reserved(0, 1, 1, exclude_robot=-1)
        assert not table.is_reserved(0, 1, 1, exclude_robot=0)

    def test_clear_removes_slots(self):
        table = ReservationTable()
        table.reserve(0, [(1, 1), (1, 2)], start_time=5)
        table.clear(0)
        assert not table.is_reserved(1, 1, 5)
        assert not table.is_reserved(1, 2, 6)

    def test_two_robots_no_cross_interference(self):
        table = ReservationTable()
        table.reserve(0, [(0, 0), (0, 1)], start_time=0)
        table.reserve(1, [(1, 0), (1, 1)], start_time=0)
        # Robot 0 does not block itself.
        assert not table.is_reserved(0, 0, 0, exclude_robot=0)
        # Robot 1's path does not block robot 0's path cells.
        assert not table.is_reserved(0, 1, 1, exclude_robot=0)  # Robot 0's own cell.

    def test_re_reserve_replaces(self):
        table = ReservationTable()
        table.reserve(0, [(0, 0), (0, 1), (0, 2)], start_time=0)
        # Re-reserve with a different path.
        table.reserve(0, [(5, 5), (5, 6)], start_time=10)
        # Old slots must be gone.
        assert not table.is_reserved(0, 1, 1)
        # New slots must be present.
        assert table.is_reserved(5, 5, 10, exclude_robot=-1)


# ── Space-time A* tests ───────────────────────────────────────────────────────

class TestSpacetimeAstar:

    def _make_grid(self, seed=0):
        return Grid(size=15, obstacle_fraction=0.10, rng=random.Random(seed))

    def test_same_cell_returns_empty(self):
        grid = self._make_grid()
        table = ReservationTable()
        path = spacetime_astar((0, 0), (0, 0), 0, grid, table, robot_id=0)
        assert path == []

    def test_finds_path_without_constraints(self):
        grid = self._make_grid()
        table = ReservationTable()
        free = grid.free_cells()
        path = spacetime_astar(free[0], free[-1], 0, grid, table, robot_id=0)
        assert path is not None and len(path) > 0

    def test_path_avoids_reserved_cell(self):
        """If the direct route passes through a reserved cell, A* must detour."""
        grid = Grid(size=10, obstacle_fraction=0.0, rng=random.Random(1))
        # On a fully open grid, start=(0,0) goal=(0,9) — the direct path goes
        # along row 0.  Block (0,3) at t=3.
        table = ReservationTable()
        table.reserve(99, [(0, 3)], start_time=3)

        path = spacetime_astar((0, 0), (0, 9), 0, grid, table, robot_id=0)
        assert path is not None
        # Check that the robot is NOT at (0,3) at time step 3 (offset 3).
        if len(path) >= 3:
            assert path[2] != (0, 3), "Path went through reserved cell at t=3"

    def test_two_robots_no_same_cell(self):
        """Plan two robots that would otherwise collide; verify no shared cell+time."""
        grid = Grid(size=10, obstacle_fraction=0.0, rng=random.Random(2))
        table = ReservationTable()
        free = grid.free_cells()

        # Robot 0: (0,0) → (9,9)
        path0 = spacetime_astar((0, 0), (9, 9), 0, grid, table, robot_id=0)
        table.reserve(0, [(0, 0)] + path0, start_time=0)

        # Robot 1: (9,0) → (0,9) — likely crosses the same cells as robot 0.
        path1 = spacetime_astar((9, 0), (0, 9), 0, grid, table, robot_id=1)
        table.reserve(1, [(9, 0)] + path1, start_time=0)

        # Build (cell, time) sets for each robot.
        traj0 = {(r, c, 0 + i) for i, (r, c) in enumerate([(0, 0)] + path0)}
        traj1 = {(r, c, 0 + i) for i, (r, c) in enumerate([(9, 0)] + path1)}
        conflicts = traj0 & traj1
        assert len(conflicts) == 0, f"Space-time conflicts: {conflicts}"


# ── Coordinated planner integration ──────────────────────────────────────────

class TestCoordinatedPlanner:

    def test_planner_assigns_and_plans(self):
        rng = random.Random(10)
        grid = Grid(size=15, rng=rng)
        free = grid.free_cells()
        robot = Robot(robot_id=0, position=free[0], priority=0)
        planner = CoordinatedPlanner(grid)
        task = Task(task_id=0, pickup=free[20], dropoff=free[40])
        remaining = planner.assign_tasks([robot], [task], step=0)
        assert remaining == []
        planner.plan_step([robot], step=0)
        assert len(robot.path) > 0

    def test_two_robots_near_zero_collisions(self):
        """With coordinated planning, two robots should have 0 collisions."""
        rng = random.Random(42)
        grid = Grid(size=15, rng=rng)
        free = grid.free_cells()
        r0 = Robot(robot_id=0, position=free[0], priority=1)
        r1 = Robot(robot_id=1, position=free[1], priority=0)
        planner = CoordinatedPlanner(grid)
        task0 = Task(task_id=0, pickup=free[30], dropoff=free[50])
        task1 = Task(task_id=1, pickup=free[31], dropoff=free[51])
        planner.assign_tasks([r0, r1], [task0, task1], step=0)
        total_collisions = 0
        for step in range(30):
            total_collisions += planner.plan_step([r0, r1], step)
            r0.step()
            r1.step()
        assert total_collisions == 0, f"Expected 0 collisions, got {total_collisions}"
