"""
Unit tests for Milestone 5: congestion tracker and planner.
"""

import random
import pytest

from fleet_router.milestone5.congestion import CongestionTracker
from fleet_router.milestone5.congestion_planner import CongestionAwarePlanner
from fleet_router.milestone1.grid import Grid
from fleet_router.milestone1.robot import Robot, Task


class TestCongestionTracker:

    def test_empty_map_returns_empty(self):
        tracker = CongestionTracker(grid_size=10, window=5, n_robots=3)
        assert tracker.congestion_map() == {}

    def test_single_position_recorded(self):
        tracker = CongestionTracker(grid_size=10, window=5, n_robots=1)
        tracker.record_step([(3, 4)])
        cmap = tracker.congestion_map()
        assert (3, 4) in cmap
        assert 0.0 < cmap[(3, 4)] <= 1.0

    def test_score_bounded_01(self):
        tracker = CongestionTracker(grid_size=10, window=5, n_robots=2)
        for _ in range(20):
            tracker.record_step([(0, 0), (0, 1)])
        cmap = tracker.congestion_map()
        for v in cmap.values():
            assert 0.0 <= v <= 1.0

    def test_window_evicts_old_entries(self):
        """After window steps, the oldest occupations should be evicted."""
        tracker = CongestionTracker(grid_size=10, window=3, n_robots=1)
        tracker.record_step([(0, 0)])
        tracker.record_step([(1, 1)])
        tracker.record_step([(2, 2)])
        # Window is now full: (0,0) is at index 0 and will be evicted next.
        tracker.record_step([(3, 3)])
        cmap = tracker.congestion_map()
        # (0,0) should have been evicted and its count dropped to 0.
        assert (0, 0) not in cmap, "(0,0) should have been evicted after window=3"

    def test_frequently_visited_cell_has_higher_score(self):
        tracker = CongestionTracker(grid_size=10, window=10, n_robots=2)
        # Visit (0,0) every step, (5,5) only once.
        for _ in range(10):
            tracker.record_step([(0, 0)])
        tracker.record_step([(5, 5)])
        cmap = tracker.congestion_map()
        assert cmap.get((0, 0), 0) >= cmap.get((5, 5), 0)


class TestCongestionAwarePlanner:

    def test_planner_runs_without_error(self):
        rng = random.Random(20)
        grid = Grid(size=15, rng=rng)
        free = grid.free_cells()
        robots = [Robot(robot_id=i, position=free[i * 5], priority=i)
                  for i in range(4)]
        planner = CongestionAwarePlanner(grid=grid, n_robots=4)
        tasks = [Task(task_id=j, pickup=free[j * 10 + 3], dropoff=free[j * 10 + 8])
                 for j in range(4)]
        remaining = planner.assign_tasks(robots, tasks, step=0)
        assert remaining == []
        collisions = planner.plan_step(robots, step=0)
        assert collisions >= 0
        # Simulate a few steps.
        for step in range(1, 10):
            for r in robots:
                r.step()
            planner.update_congestion(robots)
            planner.plan_step(robots, step)
