"""
Shared pytest fixtures available to all test modules.
"""

import random
import pytest

from fleet_router.milestone1.grid import Grid
from fleet_router.milestone1.robot import Robot, Task
from fleet_router.milestone1.task_generator import TaskGenerator


@pytest.fixture(scope="session")
def small_grid():
    """A 12×12 connected grid with 10% obstacles; reused across test session."""
    rng = random.Random(0)
    return Grid(size=12, obstacle_fraction=0.10, rng=rng)


@pytest.fixture
def free_cells(small_grid):
    return small_grid.free_cells()


@pytest.fixture
def simple_task(free_cells):
    return Task(task_id=0, pickup=free_cells[5], dropoff=free_cells[20])


@pytest.fixture
def single_robot(free_cells):
    return Robot(robot_id=0, position=free_cells[0], priority=0)
