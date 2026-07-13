"""
Milestone 1 – Task Generator
=============================
Produces a stream of pickup→dropoff tasks at configurable rates.

Design decisions:
- Tasks are generated ahead of time for the whole simulation horizon so that
  the benchmark harness can use a fixed seed and get deterministic task
  sequences regardless of the planner being tested.  Both planners in
  Milestones 2 and 3 receive exactly the same task stream.
- Tasks always land on free cells; we sample from the grid's free-cell list
  and reject samples where pickup == dropoff (trivial task) or pickup ==
  dropoff (same spot).
- 'batch_interval' controls how often a batch of new tasks enters the queue.
  This lets us test the assignment optimizer (Milestone 4) which only fires
  when at least one robot is idle and tasks are waiting.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import List

from fleet_router.milestone1.robot import Task


@dataclass
class TaskGenerator:
    """Generates tasks for a simulation run."""

    free_cells: list[tuple[int, int]]
    n_tasks: int = 100           # Total tasks to generate for the whole run.
    batch_interval: int = 5      # New tasks arrive every this many steps.
    batch_size: int = 3          # How many tasks arrive each batch.
    rng: random.Random = field(default_factory=random.Random)

    # Internal state
    _all_tasks: list[Task] = field(default_factory=list, init=False)
    _release_schedule: dict[int, list[Task]] = field(default_factory=dict, init=False)
    _next_id: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        self._build_schedule()

    def _build_schedule(self) -> None:
        """Pre-generate all tasks and record which step each one is released."""
        n_batches = -(-self.n_tasks // self.batch_size)  # Ceiling division.
        task_id = 0
        for batch_idx in range(n_batches):
            release_step = batch_idx * self.batch_interval
            batch: list[Task] = []
            for _ in range(self.batch_size):
                if task_id >= self.n_tasks:
                    break
                pickup, dropoff = self._sample_pair()
                task = Task(
                    task_id=task_id,
                    pickup=pickup,
                    dropoff=dropoff,
                    created_at=release_step,
                )
                batch.append(task)
                self._all_tasks.append(task)
                task_id += 1
            if batch:
                self._release_schedule[release_step] = batch

        self._next_id = task_id

    def _sample_pair(self) -> tuple[tuple[int, int], tuple[int, int]]:
        """Sample a pickup and dropoff that are distinct free cells."""
        while True:
            pickup = self.rng.choice(self.free_cells)
            dropoff = self.rng.choice(self.free_cells)
            if pickup != dropoff:
                return pickup, dropoff

    def tasks_at(self, step: int) -> list[Task]:
        """Return the tasks released at this simulation step (may be empty)."""
        return self._release_schedule.get(step, [])

    def all_tasks(self) -> list[Task]:
        """Return all pre-generated tasks (for analysis)."""
        return list(self._all_tasks)

    def __repr__(self) -> str:
        return (
            f"TaskGenerator(n_tasks={self.n_tasks}, "
            f"batch_interval={self.batch_interval}, batch_size={self.batch_size})"
        )
