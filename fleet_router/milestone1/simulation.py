"""
Milestone 1 – Simulation Clock and Loop
========================================
The Simulation class owns the canonical clock and orchestrates the per-step
sequence: release tasks → assign tasks → plan paths → move robots → log.

Design decisions:
- The planner is injected at construction time (strategy pattern).  This lets
  us swap in the Milestone 2 naive planner, the Milestone 3 space-time planner,
  or a stub planner for unit tests without changing this file.
- We track 'pending_tasks' (released but not yet assigned) and 'active_tasks'
  (assigned, in progress) separately.  The assignment optimizer (Milestone 4)
  operates on the pending queue.
- Metrics are accumulated here and returned as a dict at the end, so the
  benchmark harness doesn't need to parse log lines.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Optional, Protocol

from fleet_router.milestone1.grid import Grid
from fleet_router.milestone1.robot import Robot, Task
from fleet_router.milestone1.task_generator import TaskGenerator


class Planner(Protocol):
    """Interface that any planner must satisfy."""

    def assign_tasks(
        self,
        robots: list[Robot],
        pending: list[Task],
        step: int,
    ) -> list[Task]:
        """Assign tasks from 'pending' to idle robots.  Return the tasks that
        were NOT assigned (still pending)."""
        ...

    def plan_step(
        self,
        robots: list[Robot],
        step: int,
    ) -> int:
        """Update robot paths for the current step.  Return the number of
        collision events detected/resolved during planning."""
        ...


@dataclass
class SimulationMetrics:
    """Everything we measure in a single run."""

    total_steps: int = 0
    tasks_completed: int = 0
    total_collisions: int = 0
    completion_times: list[int] = field(default_factory=list)
    planner_latencies_ms: list[float] = field(default_factory=list)

    @property
    def avg_completion_time(self) -> float:
        if not self.completion_times:
            return 0.0
        return sum(self.completion_times) / len(self.completion_times)

    @property
    def throughput_per_100(self) -> float:
        """Tasks completed per 100 simulation steps."""
        if self.total_steps == 0:
            return 0.0
        return self.tasks_completed / self.total_steps * 100

    @property
    def avg_planner_latency_ms(self) -> float:
        if not self.planner_latencies_ms:
            return 0.0
        return sum(self.planner_latencies_ms) / len(self.planner_latencies_ms)

    def to_dict(self) -> dict:
        return {
            "total_steps": self.total_steps,
            "tasks_completed": self.tasks_completed,
            "total_collisions": self.total_collisions,
            "avg_completion_time": round(self.avg_completion_time, 2),
            "throughput_per_100": round(self.throughput_per_100, 4),
            "avg_planner_latency_ms": round(self.avg_planner_latency_ms, 4),
            "makespan": self.total_steps,
        }


class Simulation:
    """Runs one trial of the warehouse simulation."""

    def __init__(
        self,
        grid: Grid,
        robots: list[Robot],
        task_gen: TaskGenerator,
        planner: "Planner",
        max_steps: int = 500,
    ) -> None:
        self.grid = grid
        self.robots = robots
        self.task_gen = task_gen
        self.planner = planner
        self.max_steps = max_steps
        self.step = 0
        self.metrics = SimulationMetrics()

        # Task queues
        self.pending_tasks: list[Task] = []
        self.completed_tasks: list[Task] = []

    def run(self) -> SimulationMetrics:
        """Execute the simulation loop and return collected metrics."""
        all_tasks = set(t.task_id for t in self.task_gen.all_tasks())

        while self.step < self.max_steps:
            # 1. Release tasks scheduled for this step.
            new_tasks = self.task_gen.tasks_at(self.step)
            self.pending_tasks.extend(new_tasks)

            # 2. Assign pending tasks to idle robots via the planner.
            t0 = time.perf_counter()
            self.pending_tasks = self.planner.assign_tasks(
                self.robots, self.pending_tasks, self.step
            )

            # 3. Plan/replan paths for all robots.
            collisions = self.planner.plan_step(self.robots, self.step)
            elapsed_ms = (time.perf_counter() - t0) * 1000
            self.metrics.planner_latencies_ms.append(elapsed_ms)
            self.metrics.total_collisions += collisions

            # 4. Move robots one step along their paths.
            self._move_robots()

            # 5. Check for task completions.
            self._check_completions()

            self.step += 1

            # Early exit only when there were tasks and all are done.
            if all_tasks and len(self.completed_tasks) == len(all_tasks):
                break

        self.metrics.total_steps = self.step
        return self.metrics

    def _move_robots(self) -> None:
        """Advance each robot one cell along its planned path."""
        for robot in self.robots:
            robot.step()

    def _check_completions(self) -> None:
        """Detect when a robot reaches its task's pickup or dropoff cell."""
        for robot in self.robots:
            task = robot.current_task
            if task is None:
                continue

            if robot.phase == "to_pickup" and robot.position == task.pickup:
                robot.phase = "to_dropoff"
                # Path will be (re)planned next step by the planner.
                robot.path = []

            elif robot.phase == "to_dropoff" and robot.position == task.dropoff:
                task.completed_at = self.step
                ct = task.completion_time
                if ct is not None:
                    self.metrics.completion_times.append(ct)
                self.metrics.tasks_completed += 1
                self.completed_tasks.append(task)
                robot.current_task = None
                robot.phase = "idle"
                robot.path = []
