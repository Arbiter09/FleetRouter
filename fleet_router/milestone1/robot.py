"""
Milestone 1 – Robot state
=========================
A Robot is a pure data container: its position, its currently assigned task,
and a log of the path it has traversed so far.

Design decision:
- Robots have no planning logic of their own in this module.  Planning is
  deliberately separated into the Milestone 2/3 planner modules so that we
  can swap strategies without touching robot state.  This is a classic
  separation-of-concerns pattern.
- The 'priority' field is set at construction time and is stable for the
  lifetime of the simulation.  The baseline planner (Milestone 2) uses it
  to decide which robot waits when a collision occurs: lower numeric priority
  gives way to higher.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Task:
    """A single pickup→dropoff job for one robot."""

    task_id: int
    pickup: tuple[int, int]
    dropoff: tuple[int, int]
    created_at: int = 0       # Simulation step at which the task appeared.
    assigned_at: int = -1     # Step at which a robot claimed it.
    completed_at: int = -1    # Step at which the robot reached dropoff.

    @property
    def completion_time(self) -> Optional[int]:
        """Steps from creation to completion, or None if not yet done."""
        if self.completed_at < 0:
            return None
        return self.completed_at - self.created_at


@dataclass
class Robot:
    """Mutable state of a single warehouse robot."""

    robot_id: int
    position: tuple[int, int]   # (row, col) current cell.
    priority: int = 0           # Lower number = lower priority (gives way first).

    # Path currently being followed (list of (row,col) positions, excluding
    # current position, in order of travel).
    path: list[tuple[int, int]] = field(default_factory=list)

    current_task: Optional[Task] = None
    phase: str = "idle"         # "idle" | "to_pickup" | "to_dropoff"

    # Full position history for visualisation and heatmaps.
    history: list[tuple[int, int]] = field(default_factory=list)

    # Count of times this robot was forced to wait due to a collision.
    collision_waits: int = 0

    def __post_init__(self) -> None:
        self.history.append(self.position)

    def step(self) -> None:
        """Advance the robot one cell along its planned path, or stay put.
        Called by the simulation loop after the planner has set self.path."""
        if self.path:
            self.position = self.path.pop(0)
        self.history.append(self.position)

    def is_idle(self) -> bool:
        return self.phase == "idle"

    def __repr__(self) -> str:
        return (
            f"Robot(id={self.robot_id}, pos={self.position}, "
            f"phase={self.phase}, task={self.current_task and self.current_task.task_id})"
        )
