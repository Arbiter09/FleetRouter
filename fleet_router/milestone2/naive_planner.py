"""
Milestone 2 – Naive (Baseline) Planner
=======================================
Each robot independently plans the shortest static-grid path to its next
waypoint (pickup or dropoff) using A*, with no awareness of other robots.

Collision handling:
- After all paths are computed for a step, we detect position conflicts:
  1. Same-cell conflict: two robots plan to occupy the same cell at the
     same time step.
  2. Swap conflict: robot A plans A→B and robot B plans B→A simultaneously
     (they would pass through each other).
- Resolution: the lower-priority robot's *next* move is suppressed (it waits
  in place for one step and its path is re-planned from its current position
  on the following step).  This is deliberately naive: it does not look ahead,
  so the same pair can collide again on subsequent steps.

Why keep this naive?
- Milestone 2 is the baseline.  If we make it clever we blur the comparison
  with Milestone 3.  The honest baseline has real, repeatable collisions.

Computational note:
- One A* call per robot per path (re-planned when target changes or a
  collision is detected).  O(R × N² log N) per simulation step in the
  worst case; in practice paths are reused until a collision or task change.
"""

from __future__ import annotations

from fleet_router.milestone1.grid import Grid
from fleet_router.milestone1.robot import Robot, Task
from fleet_router.milestone2.astar import astar


class NaivePlanner:
    """
    Baseline planner: independent A* per robot, reactive collision avoidance.
    """

    def __init__(self, grid: Grid) -> None:
        self.grid = grid
        self._collision_log: list[dict] = []

    # ------------------------------------------------------------------
    # Planner protocol implementation
    # ------------------------------------------------------------------

    def assign_tasks(
        self,
        robots: list[Robot],
        pending: list[Task],
        step: int,
    ) -> list[Task]:
        """
        Assign the first available task to each idle robot (FCFS order).
        FCFS is deliberately chosen for the baseline because it requires no
        global knowledge: each idle robot just grabs the next task in line.
        This is a common real-world fallback and makes a fair strawman.
        """
        remaining: list[Task] = list(pending)
        for robot in robots:
            if robot.is_idle() and remaining:
                task = remaining.pop(0)
                task.assigned_at = step
                robot.current_task = task
                robot.phase = "to_pickup"
                robot.path = []  # Will be planned in plan_step.
        return remaining

    def plan_step(
        self,
        robots: list[Robot],
        step: int,
    ) -> int:
        """
        For each robot that needs a new path, run static A*.
        Then detect and reactively resolve collisions.
        Returns the count of collision events detected this step.
        """
        # 1. Re-plan any robot whose path is empty (just got a task, reached
        #    pickup, or had its path cleared by a collision last step).
        for robot in robots:
            if robot.current_task is not None and not robot.path:
                self._plan_path(robot)

        # 2. Detect and resolve collisions among the *next* planned moves.
        return self._resolve_collisions(robots, step)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _plan_path(self, robot: Robot) -> None:
        """Set robot.path using static A* toward the current waypoint."""
        task = robot.current_task
        if task is None:
            return

        goal = task.pickup if robot.phase == "to_pickup" else task.dropoff
        path = astar(robot.position, goal, self.grid.neighbors)
        # If A* returns None (shouldn't happen on a connected grid), stay put.
        robot.path = path if path is not None else []

    def _resolve_collisions(self, robots: list[Robot], step: int) -> int:
        """
        Detect same-cell and swap conflicts for the upcoming move.
        Lower-priority robot waits (path cleared, it will replan next step).
        Returns the total number of collision events found.
        """
        n_collisions = 0

        # Build map: next_position → list of robots planning to go there.
        next_pos: dict[tuple[int, int], list[Robot]] = {}
        for robot in robots:
            nxt = robot.path[0] if robot.path else robot.position
            next_pos.setdefault(nxt, []).append(robot)

        # --- Same-cell conflicts ---
        for cell, occupants in next_pos.items():
            if len(occupants) > 1:
                # Sort by priority; highest priority robot keeps its move.
                occupants_sorted = sorted(occupants, key=lambda r: r.priority, reverse=True)
                for loser in occupants_sorted[1:]:
                    self._force_wait(loser, step, "same_cell", cell)
                    n_collisions += 1

        # --- Swap conflicts ---
        # Robot A goes A_pos→A_next and Robot B goes B_pos→B_next where
        # A_next == B_pos and B_next == A_pos.
        pos_to_robot: dict[tuple[int, int], Robot] = {r.position: r for r in robots}
        for robot in robots:
            if not robot.path:
                continue
            nxt = robot.path[0]
            # Is there a robot currently at 'nxt' that wants to come here?
            other = pos_to_robot.get(nxt)
            if other and other is not robot and other.path and other.path[0] == robot.position:
                # Head-on swap: lower priority waits.
                loser = robot if robot.priority < other.priority else other
                if loser.path:  # Might have already been cleared.
                    self._force_wait(loser, step, "swap", (robot.position, nxt))
                    n_collisions += 1

        return n_collisions

    def _force_wait(self, robot: Robot, step: int, kind: str, detail) -> None:
        """Clear a robot's next move (it stays put this step)."""
        robot.path = []  # Will replan from current position next step.
        robot.collision_waits += 1
        self._collision_log.append({
            "step": step,
            "robot_id": robot.robot_id,
            "kind": kind,
            "detail": str(detail),
        })

    @property
    def collision_log(self) -> list[dict]:
        return list(self._collision_log)
