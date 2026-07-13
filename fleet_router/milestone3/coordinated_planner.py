"""
Milestone 3 – Coordinated Planner (Space-Time A*)
===================================================
Replaces the naive planner's reactive collision resolution with proactive
cooperative pathfinding via Prioritised Space-Time A*.

Algorithm outline (Prioritised Planning):
1. Sort robots by priority (highest first).
2. For each robot in that order:
   a. Clear that robot's previous reservations.
   b. Run space-time A* using the current reservation table as constraints.
   c. Reserve the new path in the table.
3. Since higher-priority robots reserve first, lower-priority robots
   automatically route around them.  No run-time collision detection needed
   for moves that follow a freshly planned path.

Trade-offs vs. true CBS (Conflict-Based Search):
- Prioritised Planning is O(R × cost_of_astar) — polynomial and fast.
- CBS finds globally optimal solutions but has exponential worst-case cost.
- For a warehouse simulator where sub-optimal paths are acceptable and speed
  matters, Prioritised Planning is the right engineering choice.

When replanning is triggered:
- A robot's task changes (new assignment, pickup reached, task completed).
- At each step, robots with empty paths get replanned.  Paths planned via
  space-time A* are typically consumed step-by-step without mid-flight
  replanning unless an upstream robot's task changes invalidate the table.

This means collisions should be extremely rare (essentially zero for a fleet
where no robot ever deviates from its planned path mid-execution), and
any remaining collisions come from task reassignment races.
"""

from __future__ import annotations

from fleet_router.milestone1.grid import Grid
from fleet_router.milestone1.robot import Robot, Task
from fleet_router.milestone3.reservation_table import ReservationTable
from fleet_router.milestone3.spacetime_astar import spacetime_astar


class CoordinatedPlanner:
    """
    Cooperative planner using space-time A* and a shared reservation table.
    Optionally accepts a congestion map for Milestone 5.
    """

    def __init__(
        self,
        grid: Grid,
        congestion_weight: float = 0.3,
        max_time_horizon: int = 200,
    ) -> None:
        self.grid = grid
        self.congestion_weight = congestion_weight
        self.max_time_horizon = max_time_horizon
        self.table = ReservationTable()
        self._congestion_map: dict[tuple[int, int], float] | None = None
        self._collision_log: list[dict] = []

    # ------------------------------------------------------------------
    # Planner protocol
    # ------------------------------------------------------------------

    def assign_tasks(
        self,
        robots: list[Robot],
        pending: list[Task],
        step: int,
    ) -> list[Task]:
        """
        Default FCFS assignment (will be overridden by the Milestone 4 optimizer
        when called from the combined planner, but this method provides a
        standalone fallback).
        """
        remaining = list(pending)
        for robot in sorted(robots, key=lambda r: r.priority, reverse=True):
            if robot.is_idle() and remaining:
                task = remaining.pop(0)
                task.assigned_at = step
                robot.current_task = task
                robot.phase = "to_pickup"
                robot.path = []
                # Clear old reservations so replanning can happen freely.
                self.table.clear(robot.robot_id)
        return remaining

    def plan_step(
        self,
        robots: list[Robot],
        step: int,
    ) -> int:
        """
        Replan robots that need new paths, in priority order.
        Returns the number of collision events (should be near zero).
        """
        # Collect robots that need replanning.
        to_replan = [r for r in robots if r.current_task is not None and not r.path]

        # Plan in priority order (highest first) so early reservations win.
        to_replan.sort(key=lambda r: r.priority, reverse=True)
        for robot in to_replan:
            self._replan(robot, step)

        # Detect residual collisions (should be rare).
        return self._check_collisions(robots, step)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def set_congestion_map(self, cmap: dict[tuple[int, int], float]) -> None:
        """Inject a congestion map (Milestone 5) before planning."""
        self._congestion_map = cmap

    def _replan(self, robot: Robot, step: int) -> None:
        """Run space-time A* for this robot and update the reservation table."""
        task = robot.current_task
        if task is None:
            return

        goal = task.pickup if robot.phase == "to_pickup" else task.dropoff

        # Clear old reservations so the robot doesn't block itself.
        self.table.clear(robot.robot_id)

        path = spacetime_astar(
            start=robot.position,
            goal=goal,
            start_time=step,
            grid=self.grid,
            table=self.table,
            robot_id=robot.robot_id,
            max_time_horizon=self.max_time_horizon,
            congestion_map=self._congestion_map,
            congestion_weight=self.congestion_weight,
        )

        if path is None:
            # Fallback: wait this step.  Next step we'll try again.
            path = []

        robot.path = path

        # Reserve: include current position at 'step' so others see where
        # this robot is right now as well as where it is going.
        full_trajectory = [robot.position] + path
        self.table.reserve(robot.robot_id, full_trajectory, step)

    def _check_collisions(self, robots: list[Robot], step: int) -> int:
        """
        Post-planning sanity check: detect actual same-cell conflicts.
        These should be very rare with space-time A*.  We log them but
        do NOT apply reactive resolution here — if they occur they indicate
        a table inconsistency (e.g., two robots replanned in the same step
        with stale table entries), and the next replan will fix it.
        """
        n_collisions = 0
        next_positions: dict[tuple[int, int], int] = {}
        for robot in robots:
            nxt = robot.path[0] if robot.path else robot.position
            if nxt in next_positions:
                self._collision_log.append({
                    "step": step,
                    "robot_id": robot.robot_id,
                    "other_robot_id": next_positions[nxt],
                    "kind": "residual_same_cell",
                    "cell": nxt,
                })
                n_collisions += 1
            else:
                next_positions[nxt] = robot.robot_id
        return n_collisions

    @property
    def collision_log(self) -> list[dict]:
        return list(self._collision_log)
