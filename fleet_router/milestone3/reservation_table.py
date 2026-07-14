"""
Milestone 3 – Reservation Table
================================
A shared data structure that records which (cell, time) slots have been
claimed by already-planned robots.

Why this is the core data structure for cooperative pathfinding:
- In the naive planner (Milestone 2), robots do not communicate: robot A
  plans a path not knowing robot B is heading to the same cell at the same
  time, leading to reactive collision resolution after the fact.
- The reservation table flips this: robot B first checks which (cell, time)
  slots are already reserved by A, then plans around them proactively.
  This moves collision avoidance from O(step) to O(planning), eliminating
  the majority of run-time collisions.

Memory:  O(R × path_length) slots, which is O(R × N) in the worst case.
For 40 robots on a 30×30 grid that is < 10,000 entries — negligible.

Thread safety: not guaranteed.  The simulation runs single-threaded, so
there is no concurrent modification.  If parallelised planning is added
later, this class would need a lock or a copy-on-write strategy.
"""

from __future__ import annotations

from collections import defaultdict


class ReservationTable:
    """
    Tracks (cell, time) reservations across all robots.

    Entries are stored as two indices:
        _cell_time[(row, col, t)] = robot_id
        _robot_slots[robot_id]    = list of (row, col, t) reserved by that robot

    The second index lets us efficiently clear all reservations for a given
    robot when it gets a new task and needs to replan.
    """

    def __init__(self) -> None:
        self._cell_time: dict[tuple[int, int, int], int] = {}
        self._robot_slots: dict[int, list[tuple[int, int, int]]] = defaultdict(list)

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------

    def reserve(self, robot_id: int, path: list[tuple[int, int]], start_time: int) -> None:
        """
        Reserve all (cell, time) slots along the given path for robot_id.

        Parameters
        ----------
        path:
            Sequence of cells INCLUDING the robot's starting position
            (i.e. the full planned trajectory from current cell forward).
        start_time:
            The simulation step corresponding to path[0].
        """
        self.clear(robot_id)
        for offset, cell in enumerate(path):
            slot = (cell[0], cell[1], start_time + offset)
            self._cell_time[slot] = robot_id
            self._robot_slots[robot_id].append(slot)

    def clear(self, robot_id: int) -> None:
        """Remove all reservations belonging to robot_id."""
        for slot in self._robot_slots.pop(robot_id, []):
            self._cell_time.pop(slot, None)

    def is_reserved(self, row: int, col: int, t: int, exclude_robot: int = -1) -> bool:
        """
        Return True if (row, col, t) is reserved by any robot other than
        exclude_robot.

        The exclude_robot argument lets a robot check whether a slot it might
        want to occupy is blocked by someone else — without counting its own
        current reservation as a conflict.
        """
        slot = (row, col, t)
        occupant = self._cell_time.get(slot)
        return occupant is not None and occupant != exclude_robot

    def is_swap_conflict(
        self,
        row_a: int, col_a: int,
        row_b: int, col_b: int,
        t: int,
        robot_id: int,
    ) -> bool:
        """
        Detect a swap conflict: at time t, robot_id is at (row_a, col_a) and
        wants to move to (row_b, col_b), but another robot has reserved
        (row_a, col_a) at time t+1 while currently being at (row_b, col_b) at t.

        This catches head-on collisions proactively during path planning.
        """
        # The slot that would represent the other robot's incoming position.
        incoming_slot = (row_a, col_a, t + 1)
        occupant = self._cell_time.get(incoming_slot)
        if occupant is None or occupant == robot_id:
            return False
        # Verify that occupant is actually at (row_b, col_b) at time t.
        occupant_at_t = self._cell_time.get((row_b, col_b, t))
        return occupant_at_t == occupant

    def occupied_at(self, t: int) -> set[tuple[int, int]]:
        """Return the set of cells reserved at time t (for debugging/visualisation)."""
        return {(r, c) for (r, c, ts), _ in self._cell_time.items() if ts == t}

    def n_slots(self) -> int:
        """Total number of reserved (cell, time) slots across all robots."""
        return len(self._cell_time)

    def robots_with_reservations(self) -> set[int]:
        """Set of robot IDs that currently have at least one reservation."""
        return set(self._robot_slots.keys())
