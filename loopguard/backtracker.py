"""Backtracking engine for LoopGuard.

The Backtracker maintains a stack of state snapshots and can restore
the agent to a previous checkpoint when a loop is detected.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from loopguard.exceptions import BacktrackError, StateSnapshotError
from loopguard.utils import deep_copy

logger = logging.getLogger("loopguard.backtracker")


@dataclass
class Snapshot:
    """An immutable snapshot of agent state.

    Attributes:
        step: The step number when this snapshot was taken.
        state: Deep copy of the agent state.
        timestamp: When the snapshot was taken.
        metadata: Arbitrary data (e.g., action that led here).
    """

    step: int
    state: Any
    timestamp: float = field(default_factory=time.time)
    metadata: dict[str, Any] = field(default_factory=dict)


class Backtracker:
    """Manages state snapshots for backtracking.

    Parameters:
        max_depth: Maximum number of snapshots to keep.
        serializer: Optional function to serialise state for storage.
        deserializer: Optional function to restore state from stored form.
    """

    def __init__(
        self,
        max_depth: int = 20,
        serializer: Callable[[Any], bytes] | None = None,
        deserializer: Callable[[bytes], Any] | None = None,
    ) -> None:
        self._max_depth = max_depth
        self._serializer = serializer
        self._deserializer = deserializer
        self._snapshots: list[Snapshot] = []
        self._rollback_count: int = 0

    # -- Snapshot management ------------------------------------------------

    def checkpoint(
        self,
        step: int,
        state: Any,
        metadata: dict[str, Any] | None = None,
    ) -> Snapshot:
        """Save a snapshot of the current state.

        Parameters:
            step: Current step number.
            state: Agent state to snapshot.
            metadata: Optional metadata to attach.

        Returns:
            The created ``Snapshot``.
        """
        try:
            stored = self._encode(state)
        except Exception as exc:
            raise StateSnapshotError(
                f"Failed to snapshot state at step {step}: {exc}",
                operation="save",
            ) from exc

        snap = Snapshot(step=step, state=stored, metadata=metadata or {})
        self._snapshots.append(snap)

        # Trim oldest if over limit
        while len(self._snapshots) > self._max_depth:
            self._snapshots.pop(0)

        logger.debug("Checkpoint saved at step %d (%d stored)", step, len(self._snapshots))
        return snap

    def rollback(self, steps_back: int = 1) -> tuple[Snapshot, Any]:
        """Roll back to a previous snapshot.

        Parameters:
            steps_back: How many snapshots to rewind (1 = most recent).

        Returns:
            A tuple of (Snapshot, restored_state).

        Raises:
            BacktrackError: If there are not enough snapshots.
        """
        if steps_back < 1:
            raise BacktrackError(
                "steps_back must be >= 1",
                snapshots_available=len(self._snapshots),
            )
        if steps_back > len(self._snapshots):
            raise BacktrackError(
                f"Cannot roll back {steps_back} steps; only "
                f"{len(self._snapshots)} snapshots available",
                snapshots_available=len(self._snapshots),
                target_step=steps_back,
            )

        # Remove everything after the target
        target_index = len(self._snapshots) - steps_back
        snap = self._snapshots[target_index]
        self._snapshots = self._snapshots[:target_index]

        try:
            restored = self._decode(snap.state)
        except Exception as exc:
            raise StateSnapshotError(
                f"Failed to restore state from step {snap.step}: {exc}",
                operation="restore",
            ) from exc

        self._rollback_count += 1
        logger.info(
            "Rolled back to step %d (rollback #%d)",
            snap.step,
            self._rollback_count,
        )
        return snap, restored

    def rollback_to_step(self, target_step: int) -> tuple[Snapshot, Any]:
        """Roll back to the snapshot at (or just before) a specific step.

        Raises:
            BacktrackError: If no suitable snapshot exists.
        """
        for i in reversed(range(len(self._snapshots))):
            if self._snapshots[i].step <= target_step:
                steps_back = len(self._snapshots) - i
                return self.rollback(steps_back)

        raise BacktrackError(
            f"No snapshot found at or before step {target_step}",
            snapshots_available=len(self._snapshots),
            target_step=target_step,
        )

    # -- Queries ------------------------------------------------------------

    @property
    def depth(self) -> int:
        """Number of snapshots currently stored."""
        return len(self._snapshots)

    @property
    def rollback_count(self) -> int:
        """Total number of rollbacks performed."""
        return self._rollback_count

    @property
    def snapshots(self) -> list[Snapshot]:
        """Read-only view of stored snapshots."""
        return list(self._snapshots)

    def clear(self) -> None:
        """Remove all snapshots."""
        self._snapshots.clear()

    # -- Internal -----------------------------------------------------------

    def _encode(self, state: Any) -> Any:
        if self._serializer:
            return self._serializer(state)
        return deep_copy(state)

    def _decode(self, stored: Any) -> Any:
        if self._deserializer:
            return self._deserializer(stored)
        return deep_copy(stored)
