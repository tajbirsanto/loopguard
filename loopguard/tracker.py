"""Execution state tracker for LoopGuard.

The StateTracker records every step of an agent's execution, maintaining
a bounded history of states, outputs, and metadata that detection
strategies can inspect.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from loopguard.utils import state_hash


@dataclass
class ExecutionTrace:
    """A single recorded step in the agent's execution.

    Attributes:
        step: Monotonically increasing step counter.
        state_hash: SHA-256 hash of the agent state at this step.
        output: The output / action produced at this step.
        timestamp: Wall-clock time of the step.
        metadata: Arbitrary extra data attached by the user or strategies.
        progress_metric: Optional scalar indicating forward progress.
    """

    step: int
    state_hash: str
    output: Any = None
    timestamp: float = field(default_factory=time.time)
    metadata: dict[str, Any] = field(default_factory=dict)
    progress_metric: float | None = None


class StateTracker:
    """Records and queries the execution history of an agent.

    Parameters:
        window_size: Maximum number of traces to retain.
        serializer: Optional custom serializer passed to ``state_hash``.
    """

    def __init__(
        self,
        window_size: int = 50,
        serializer: Any | None = None,
    ) -> None:
        self._window_size = window_size
        self._serializer = serializer
        self._traces: list[ExecutionTrace] = []
        self._step_counter: int = 0
        self._hash_counts: dict[str, int] = {}

    # -- Recording ----------------------------------------------------------

    def record(
        self,
        state: Any,
        output: Any = None,
        progress_metric: float | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ExecutionTrace:
        """Record a new execution step.

        Parameters:
            state: The current agent state (will be hashed).
            output: The action or output produced.
            progress_metric: Optional scalar progress indicator.
            metadata: Extra data to store with the trace.

        Returns:
            The newly created ``ExecutionTrace``.
        """
        h = state_hash(state, serializer=self._serializer)
        trace = ExecutionTrace(
            step=self._step_counter,
            state_hash=h,
            output=output,
            progress_metric=progress_metric,
            metadata=metadata or {},
        )
        self._traces.append(trace)
        self._hash_counts[h] = self._hash_counts.get(h, 0) + 1
        self._step_counter += 1

        # Enforce window
        if len(self._traces) > self._window_size:
            removed = self._traces.pop(0)
            old_h = removed.state_hash
            self._hash_counts[old_h] -= 1
            if self._hash_counts[old_h] <= 0:
                del self._hash_counts[old_h]

        return trace

    # -- Queries ------------------------------------------------------------

    @property
    def step_count(self) -> int:
        """Total number of steps recorded (including evicted ones)."""
        return self._step_counter

    @property
    def traces(self) -> list[ExecutionTrace]:
        """Current window of execution traces."""
        return list(self._traces)

    @property
    def last_trace(self) -> ExecutionTrace | None:
        """The most recently recorded trace, or None."""
        return self._traces[-1] if self._traces else None

    def get_hash_frequency(self, state_hash_value: str) -> int:
        """Return how many times a given hash appears in the current window."""
        return self._hash_counts.get(state_hash_value, 0)

    def get_recent_outputs(self, n: int) -> list[Any]:
        """Return the last *n* outputs."""
        return [t.output for t in self._traces[-n:]]

    def get_recent_progress(self, n: int) -> list[float | None]:
        """Return the last *n* progress metric values."""
        return [t.progress_metric for t in self._traces[-n:]]

    def has_repeated_hash(self) -> bool:
        """Return True if any state hash appears more than once in the window."""
        return any(v > 1 for v in self._hash_counts.values())

    def get_repeated_hashes(self) -> dict[str, int]:
        """Return hashes that appear more than once with their counts."""
        return {h: c for h, c in self._hash_counts.items() if c > 1}

    def clear(self) -> None:
        """Reset the tracker."""
        self._traces.clear()
        self._hash_counts.clear()
        self._step_counter = 0
