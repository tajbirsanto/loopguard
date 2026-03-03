"""Configuration for LoopGuard."""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import Any, Callable


class DetectionStrategy(enum.Enum):
    """Built-in loop detection strategies."""

    STATE_HASH = "state_hash"
    """Detect loops by hashing agent state and checking for repeated hashes."""

    OUTPUT_REPETITION = "output_repetition"
    """Detect loops by monitoring repeated identical outputs."""

    PROGRESS_STALL = "progress_stall"
    """Detect loops when a progress metric stops improving."""

    COMPOSITE = "composite"
    """Combine multiple strategies with configurable voting."""


class RecoveryMode(enum.Enum):
    """Recovery strategies when a loop is detected."""

    BACKTRACK = "backtrack"
    """Roll back to the last known good state and retry with perturbation."""

    RAISE = "raise"
    """Raise a LoopDetectedError exception."""

    FALLBACK = "fallback"
    """Call a user-defined fallback function."""

    CIRCUIT_BREAKER = "circuit_breaker"
    """Open a circuit breaker to prevent further calls for a cooldown period."""

    ESCALATE = "escalate"
    """Log the loop and escalate to an external handler / human-in-the-loop."""


@dataclass
class LoopGuardConfig:
    """Central configuration for a LoopGuard instance.

    Attributes:
        max_iterations: Hard upper limit on iterations before forced stop.
        detection_strategy: Which detection algorithm(s) to use.
        recovery_mode: What to do when a loop is detected.
        hash_window: Number of recent state hashes to retain for comparison.
        repetition_threshold: Number of identical consecutive outputs
            that trigger detection in OUTPUT_REPETITION mode.
        stall_window: Number of steps over which progress is measured.
        stall_tolerance: Minimum improvement required over stall_window
            steps; below this counts as stalled.
        max_backtrack_depth: Maximum number of snapshots to keep.
        backtrack_perturbation: Whether to apply perturbation after backtracking
            to avoid re-entering the same loop.
        cooldown_seconds: Cooldown period for CIRCUIT_BREAKER mode.
        max_recovery_attempts: Maximum recovery attempts before giving up.
        snapshot_serializer: Optional custom serializer for state snapshots.
        on_loop_detected: Optional callback invoked when a loop is detected.
        on_recovery: Optional callback invoked after a recovery attempt.
        verbose: Enable detailed logging.
    """

    # Iteration limits
    max_iterations: int = 1000

    # Detection
    detection_strategy: DetectionStrategy = DetectionStrategy.STATE_HASH
    hash_window: int = 50
    repetition_threshold: int = 3
    stall_window: int = 10
    stall_tolerance: float = 1e-6

    # Recovery
    recovery_mode: RecoveryMode = RecoveryMode.BACKTRACK
    max_recovery_attempts: int = 3
    cooldown_seconds: float = 60.0

    # Backtracking
    max_backtrack_depth: int = 20
    backtrack_perturbation: bool = True

    # Hooks
    snapshot_serializer: Callable[[Any], bytes] | None = None
    snapshot_deserializer: Callable[[bytes], Any] | None = None
    on_loop_detected: Callable[[dict[str, Any]], None] | None = None
    on_recovery: Callable[[dict[str, Any]], None] | None = None
    fallback_handler: Callable[[Any], Any] | None = None
    escalation_handler: Callable[[dict[str, Any]], None] | None = None

    # General
    verbose: bool = False

    # Composite strategy weights  (strategy -> weight)
    strategy_weights: dict[DetectionStrategy, float] = field(default_factory=dict)
    composite_threshold: float = 0.5

    def validate(self) -> list[str]:
        """Return a list of validation error messages (empty if valid)."""
        errors: list[str] = []
        if self.max_iterations < 1:
            errors.append("max_iterations must be >= 1")
        if self.hash_window < 1:
            errors.append("hash_window must be >= 1")
        if self.repetition_threshold < 2:
            errors.append("repetition_threshold must be >= 2")
        if self.stall_window < 2:
            errors.append("stall_window must be >= 2")
        if self.max_backtrack_depth < 1:
            errors.append("max_backtrack_depth must be >= 1")
        if self.max_recovery_attempts < 1:
            errors.append("max_recovery_attempts must be >= 1")
        if self.cooldown_seconds < 0:
            errors.append("cooldown_seconds must be >= 0")
        if (
            self.recovery_mode == RecoveryMode.FALLBACK
            and self.fallback_handler is None
        ):
            errors.append(
                "fallback_handler must be provided when recovery_mode is FALLBACK"
            )
        if (
            self.recovery_mode == RecoveryMode.ESCALATE
            and self.escalation_handler is None
        ):
            errors.append(
                "escalation_handler must be provided when recovery_mode is ESCALATE"
            )
        return errors
