"""Custom exceptions for LoopGuard."""

from __future__ import annotations

from typing import Any


class LoopGuardError(Exception):
    """Base exception for all LoopGuard errors."""

    def __init__(self, message: str, context: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.context = context or {}


class LoopDetectedError(LoopGuardError):
    """Raised when an infinite loop or cyclic pattern is detected.

    Attributes:
        cycle_length: Number of steps in the detected cycle.
        iteration: The iteration at which the loop was detected.
        pattern: Description of the detected pattern.
    """

    def __init__(
        self,
        message: str = "Infinite loop detected",
        *,
        cycle_length: int = 0,
        iteration: int = 0,
        pattern: str = "",
        context: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, context)
        self.cycle_length = cycle_length
        self.iteration = iteration
        self.pattern = pattern


class MaxIterationsError(LoopGuardError):
    """Raised when the maximum number of iterations is exceeded.

    Attributes:
        max_iterations: The configured iteration limit.
        current_iteration: The iteration count when the limit was hit.
    """

    def __init__(
        self,
        message: str = "Maximum iterations exceeded",
        *,
        max_iterations: int = 0,
        current_iteration: int = 0,
        context: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, context)
        self.max_iterations = max_iterations
        self.current_iteration = current_iteration


class BacktrackError(LoopGuardError):
    """Raised when backtracking fails.

    Attributes:
        snapshots_available: Number of snapshots available when backtrack was attempted.
        target_step: The step the backtracker tried to return to.
    """

    def __init__(
        self,
        message: str = "Backtracking failed",
        *,
        snapshots_available: int = 0,
        target_step: int | None = None,
        context: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, context)
        self.snapshots_available = snapshots_available
        self.target_step = target_step


class RecoveryError(LoopGuardError):
    """Raised when recovery from a detected loop fails.

    Attributes:
        recovery_mode: The recovery mode that was attempted.
        attempts: Number of recovery attempts made.
    """

    def __init__(
        self,
        message: str = "Recovery failed",
        *,
        recovery_mode: str = "",
        attempts: int = 0,
        context: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, context)
        self.recovery_mode = recovery_mode
        self.attempts = attempts


class StateSnapshotError(LoopGuardError):
    """Raised when a state snapshot cannot be created or restored.

    Attributes:
        operation: 'save' or 'restore' indicating which operation failed.
    """

    def __init__(
        self,
        message: str = "State snapshot operation failed",
        *,
        operation: str = "",
        context: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, context)
        self.operation = operation
