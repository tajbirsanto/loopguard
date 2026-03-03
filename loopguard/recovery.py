"""Recovery manager for LoopGuard.

Handles what happens after a loop is detected: backtracking, circuit
breaking, fallback delegation, or escalation.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from loopguard.backtracker import Backtracker
from loopguard.config import LoopGuardConfig, RecoveryMode
from loopguard.exceptions import LoopDetectedError, RecoveryError
from loopguard.strategies import DetectionResult

logger = logging.getLogger("loopguard.recovery")


@dataclass
class RecoveryResult:
    """Outcome of a recovery attempt.

    Attributes:
        recovered: Whether recovery succeeded.
        mode: The recovery mode that was used.
        restored_state: The state after recovery (if applicable).
        attempts: Number of recovery attempts consumed.
        message: Human-readable summary.
        metadata: Extra information.
    """

    recovered: bool = False
    mode: str = ""
    restored_state: Any = None
    attempts: int = 0
    message: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


class RecoveryManager:
    """Orchestrates recovery after loop detection.

    Parameters:
        config: LoopGuard configuration.
        backtracker: Backtracker instance for state rollback.
    """

    def __init__(
        self,
        config: LoopGuardConfig,
        backtracker: Backtracker,
    ) -> None:
        self._config = config
        self._backtracker = backtracker
        self._recovery_attempts = 0
        self._circuit_open = False
        self._circuit_opened_at: float = 0.0

    # -- Public API ---------------------------------------------------------

    def recover(
        self,
        detection: DetectionResult,
        current_state: Any = None,
    ) -> RecoveryResult:
        """Attempt recovery based on detection result and config mode.

        Parameters:
            detection: The detection result that triggered recovery.
            current_state: The current agent state (used by some modes).

        Returns:
            A ``RecoveryResult`` describing the outcome.

        Raises:
            LoopDetectedError: In RAISE mode.
            RecoveryError: When recovery fails after max attempts.
        """
        self._recovery_attempts += 1
        mode = self._config.recovery_mode

        if self._recovery_attempts > self._config.max_recovery_attempts:
            raise RecoveryError(
                f"Exceeded max recovery attempts ({self._config.max_recovery_attempts})",
                recovery_mode=mode.value,
                attempts=self._recovery_attempts,
            )

        # Fire hook
        if self._config.on_loop_detected:
            self._config.on_loop_detected(
                {
                    "detection": detection,
                    "attempt": self._recovery_attempts,
                    "mode": mode.value,
                }
            )

        result = self._dispatch(mode, detection, current_state)

        # Fire recovery hook
        if self._config.on_recovery:
            self._config.on_recovery(
                {
                    "result": result,
                    "attempt": self._recovery_attempts,
                }
            )

        return result

    @property
    def recovery_attempts(self) -> int:
        return self._recovery_attempts

    @property
    def circuit_open(self) -> bool:
        """Whether the circuit breaker is currently open."""
        if self._circuit_open:
            elapsed = time.time() - self._circuit_opened_at
            if elapsed >= self._config.cooldown_seconds:
                self._circuit_open = False
                logger.info("Circuit breaker closed after %.1fs cooldown", elapsed)
        return self._circuit_open

    def reset(self) -> None:
        """Reset recovery state."""
        self._recovery_attempts = 0
        self._circuit_open = False
        self._circuit_opened_at = 0.0

    # -- Dispatch -----------------------------------------------------------

    def _dispatch(
        self,
        mode: RecoveryMode,
        detection: DetectionResult,
        current_state: Any,
    ) -> RecoveryResult:
        handlers: dict[RecoveryMode, Callable[..., RecoveryResult]] = {
            RecoveryMode.BACKTRACK: self._recover_backtrack,
            RecoveryMode.RAISE: self._recover_raise,
            RecoveryMode.FALLBACK: self._recover_fallback,
            RecoveryMode.CIRCUIT_BREAKER: self._recover_circuit_breaker,
            RecoveryMode.ESCALATE: self._recover_escalate,
        }
        handler = handlers.get(mode, self._recover_raise)
        return handler(detection, current_state)

    # -- Recovery modes -----------------------------------------------------

    def _recover_backtrack(
        self, detection: DetectionResult, current_state: Any
    ) -> RecoveryResult:
        """Roll back to the last good state."""
        if self._backtracker.depth == 0:
            raise RecoveryError(
                "No snapshots available for backtracking",
                recovery_mode="backtrack",
                attempts=self._recovery_attempts,
            )

        # Roll back past the cycle length (minimum 1)
        steps = max(1, min(detection.cycle_length, self._backtracker.depth))
        snapshot, restored_state = self._backtracker.rollback(steps)

        logger.info(
            "Backtracked %d step(s) to step %d", steps, snapshot.step
        )
        return RecoveryResult(
            recovered=True,
            mode="backtrack",
            restored_state=restored_state,
            attempts=self._recovery_attempts,
            message=f"Rolled back to step {snapshot.step}",
            metadata={"snapshot_step": snapshot.step, "steps_back": steps},
        )

    def _recover_raise(
        self, detection: DetectionResult, _current_state: Any
    ) -> RecoveryResult:
        """Simply raise an exception."""
        raise LoopDetectedError(
            f"Loop detected: {detection.description}",
            cycle_length=detection.cycle_length,
            iteration=0,
            pattern=detection.description,
        )

    def _recover_fallback(
        self, detection: DetectionResult, current_state: Any
    ) -> RecoveryResult:
        """Delegate to user-provided fallback handler."""
        handler = self._config.fallback_handler
        if handler is None:
            raise RecoveryError(
                "No fallback handler configured",
                recovery_mode="fallback",
                attempts=self._recovery_attempts,
            )

        try:
            new_state = handler(current_state)
        except Exception as exc:
            raise RecoveryError(
                f"Fallback handler raised: {exc}",
                recovery_mode="fallback",
                attempts=self._recovery_attempts,
            ) from exc

        return RecoveryResult(
            recovered=True,
            mode="fallback",
            restored_state=new_state,
            attempts=self._recovery_attempts,
            message="Fallback handler invoked successfully",
        )

    def _recover_circuit_breaker(
        self, detection: DetectionResult, _current_state: Any
    ) -> RecoveryResult:
        """Open the circuit breaker."""
        self._circuit_open = True
        self._circuit_opened_at = time.time()
        logger.warning(
            "Circuit breaker OPEN for %.1fs", self._config.cooldown_seconds
        )
        return RecoveryResult(
            recovered=True,
            mode="circuit_breaker",
            attempts=self._recovery_attempts,
            message=(
                f"Circuit breaker opened for {self._config.cooldown_seconds}s"
            ),
        )

    def _recover_escalate(
        self, detection: DetectionResult, current_state: Any
    ) -> RecoveryResult:
        """Escalate to external handler."""
        handler = self._config.escalation_handler
        if handler is None:
            raise RecoveryError(
                "No escalation handler configured",
                recovery_mode="escalate",
                attempts=self._recovery_attempts,
            )

        try:
            handler(
                {
                    "detection": detection,
                    "state": current_state,
                    "attempt": self._recovery_attempts,
                }
            )
        except Exception as exc:
            raise RecoveryError(
                f"Escalation handler raised: {exc}",
                recovery_mode="escalate",
                attempts=self._recovery_attempts,
            ) from exc

        return RecoveryResult(
            recovered=True,
            mode="escalate",
            attempts=self._recovery_attempts,
            message="Escalated to external handler",
        )
