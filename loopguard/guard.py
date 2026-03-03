"""LoopGuard – main entry-point for the framework.

Provides the top-level ``LoopGuard`` class that ties together detection,
tracking, backtracking, and recovery into a cohesive API exposed as a
decorator, context manager, and imperative step-by-step interface.
"""

from __future__ import annotations

import functools
import logging
import random
from contextlib import contextmanager
from typing import Any, Callable, Generator, TypeVar

from loopguard.backtracker import Backtracker
from loopguard.config import LoopGuardConfig, RecoveryMode
from loopguard.detector import LoopDetector
from loopguard.exceptions import (
    LoopDetectedError,
    MaxIterationsError,
    RecoveryError,
)
from loopguard.recovery import RecoveryManager, RecoveryResult
from loopguard.strategies import BaseStrategy, DetectionResult
from loopguard.tracker import StateTracker

logger = logging.getLogger("loopguard")

F = TypeVar("F", bound=Callable[..., Any])


class LoopGuardSession:
    """An active guarded session returned by ``LoopGuard.session()``.

    The session exposes a step-by-step API for manually guarded loops.
    """

    def __init__(self, guard: LoopGuard) -> None:
        self._guard = guard
        self._iteration = 0

    def checkpoint(
        self,
        state: Any,
        output: Any = None,
        progress_metric: float | None = None,
    ) -> DetectionResult | RecoveryResult:
        """Record a step, check for loops, and recover if needed.

        Parameters:
            state: Current agent state.
            output: Output / action at this step.
            progress_metric: Optional progress scalar.

        Returns:
            Either a ``DetectionResult`` (no loop) or a ``RecoveryResult``.

        Raises:
            MaxIterationsError: If the iteration limit is exceeded.
            LoopDetectedError: If recovery_mode is RAISE.
            RecoveryError: If recovery fails.
        """
        self._iteration += 1
        return self._guard._step(
            state,
            output=output,
            progress_metric=progress_metric,
            iteration=self._iteration,
        )

    @property
    def iteration(self) -> int:
        return self._iteration


class LoopGuard:
    """High-level API for loop detection, backtracking, and recovery.

    Parameters:
        config: Configuration object. Defaults are sensible for most uses.
        custom_strategy: Optional custom detection strategy.
    """

    def __init__(
        self,
        config: LoopGuardConfig | None = None,
        custom_strategy: BaseStrategy | None = None,
    ) -> None:
        self._config = config or LoopGuardConfig()

        # Validate
        errors = self._config.validate()
        if errors:
            raise ValueError(
                "Invalid LoopGuardConfig:\n" + "\n".join(f"  - {e}" for e in errors)
            )

        # Wire components
        self._tracker = StateTracker(
            window_size=self._config.hash_window,
            serializer=self._config.snapshot_serializer,
        )
        self._backtracker = Backtracker(
            max_depth=self._config.max_backtrack_depth,
            serializer=self._config.snapshot_serializer,
            deserializer=self._config.snapshot_deserializer,
        )
        self._detector = LoopDetector(
            self._config, self._tracker, custom_strategy=custom_strategy
        )
        self._recovery = RecoveryManager(self._config, self._backtracker)
        self._total_steps = 0

    # -- Decorator ----------------------------------------------------------

    def protect(self, fn: F) -> F:
        """Decorator that guards a step function against infinite loops.

        The decorated function signature must be ``(state, **kw) -> state``.
        LoopGuard will record each call, check for loops, and apply recovery
        automatically.

        Example::

            guard = LoopGuard()

            @guard.protect
            def agent_step(state):
                ...
                return new_state
        """

        @functools.wraps(fn)
        def wrapper(state: Any, *args: Any, **kwargs: Any) -> Any:
            self._total_steps += 1

            # Max-iteration hard stop
            if self._total_steps > self._config.max_iterations:
                raise MaxIterationsError(
                    max_iterations=self._config.max_iterations,
                    current_iteration=self._total_steps,
                )

            # Save checkpoint before the step
            self._backtracker.checkpoint(
                step=self._total_steps,
                state=state,
            )

            # Execute the step
            new_state = fn(state, *args, **kwargs)

            # Record & detect
            result = self._detector.record_and_check(
                state=new_state,
                output=new_state,
            )

            if result.detected:
                recovery = self._recovery.recover(result, current_state=new_state)
                if recovery.recovered and recovery.restored_state is not None:
                    if self._config.backtrack_perturbation:
                        return self._perturb(recovery.restored_state)
                    return recovery.restored_state

            return new_state

        return wrapper  # type: ignore[return-value]

    # -- Context manager ----------------------------------------------------

    @contextmanager
    def session(self) -> Generator[LoopGuardSession, None, None]:
        """Context manager that yields a ``LoopGuardSession``.

        Example::

            with guard.session() as s:
                while not done:
                    result = s.checkpoint(state, output=action)
                    state = next_step(state)
        """
        sess = LoopGuardSession(self)
        try:
            yield sess
        finally:
            logger.debug(
                "Session ended after %d iterations", sess.iteration
            )

    # -- Step-by-step API ---------------------------------------------------

    def step(
        self,
        state: Any,
        output: Any = None,
        progress_metric: float | None = None,
    ) -> DetectionResult | RecoveryResult:
        """Record a single step and check for loops.

        This is the imperative equivalent of using the decorator or
        context-manager APIs.
        """
        self._total_steps += 1
        return self._step(
            state,
            output=output,
            progress_metric=progress_metric,
            iteration=self._total_steps,
        )

    # -- Accessors ----------------------------------------------------------

    @property
    def tracker(self) -> StateTracker:
        return self._tracker

    @property
    def backtracker(self) -> Backtracker:
        return self._backtracker

    @property
    def detector(self) -> LoopDetector:
        return self._detector

    @property
    def recovery_manager(self) -> RecoveryManager:
        return self._recovery

    @property
    def config(self) -> LoopGuardConfig:
        return self._config

    @property
    def total_steps(self) -> int:
        return self._total_steps

    def reset(self) -> None:
        """Reset all internal state."""
        self._tracker.clear()
        self._backtracker.clear()
        self._recovery.reset()
        self._total_steps = 0

    # -- Internal -----------------------------------------------------------

    def _step(
        self,
        state: Any,
        output: Any,
        progress_metric: float | None,
        iteration: int,
    ) -> DetectionResult | RecoveryResult:
        """Core step logic shared by all APIs."""
        if iteration > self._config.max_iterations:
            raise MaxIterationsError(
                max_iterations=self._config.max_iterations,
                current_iteration=iteration,
            )

        # Circuit breaker check
        if self._recovery.circuit_open:
            raise RecoveryError(
                "Circuit breaker is open — calls are blocked",
                recovery_mode="circuit_breaker",
            )

        # Checkpoint
        self._backtracker.checkpoint(step=iteration, state=state)

        # Record & detect
        result = self._detector.record_and_check(
            state=state,
            output=output,
            progress_metric=progress_metric,
        )

        if result.detected:
            return self._recovery.recover(result, current_state=state)

        return result

    @staticmethod
    def _perturb(state: Any) -> Any:
        """Apply a small perturbation to a restored state.

        The default perturbation adds a ``__loopguard_perturbed`` flag
        if the state is a dict.  Override in a subclass for custom logic.
        """
        if isinstance(state, dict):
            state = dict(state)
            state["__loopguard_perturbed"] = True
            state["__loopguard_noise"] = random.random()
            return state
        return state
