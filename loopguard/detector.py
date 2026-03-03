"""Loop detection engine for LoopGuard.

The LoopDetector orchestrates one or more detection strategies against
the execution history maintained by a StateTracker.
"""

from __future__ import annotations

import logging
from typing import Any

from loopguard.config import DetectionStrategy, LoopGuardConfig
from loopguard.strategies import (
    BaseStrategy,
    CompositeStrategy,
    DetectionResult,
    OutputRepetitionStrategy,
    ProgressStallStrategy,
    StateHashStrategy,
)
from loopguard.tracker import StateTracker

logger = logging.getLogger("loopguard.detector")


class LoopDetector:
    """Runs detection strategies against a state tracker.

    Parameters:
        config: LoopGuard configuration.
        tracker: The state tracker that records execution history.
        custom_strategy: An optional user-supplied strategy that overrides
            the config's ``detection_strategy``.
    """

    def __init__(
        self,
        config: LoopGuardConfig,
        tracker: StateTracker,
        custom_strategy: BaseStrategy | None = None,
    ) -> None:
        self._config = config
        self._tracker = tracker
        self._strategy = custom_strategy or self._build_strategy()

    # -- Public API ---------------------------------------------------------

    def check(self) -> DetectionResult:
        """Run the detection strategy and return the result."""
        result = self._strategy.check(self._tracker)
        if result.detected:
            logger.info("Loop detected: %s", result.description)
        return result

    def record_and_check(
        self,
        state: Any,
        output: Any = None,
        progress_metric: float | None = None,
    ) -> DetectionResult:
        """Record a step and immediately check for loops.

        Convenience method that combines ``tracker.record`` and ``check``.
        """
        self._tracker.record(
            state,
            output=output,
            progress_metric=progress_metric,
        )
        return self.check()

    @property
    def strategy(self) -> BaseStrategy:
        return self._strategy

    # -- Internal -----------------------------------------------------------

    def _build_strategy(self) -> BaseStrategy:
        """Instantiate a strategy from the configuration."""
        cfg = self._config
        kind = cfg.detection_strategy

        if kind == DetectionStrategy.STATE_HASH:
            return StateHashStrategy(threshold=2)

        if kind == DetectionStrategy.OUTPUT_REPETITION:
            return OutputRepetitionStrategy(threshold=cfg.repetition_threshold)

        if kind == DetectionStrategy.PROGRESS_STALL:
            return ProgressStallStrategy(
                window=cfg.stall_window,
                tolerance=cfg.stall_tolerance,
            )

        if kind == DetectionStrategy.COMPOSITE:
            comp = CompositeStrategy(threshold=cfg.composite_threshold)
            # Default: all three built-ins with equal weight
            weights = cfg.strategy_weights or {
                DetectionStrategy.STATE_HASH: 1.0,
                DetectionStrategy.OUTPUT_REPETITION: 1.0,
                DetectionStrategy.PROGRESS_STALL: 1.0,
            }
            _builders = {
                DetectionStrategy.STATE_HASH: lambda: StateHashStrategy(threshold=2),
                DetectionStrategy.OUTPUT_REPETITION: lambda: OutputRepetitionStrategy(
                    threshold=cfg.repetition_threshold
                ),
                DetectionStrategy.PROGRESS_STALL: lambda: ProgressStallStrategy(
                    window=cfg.stall_window,
                    tolerance=cfg.stall_tolerance,
                ),
            }
            for strat_kind, weight in weights.items():
                builder = _builders.get(strat_kind)
                if builder:
                    comp.add(builder(), weight)
            return comp

        # Fallback
        return StateHashStrategy(threshold=2)
