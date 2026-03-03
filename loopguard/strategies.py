"""Pluggable detection strategies for LoopGuard.

Each strategy inspects the execution history maintained by a StateTracker
and returns a detection result indicating whether a loop is suspected.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Any

from loopguard.tracker import StateTracker


@dataclass
class DetectionResult:
    """Result produced by a detection strategy.

    Attributes:
        detected: Whether the strategy believes a loop is occurring.
        confidence: A 0-1 confidence score.
        description: Human-readable explanation.
        cycle_length: Estimated cycle length (0 if unknown).
        metadata: Strategy-specific extra data.
    """

    detected: bool = False
    confidence: float = 0.0
    description: str = ""
    cycle_length: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


class BaseStrategy(abc.ABC):
    """Abstract base class for loop detection strategies."""

    @abc.abstractmethod
    def check(self, tracker: StateTracker) -> DetectionResult:
        """Analyse the tracker's history and return a detection result."""
        ...

    @property
    def name(self) -> str:
        return self.__class__.__name__


class StateHashStrategy(BaseStrategy):
    """Detect loops by finding repeated state hashes.

    A loop is reported when any state hash appears at least
    ``threshold`` times within the tracker's window.

    Parameters:
        threshold: Minimum repeat count to consider a loop.
    """

    def __init__(self, threshold: int = 2) -> None:
        self.threshold = threshold

    def check(self, tracker: StateTracker) -> DetectionResult:
        repeated = tracker.get_repeated_hashes()
        # Filter to those meeting the threshold
        matches = {h: c for h, c in repeated.items() if c >= self.threshold}
        if not matches:
            return DetectionResult(detected=False)

        worst_hash = max(matches, key=matches.get)  # type: ignore[arg-type]
        count = matches[worst_hash]
        return DetectionResult(
            detected=True,
            confidence=min(1.0, count / (self.threshold + 2)),
            description=(
                f"State hash {worst_hash[:12]}… repeated {count} times "
                f"(threshold={self.threshold})"
            ),
            cycle_length=self._estimate_cycle(tracker, worst_hash),
            metadata={"repeated_hashes": matches},
        )

    @staticmethod
    def _estimate_cycle(tracker: StateTracker, target_hash: str) -> int:
        """Estimate cycle length from the gap between matching hashes."""
        indices = [
            t.step for t in tracker.traces if t.state_hash == target_hash
        ]
        if len(indices) < 2:
            return 0
        gaps = [indices[i + 1] - indices[i] for i in range(len(indices) - 1)]
        return min(gaps)


class OutputRepetitionStrategy(BaseStrategy):
    """Detect loops by finding consecutive identical outputs.

    Parameters:
        threshold: How many consecutive identical outputs trigger detection.
    """

    def __init__(self, threshold: int = 3) -> None:
        self.threshold = threshold

    def check(self, tracker: StateTracker) -> DetectionResult:
        outputs = tracker.get_recent_outputs(self.threshold + 5)
        if len(outputs) < self.threshold:
            return DetectionResult(detected=False)

        # Longest run of identical consecutive outputs
        max_run = 1
        current_run = 1
        for i in range(1, len(outputs)):
            if self._equal(outputs[i], outputs[i - 1]):
                current_run += 1
                max_run = max(max_run, current_run)
            else:
                current_run = 1

        if max_run >= self.threshold:
            return DetectionResult(
                detected=True,
                confidence=min(1.0, max_run / (self.threshold + 3)),
                description=(
                    f"Output repeated {max_run} consecutive times "
                    f"(threshold={self.threshold})"
                ),
                cycle_length=1,
                metadata={"max_consecutive_run": max_run},
            )
        return DetectionResult(detected=False)

    @staticmethod
    def _equal(a: Any, b: Any) -> bool:
        try:
            return a == b
        except Exception:
            return a is b


class ProgressStallStrategy(BaseStrategy):
    """Detect loops when a progress metric stops improving.

    Parameters:
        window: Number of recent steps to evaluate.
        tolerance: Minimum cumulative improvement required.
    """

    def __init__(self, window: int = 10, tolerance: float = 1e-6) -> None:
        self.window = window
        self.tolerance = tolerance

    def check(self, tracker: StateTracker) -> DetectionResult:
        values = tracker.get_recent_progress(self.window)
        # Filter None values
        numeric = [v for v in values if v is not None]
        if len(numeric) < self.window:
            return DetectionResult(detected=False)

        improvement = max(numeric) - min(numeric)
        if improvement <= self.tolerance:
            return DetectionResult(
                detected=True,
                confidence=min(1.0, 1.0 - improvement / max(self.tolerance, 1e-12)),
                description=(
                    f"Progress stalled: improvement={improvement:.2e} "
                    f"over {self.window} steps (tolerance={self.tolerance:.2e})"
                ),
                cycle_length=0,
                metadata={
                    "improvement": improvement,
                    "values": numeric,
                },
            )
        return DetectionResult(detected=False)


class CompositeStrategy(BaseStrategy):
    """Combine multiple strategies via weighted voting.

    Parameters:
        strategies: Mapping of strategy instances to their weight.
        threshold: Weighted vote threshold to trigger detection.
    """

    def __init__(
        self,
        strategies: dict[BaseStrategy, float] | None = None,
        threshold: float = 0.5,
    ) -> None:
        self.strategies: dict[BaseStrategy, float] = strategies or {}
        self.threshold = threshold

    def add(self, strategy: BaseStrategy, weight: float = 1.0) -> None:
        """Register a strategy with a weight."""
        self.strategies[strategy] = weight

    def check(self, tracker: StateTracker) -> DetectionResult:
        if not self.strategies:
            return DetectionResult(detected=False, description="No strategies configured")

        total_weight = sum(self.strategies.values())
        if total_weight == 0:
            return DetectionResult(detected=False)

        weighted_score = 0.0
        results: list[tuple[str, DetectionResult]] = []

        for strategy, weight in self.strategies.items():
            result = strategy.check(tracker)
            results.append((strategy.name, result))
            if result.detected:
                weighted_score += weight * result.confidence

        normalised = weighted_score / total_weight
        detected = normalised >= self.threshold

        descriptions = [
            f"  {name}: detected={r.detected} conf={r.confidence:.2f}"
            for name, r in results
        ]
        description = (
            f"Composite score: {normalised:.2f} (threshold={self.threshold})\n"
            + "\n".join(descriptions)
        )

        # Use the longest cycle from any triggered strategy
        cycle = max(
            (r.cycle_length for _, r in results if r.detected),
            default=0,
        )

        return DetectionResult(
            detected=detected,
            confidence=normalised,
            description=description,
            cycle_length=cycle,
            metadata={"sub_results": {n: r for n, r in results}},
        )
