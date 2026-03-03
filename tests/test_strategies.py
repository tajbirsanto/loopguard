"""Tests for loopguard.strategies."""

import pytest

from loopguard.strategies import (
    StateHashStrategy,
    OutputRepetitionStrategy,
    ProgressStallStrategy,
    CompositeStrategy,
)
from loopguard.tracker import StateTracker


class TestStateHashStrategy:
    def test_no_loop_unique_states(self):
        tracker = StateTracker(window_size=50)
        for i in range(10):
            tracker.record({"counter": i})
        strategy = StateHashStrategy(threshold=2)
        result = strategy.check(tracker)
        assert not result.detected

    def test_detects_repeated_state(self):
        tracker = StateTracker(window_size=50)
        tracker.record({"x": 1})
        tracker.record({"x": 2})
        tracker.record({"x": 1})  # same as step 0
        strategy = StateHashStrategy(threshold=2)
        result = strategy.check(tracker)
        assert result.detected
        assert result.cycle_length > 0
        assert result.confidence > 0

    def test_threshold_respected(self):
        tracker = StateTracker(window_size=50)
        tracker.record({"x": 1})
        tracker.record({"x": 1})
        strategy = StateHashStrategy(threshold=3)
        result = strategy.check(tracker)
        assert not result.detected  # Only 2 repeats, threshold=3


class TestOutputRepetitionStrategy:
    def test_no_loop_varied_outputs(self):
        tracker = StateTracker(window_size=50)
        for i in range(10):
            tracker.record({"x": i}, output=f"output_{i}")
        strategy = OutputRepetitionStrategy(threshold=3)
        result = strategy.check(tracker)
        assert not result.detected

    def test_detects_repeated_outputs(self):
        tracker = StateTracker(window_size=50)
        for i in range(5):
            tracker.record({"x": i}, output="same_output")
        strategy = OutputRepetitionStrategy(threshold=3)
        result = strategy.check(tracker)
        assert result.detected
        assert result.cycle_length == 1

    def test_insufficient_outputs(self):
        tracker = StateTracker(window_size=50)
        tracker.record({"x": 1}, output="a")
        strategy = OutputRepetitionStrategy(threshold=3)
        result = strategy.check(tracker)
        assert not result.detected


class TestProgressStallStrategy:
    def test_no_stall_when_improving(self):
        tracker = StateTracker(window_size=50)
        for i in range(10):
            tracker.record({"x": i}, progress_metric=float(i))
        strategy = ProgressStallStrategy(window=10, tolerance=1e-6)
        result = strategy.check(tracker)
        assert not result.detected

    def test_detects_stall(self):
        tracker = StateTracker(window_size=50)
        for i in range(10):
            tracker.record({"x": i}, progress_metric=5.0)
        strategy = ProgressStallStrategy(window=10, tolerance=1e-6)
        result = strategy.check(tracker)
        assert result.detected

    def test_insufficient_data(self):
        tracker = StateTracker(window_size=50)
        for i in range(3):
            tracker.record({"x": i}, progress_metric=5.0)
        strategy = ProgressStallStrategy(window=10, tolerance=1e-6)
        result = strategy.check(tracker)
        assert not result.detected  # Not enough data points

    def test_none_progress_ignored(self):
        tracker = StateTracker(window_size=50)
        for i in range(10):
            tracker.record({"x": i})  # No progress_metric
        strategy = ProgressStallStrategy(window=10)
        result = strategy.check(tracker)
        assert not result.detected


class TestCompositeStrategy:
    def test_empty_strategies(self):
        strategy = CompositeStrategy()
        tracker = StateTracker(window_size=50)
        tracker.record({"x": 1})
        result = strategy.check(tracker)
        assert not result.detected

    def test_combined_detection(self):
        tracker = StateTracker(window_size=50)
        # Create data that triggers both hash and output strategies
        for _ in range(5):
            tracker.record({"x": 1}, output="same")

        comp = CompositeStrategy(threshold=0.3)
        comp.add(StateHashStrategy(threshold=2), weight=1.0)
        comp.add(OutputRepetitionStrategy(threshold=3), weight=1.0)
        result = comp.check(tracker)
        assert result.detected
        assert result.confidence > 0

    def test_threshold_filtering(self):
        tracker = StateTracker(window_size=50)
        for i in range(10):
            tracker.record({"x": i}, output=f"o{i}")  # All unique

        comp = CompositeStrategy(threshold=0.5)
        comp.add(StateHashStrategy(threshold=2), weight=1.0)
        result = comp.check(tracker)
        assert not result.detected
