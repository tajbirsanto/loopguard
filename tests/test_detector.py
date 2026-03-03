"""Tests for loopguard.detector."""

import pytest

from loopguard.config import DetectionStrategy, LoopGuardConfig
from loopguard.detector import LoopDetector
from loopguard.strategies import StateHashStrategy
from loopguard.tracker import StateTracker


class TestLoopDetector:
    def test_no_loop_detected(self):
        config = LoopGuardConfig()
        tracker = StateTracker(window_size=50)
        detector = LoopDetector(config, tracker)
        for i in range(10):
            tracker.record({"counter": i})
        result = detector.check()
        assert not result.detected

    def test_loop_detected_with_repeated_state(self):
        config = LoopGuardConfig(detection_strategy=DetectionStrategy.STATE_HASH)
        tracker = StateTracker(window_size=50)
        detector = LoopDetector(config, tracker)
        tracker.record({"x": 1})
        tracker.record({"x": 2})
        tracker.record({"x": 1})
        result = detector.check()
        assert result.detected

    def test_record_and_check(self):
        config = LoopGuardConfig()
        tracker = StateTracker(window_size=50)
        detector = LoopDetector(config, tracker)
        result1 = detector.record_and_check({"x": 1})
        assert not result1.detected
        result2 = detector.record_and_check({"x": 1})
        assert result2.detected

    def test_custom_strategy(self):
        config = LoopGuardConfig()
        tracker = StateTracker(window_size=50)
        custom = StateHashStrategy(threshold=5)
        detector = LoopDetector(config, tracker, custom_strategy=custom)
        # Need 5 repeats to trigger
        for _ in range(4):
            tracker.record({"x": 1})
        result = detector.check()
        assert not result.detected
        tracker.record({"x": 1})
        result = detector.check()
        assert result.detected

    def test_output_repetition_strategy(self):
        config = LoopGuardConfig(
            detection_strategy=DetectionStrategy.OUTPUT_REPETITION,
            repetition_threshold=3,
        )
        tracker = StateTracker(window_size=50)
        detector = LoopDetector(config, tracker)
        for i in range(3):
            detector.record_and_check({"x": i}, output="same")
        result = detector.check()
        assert result.detected

    def test_composite_strategy(self):
        config = LoopGuardConfig(
            detection_strategy=DetectionStrategy.COMPOSITE,
            composite_threshold=0.3,
        )
        tracker = StateTracker(window_size=50)
        detector = LoopDetector(config, tracker)
        for _ in range(5):
            detector.record_and_check({"x": 1}, output="same")
        result = detector.check()
        assert result.detected
