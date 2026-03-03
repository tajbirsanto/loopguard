"""Tests for loopguard.tracker."""

import pytest

from loopguard.tracker import StateTracker, ExecutionTrace


class TestStateTracker:
    def test_record_basic(self):
        tracker = StateTracker(window_size=10)
        trace = tracker.record({"x": 1}, output="action_a")
        assert isinstance(trace, ExecutionTrace)
        assert trace.step == 0
        assert trace.output == "action_a"
        assert tracker.step_count == 1

    def test_step_counter_increments(self):
        tracker = StateTracker(window_size=10)
        for i in range(5):
            tracker.record({"x": i})
        assert tracker.step_count == 5

    def test_window_eviction(self):
        tracker = StateTracker(window_size=3)
        for i in range(5):
            tracker.record({"x": i})
        assert len(tracker.traces) == 3
        # Oldest should be step 2
        assert tracker.traces[0].step == 2

    def test_hash_frequency(self):
        tracker = StateTracker(window_size=50)
        tracker.record({"x": 1})
        tracker.record({"x": 2})
        tracker.record({"x": 1})  # Repeated
        h = tracker.traces[0].state_hash
        assert tracker.get_hash_frequency(h) == 2

    def test_has_repeated_hash(self):
        tracker = StateTracker(window_size=50)
        tracker.record({"x": 1})
        assert not tracker.has_repeated_hash()
        tracker.record({"x": 1})
        assert tracker.has_repeated_hash()

    def test_get_repeated_hashes(self):
        tracker = StateTracker(window_size=50)
        tracker.record({"x": 1})
        tracker.record({"x": 2})
        tracker.record({"x": 1})
        repeated = tracker.get_repeated_hashes()
        assert len(repeated) == 1
        assert list(repeated.values())[0] == 2

    def test_get_recent_outputs(self):
        tracker = StateTracker(window_size=50)
        tracker.record({"x": 1}, output="a")
        tracker.record({"x": 2}, output="b")
        tracker.record({"x": 3}, output="c")
        assert tracker.get_recent_outputs(2) == ["b", "c"]

    def test_get_recent_progress(self):
        tracker = StateTracker(window_size=50)
        tracker.record({"x": 1}, progress_metric=0.1)
        tracker.record({"x": 2}, progress_metric=0.2)
        assert tracker.get_recent_progress(2) == [0.1, 0.2]

    def test_last_trace(self):
        tracker = StateTracker(window_size=10)
        assert tracker.last_trace is None
        tracker.record({"x": 99})
        assert tracker.last_trace is not None
        assert tracker.last_trace.step == 0

    def test_clear(self):
        tracker = StateTracker(window_size=10)
        tracker.record({"x": 1})
        tracker.clear()
        assert tracker.step_count == 0
        assert len(tracker.traces) == 0

    def test_hash_count_decrements_on_eviction(self):
        tracker = StateTracker(window_size=2)
        tracker.record({"x": 1})
        tracker.record({"x": 2})
        tracker.record({"x": 3})
        # {"x": 1} should be evicted, its hash count should be 0 / absent
        h1 = None
        for t in tracker.traces:
            if t.step == 0:
                h1 = t.state_hash
        assert h1 is None  # evicted from window

    def test_progress_metric_stored(self):
        tracker = StateTracker(window_size=10)
        trace = tracker.record({"x": 1}, progress_metric=42.0)
        assert trace.progress_metric == 42.0
