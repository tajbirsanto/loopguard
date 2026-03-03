"""Tests for loopguard.backtracker."""

import pytest

from loopguard.backtracker import Backtracker, Snapshot
from loopguard.exceptions import BacktrackError, StateSnapshotError


class TestBacktracker:
    def test_checkpoint_and_rollback(self):
        bt = Backtracker(max_depth=10)
        bt.checkpoint(0, {"x": 1})
        bt.checkpoint(1, {"x": 2})
        bt.checkpoint(2, {"x": 3})
        snap, state = bt.rollback(1)
        assert state == {"x": 3}
        assert snap.step == 2

    def test_rollback_removes_later_snapshots(self):
        bt = Backtracker(max_depth=10)
        bt.checkpoint(0, {"x": 1})
        bt.checkpoint(1, {"x": 2})
        bt.checkpoint(2, {"x": 3})
        bt.rollback(1)
        assert bt.depth == 2  # steps 0 and 1 remain

    def test_rollback_multiple_steps(self):
        bt = Backtracker(max_depth=10)
        for i in range(5):
            bt.checkpoint(i, {"x": i})
        snap, state = bt.rollback(3)
        assert state == {"x": 2}
        assert bt.depth == 2

    def test_rollback_too_many_steps(self):
        bt = Backtracker(max_depth=10)
        bt.checkpoint(0, {"x": 1})
        with pytest.raises(BacktrackError):
            bt.rollback(5)

    def test_rollback_zero_steps(self):
        bt = Backtracker(max_depth=10)
        bt.checkpoint(0, {"x": 1})
        with pytest.raises(BacktrackError):
            bt.rollback(0)

    def test_max_depth_trim(self):
        bt = Backtracker(max_depth=3)
        for i in range(5):
            bt.checkpoint(i, {"x": i})
        assert bt.depth == 3
        # Oldest should be step 2
        assert bt.snapshots[0].step == 2

    def test_rollback_to_step(self):
        bt = Backtracker(max_depth=10)
        for i in range(5):
            bt.checkpoint(i, {"x": i})
        snap, state = bt.rollback_to_step(2)
        assert state == {"x": 2}
        assert snap.step == 2

    def test_rollback_to_step_not_found(self):
        bt = Backtracker(max_depth=10)
        bt.checkpoint(5, {"x": 5})
        with pytest.raises(BacktrackError):
            bt.rollback_to_step(2)

    def test_rollback_count(self):
        bt = Backtracker(max_depth=10)
        bt.checkpoint(0, {"x": 0})
        bt.checkpoint(1, {"x": 1})
        bt.rollback(1)
        assert bt.rollback_count == 1
        bt.checkpoint(2, {"x": 2})
        bt.rollback(1)
        assert bt.rollback_count == 2

    def test_deep_copy_isolation(self):
        bt = Backtracker(max_depth=10)
        state = {"items": [1, 2, 3]}
        bt.checkpoint(0, state)
        state["items"].append(4)  # Mutate original
        _, restored = bt.rollback(1)
        assert restored["items"] == [1, 2, 3]  # Snapshot unaffected

    def test_clear(self):
        bt = Backtracker(max_depth=10)
        bt.checkpoint(0, {"x": 1})
        bt.clear()
        assert bt.depth == 0

    def test_custom_serializer(self):
        import json

        bt = Backtracker(
            max_depth=10,
            serializer=lambda s: json.dumps(s).encode(),
            deserializer=lambda b: json.loads(b.decode()),
        )
        bt.checkpoint(0, {"x": 42})
        snap, state = bt.rollback(1)
        assert state == {"x": 42}

    def test_snapshot_metadata(self):
        bt = Backtracker(max_depth=10)
        bt.checkpoint(0, {"x": 1}, metadata={"action": "init"})
        snap = bt.snapshots[0]
        assert snap.metadata == {"action": "init"}
