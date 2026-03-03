"""Tests for loopguard.recovery."""

import pytest

from loopguard.backtracker import Backtracker
from loopguard.config import LoopGuardConfig, RecoveryMode
from loopguard.exceptions import LoopDetectedError, RecoveryError
from loopguard.recovery import RecoveryManager, RecoveryResult
from loopguard.strategies import DetectionResult


def _make_detection(detected: bool = True, cycle_length: int = 1) -> DetectionResult:
    return DetectionResult(
        detected=detected,
        confidence=0.9,
        description="test detection",
        cycle_length=cycle_length,
    )


class TestRecoveryBacktrack:
    def test_successful_backtrack(self):
        config = LoopGuardConfig(recovery_mode=RecoveryMode.BACKTRACK)
        bt = Backtracker(max_depth=10)
        bt.checkpoint(0, {"x": 0})
        bt.checkpoint(1, {"x": 1})
        bt.checkpoint(2, {"x": 2})

        mgr = RecoveryManager(config, bt)
        result = mgr.recover(_make_detection(cycle_length=1), current_state={"x": 3})
        assert result.recovered
        assert result.mode == "backtrack"
        assert result.restored_state is not None

    def test_backtrack_no_snapshots(self):
        config = LoopGuardConfig(recovery_mode=RecoveryMode.BACKTRACK)
        bt = Backtracker(max_depth=10)
        mgr = RecoveryManager(config, bt)
        with pytest.raises(RecoveryError):
            mgr.recover(_make_detection())

    def test_max_recovery_attempts(self):
        config = LoopGuardConfig(
            recovery_mode=RecoveryMode.BACKTRACK,
            max_recovery_attempts=2,
        )
        bt = Backtracker(max_depth=10)
        for i in range(10):
            bt.checkpoint(i, {"x": i})
        mgr = RecoveryManager(config, bt)
        mgr.recover(_make_detection())
        mgr.recover(_make_detection())
        with pytest.raises(RecoveryError):
            mgr.recover(_make_detection())


class TestRecoveryRaise:
    def test_raise_mode(self):
        config = LoopGuardConfig(recovery_mode=RecoveryMode.RAISE)
        bt = Backtracker(max_depth=10)
        mgr = RecoveryManager(config, bt)
        with pytest.raises(LoopDetectedError):
            mgr.recover(_make_detection())


class TestRecoveryFallback:
    def test_fallback_success(self):
        def my_fallback(state):
            return {"x": 999}

        config = LoopGuardConfig(
            recovery_mode=RecoveryMode.FALLBACK,
            fallback_handler=my_fallback,
        )
        bt = Backtracker(max_depth=10)
        mgr = RecoveryManager(config, bt)
        result = mgr.recover(_make_detection(), current_state={"x": 0})
        assert result.recovered
        assert result.restored_state == {"x": 999}

    def test_fallback_no_handler(self):
        config = LoopGuardConfig(recovery_mode=RecoveryMode.FALLBACK)
        # Override validation
        config.fallback_handler = None
        bt = Backtracker(max_depth=10)
        mgr = RecoveryManager(config, bt)
        with pytest.raises(RecoveryError):
            mgr.recover(_make_detection())


class TestRecoveryCircuitBreaker:
    def test_circuit_opens(self):
        config = LoopGuardConfig(
            recovery_mode=RecoveryMode.CIRCUIT_BREAKER,
            cooldown_seconds=60.0,
        )
        bt = Backtracker(max_depth=10)
        mgr = RecoveryManager(config, bt)
        result = mgr.recover(_make_detection())
        assert result.recovered
        assert result.mode == "circuit_breaker"
        assert mgr.circuit_open


class TestRecoveryEscalate:
    def test_escalate_success(self):
        escalated = {}

        def handler(info):
            escalated.update(info)

        config = LoopGuardConfig(
            recovery_mode=RecoveryMode.ESCALATE,
            escalation_handler=handler,
        )
        bt = Backtracker(max_depth=10)
        mgr = RecoveryManager(config, bt)
        result = mgr.recover(_make_detection(), current_state={"x": 1})
        assert result.recovered
        assert "detection" in escalated


class TestRecoveryHooks:
    def test_on_loop_detected_hook(self):
        calls = []

        config = LoopGuardConfig(
            recovery_mode=RecoveryMode.RAISE,
            on_loop_detected=lambda info: calls.append(info),
        )
        bt = Backtracker(max_depth=10)
        mgr = RecoveryManager(config, bt)
        with pytest.raises(LoopDetectedError):
            mgr.recover(_make_detection())
        assert len(calls) == 1

    def test_reset(self):
        config = LoopGuardConfig(recovery_mode=RecoveryMode.RAISE)
        bt = Backtracker(max_depth=10)
        mgr = RecoveryManager(config, bt)
        try:
            mgr.recover(_make_detection())
        except LoopDetectedError:
            pass
        assert mgr.recovery_attempts == 1
        mgr.reset()
        assert mgr.recovery_attempts == 0
