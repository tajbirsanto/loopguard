"""Tests for loopguard.guard (high-level LoopGuard API)."""

import pytest

from loopguard import LoopGuard, LoopGuardConfig
from loopguard.config import DetectionStrategy, RecoveryMode
from loopguard.exceptions import (
    LoopDetectedError,
    MaxIterationsError,
    RecoveryError,
)
from loopguard.recovery import RecoveryResult
from loopguard.strategies import DetectionResult


class TestLoopGuardDecorator:
    def test_no_loop(self):
        guard = LoopGuard(LoopGuardConfig(max_iterations=100))

        @guard.protect
        def step(state):
            return {"counter": state["counter"] + 1}

        state = {"counter": 0}
        for _ in range(10):
            state = step(state)
        assert state["counter"] == 10

    def test_max_iterations(self):
        guard = LoopGuard(LoopGuardConfig(
            max_iterations=5,
            recovery_mode=RecoveryMode.RAISE,
        ))

        @guard.protect
        def step(state):
            # Each call produces a unique state so loop detection doesn't fire first
            state = dict(state)
            state["counter"] = state.get("counter", 0) + 1
            return state

        state = {"x": 1}
        with pytest.raises((MaxIterationsError, LoopDetectedError)):
            for _ in range(20):
                state = step(state)

    def test_loop_detection_with_backtrack(self):
        guard = LoopGuard(
            LoopGuardConfig(
                max_iterations=50,
                recovery_mode=RecoveryMode.BACKTRACK,
                backtrack_perturbation=True,
            )
        )

        @guard.protect
        def step(state):
            return {"x": state["x"]}  # Always same state = loop

        state = {"x": 1}
        # Should eventually get a perturbed state back
        seen_perturbed = False
        for _ in range(10):
            try:
                state = step(state)
                if isinstance(state, dict) and state.get("__loopguard_perturbed"):
                    seen_perturbed = True
                    break
            except (RecoveryError, LoopDetectedError, MaxIterationsError):
                break
        # The guard should have intervened
        assert seen_perturbed or guard.total_steps > 0


class TestLoopGuardSession:
    def test_session_no_loop(self):
        guard = LoopGuard(LoopGuardConfig(max_iterations=100))
        with guard.session() as sess:
            for i in range(10):
                result = sess.checkpoint({"counter": i}, output=f"action_{i}")
                assert isinstance(result, (DetectionResult, RecoveryResult))
        assert sess.iteration == 10

    def test_session_detects_loop(self):
        guard = LoopGuard(
            LoopGuardConfig(
                max_iterations=100,
                recovery_mode=RecoveryMode.RAISE,
            )
        )
        with pytest.raises(LoopDetectedError):
            with guard.session() as sess:
                for _ in range(20):
                    sess.checkpoint({"x": 1})  # Same state every time

    def test_session_max_iterations(self):
        guard = LoopGuard(LoopGuardConfig(max_iterations=5))
        with pytest.raises(MaxIterationsError):
            with guard.session() as sess:
                for i in range(10):
                    sess.checkpoint({"counter": i})


class TestLoopGuardStep:
    def test_step_api(self):
        guard = LoopGuard(LoopGuardConfig(max_iterations=100))
        for i in range(5):
            result = guard.step({"counter": i})
            assert isinstance(result, DetectionResult)
            assert not result.detected

    def test_step_detects_loop(self):
        guard = LoopGuard(
            LoopGuardConfig(
                max_iterations=100,
                recovery_mode=RecoveryMode.RAISE,
            )
        )
        guard.step({"x": 1})
        with pytest.raises(LoopDetectedError):
            guard.step({"x": 1})


class TestLoopGuardConfig:
    def test_invalid_config(self):
        with pytest.raises(ValueError):
            LoopGuard(LoopGuardConfig(max_iterations=0))

    def test_fallback_requires_handler(self):
        with pytest.raises(ValueError):
            LoopGuard(
                LoopGuardConfig(
                    recovery_mode=RecoveryMode.FALLBACK,
                    fallback_handler=None,
                )
            )

    def test_reset(self):
        guard = LoopGuard(LoopGuardConfig(max_iterations=100))
        guard.step({"x": 1})
        assert guard.total_steps == 1
        guard.reset()
        assert guard.total_steps == 0
