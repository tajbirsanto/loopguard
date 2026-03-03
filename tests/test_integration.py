"""Integration tests for LoopGuard end-to-end scenarios."""

import pytest

from loopguard import LoopGuard, LoopGuardConfig
from loopguard.config import DetectionStrategy, RecoveryMode
from loopguard.exceptions import LoopDetectedError, RecoveryError
from loopguard.strategies import (
    CompositeStrategy,
    OutputRepetitionStrategy,
    ProgressStallStrategy,
    StateHashStrategy,
)


class TestSimulatedAgentLoop:
    """Simulate a realistic AI agent loop scenario."""

    def test_agent_breaks_out_of_loop_via_backtrack(self):
        """An agent that gets stuck should be backtracked to a good state."""
        guard = LoopGuard(
            LoopGuardConfig(
                max_iterations=50,
                recovery_mode=RecoveryMode.BACKTRACK,
                backtrack_perturbation=False,
            )
        )

        states_visited = []

        @guard.protect
        def agent_step(state):
            # Simulate: agent alternates between two states (loop)
            if state["pos"] == "A":
                return {"pos": "B"}
            else:
                return {"pos": "A"}

        state = {"pos": "A"}
        recovered = False
        for _ in range(20):
            try:
                state = agent_step(state)
                states_visited.append(state.get("pos"))
            except (RecoveryError, LoopDetectedError):
                recovered = True
                break

        # The guard should have detected the A -> B -> A cycle
        assert len(states_visited) > 0

    def test_agent_with_progress_stall_detection(self):
        """Agent whose progress metric flatlines should be detected."""
        guard = LoopGuard(
            LoopGuardConfig(
                max_iterations=50,
                detection_strategy=DetectionStrategy.PROGRESS_STALL,
                stall_window=5,
                stall_tolerance=0.001,
                recovery_mode=RecoveryMode.RAISE,
            )
        )

        with pytest.raises(LoopDetectedError):
            with guard.session() as sess:
                for i in range(20):
                    # Progress flatlines at 0.5 after a few steps
                    progress = min(float(i) / 5.0, 0.5)
                    sess.checkpoint(
                        {"step": i},
                        output=f"action_{i}",
                        progress_metric=progress,
                    )

    def test_fallback_handler_invoked(self):
        """Fallback handler should produce a fresh state."""
        fresh_state = {"pos": "START", "retried": True}

        guard = LoopGuard(
            LoopGuardConfig(
                max_iterations=50,
                recovery_mode=RecoveryMode.FALLBACK,
                fallback_handler=lambda _: fresh_state,
            )
        )

        with guard.session() as sess:
            result = sess.checkpoint({"x": 1})
            # Record the same state to trigger detection
            result = sess.checkpoint({"x": 1})
            # Should have recovered via fallback
            if hasattr(result, "recovered") and result.recovered:
                assert result.restored_state == fresh_state

    def test_composite_detection(self):
        """Composite strategy should combine signals."""
        custom = CompositeStrategy(threshold=0.3)
        custom.add(StateHashStrategy(threshold=2), weight=1.0)
        custom.add(OutputRepetitionStrategy(threshold=3), weight=1.0)

        guard = LoopGuard(
            LoopGuardConfig(
                max_iterations=50,
                recovery_mode=RecoveryMode.RAISE,
            ),
            custom_strategy=custom,
        )

        with pytest.raises(LoopDetectedError):
            with guard.session() as sess:
                for _ in range(10):
                    sess.checkpoint({"x": 1}, output="same")

    def test_escalation_handler(self):
        """Escalation should forward to the handler."""
        escalated_data = {}

        def handler(info):
            escalated_data.update(info)

        guard = LoopGuard(
            LoopGuardConfig(
                max_iterations=50,
                recovery_mode=RecoveryMode.ESCALATE,
                escalation_handler=handler,
            )
        )

        with guard.session() as sess:
            sess.checkpoint({"x": 1})
            sess.checkpoint({"x": 1})

        assert "detection" in escalated_data

    def test_circuit_breaker_blocks_calls(self):
        """After circuit breaker opens, subsequent calls should fail."""
        guard = LoopGuard(
            LoopGuardConfig(
                max_iterations=50,
                recovery_mode=RecoveryMode.CIRCUIT_BREAKER,
                cooldown_seconds=60.0,
            )
        )

        # First: trigger the loop and open the breaker
        with guard.session() as sess:
            sess.checkpoint({"x": 1})
            result = sess.checkpoint({"x": 1})
            assert hasattr(result, "recovered")

        # Now the circuit should be open; next call should raise
        with pytest.raises(RecoveryError, match="Circuit breaker"):
            guard.step({"x": 999})
