"""
LoopGuard - AI Agent Infinite Loop Detection, Backtracking & Recovery Framework

LoopGuard provides robust protection against infinite loops in AI agent systems.
It monitors agent execution states, detects cyclic patterns and repetitive behavior,
and offers automatic backtracking and recovery mechanisms to keep agents productive.

Usage:
    from loopguard import LoopGuard, LoopGuardConfig

    guard = LoopGuard(config=LoopGuardConfig(max_iterations=100))

    @guard.protect
    def agent_step(state):
        ...

    # Or as a context manager
    with guard.session() as session:
        while not done:
            session.checkpoint(state)
            state = agent_step(state)
"""

__version__ = "0.1.0"
__author__ = "Tajbir Santo"

from loopguard.config import LoopGuardConfig, DetectionStrategy, RecoveryMode
from loopguard.exceptions import (
    LoopDetectedError,
    BacktrackError,
    RecoveryError,
    MaxIterationsError,
    StateSnapshotError,
)
from loopguard.detector import LoopDetector
from loopguard.tracker import StateTracker, ExecutionTrace
from loopguard.backtracker import Backtracker, Snapshot
from loopguard.recovery import RecoveryManager, RecoveryResult
from loopguard.guard import LoopGuard
from loopguard.strategies import (
    BaseStrategy,
    StateHashStrategy,
    OutputRepetitionStrategy,
    ProgressStallStrategy,
    CompositeStrategy,
)

__all__ = [
    # Core
    "LoopGuard",
    "LoopGuardConfig",
    # Detection
    "LoopDetector",
    "DetectionStrategy",
    "BaseStrategy",
    "StateHashStrategy",
    "OutputRepetitionStrategy",
    "ProgressStallStrategy",
    "CompositeStrategy",
    # Tracking
    "StateTracker",
    "ExecutionTrace",
    # Backtracking
    "Backtracker",
    "Snapshot",
    # Recovery
    "RecoveryManager",
    "RecoveryResult",
    "RecoveryMode",
    # Exceptions
    "LoopDetectedError",
    "BacktrackError",
    "RecoveryError",
    "MaxIterationsError",
    "StateSnapshotError",
]
