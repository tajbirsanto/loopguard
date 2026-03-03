# LoopGuard

**AI Agent Infinite Loop Detection, Backtracking & Recovery Framework**

LoopGuard is a Python framework that protects AI agent systems from getting stuck in infinite loops. It monitors execution states, detects cyclic patterns and repetitive behavior, and automatically backtracks and recovers — keeping your agents productive and your systems reliable.

---

## Features

- **Multiple Detection Strategies** — State hashing, output repetition monitoring, progress stall detection, and composable multi-strategy voting.
- **Automatic Backtracking** — Maintains state snapshots and rolls back to the last known good state when a loop is detected.
- **Pluggable Recovery Modes** — Backtrack, raise, fallback handler, circuit breaker, or escalate to a human-in-the-loop.
- **Three Flexible APIs** — Use as a decorator, context manager, or imperative step-by-step calls.
- **Custom Strategies** — Easily implement your own detection logic by subclassing `BaseStrategy`.
- **Fully Typed** — Complete type annotations and `py.typed` marker for IDE and mypy support.

## Installation

```bash
pip install loopguard
```

Or install from source:

```bash
git clone https://github.com/tajbirsanto/loopguard.git
cd loopguard
pip install -e .
```

## Quick Start

### Decorator API

```python
from loopguard import LoopGuard, LoopGuardConfig
from loopguard.config import RecoveryMode

guard = LoopGuard(LoopGuardConfig(
    max_iterations=100,
    recovery_mode=RecoveryMode.BACKTRACK,
))

@guard.protect
def agent_step(state):
    # Your agent logic here
    return new_state

state = {"task": "solve", "step": 0}
for _ in range(50):
    state = agent_step(state)
```

### Context Manager API

```python
guard = LoopGuard(LoopGuardConfig(max_iterations=100))

with guard.session() as session:
    while not done:
        state = agent.think(state)
        result = session.checkpoint(state, output=action)
        # result is a DetectionResult or RecoveryResult
```

### Step-by-Step API

```python
guard = LoopGuard()

for i in range(100):
    state = agent.step(state)
    result = guard.step(state, output=action, progress_metric=score)
    if hasattr(result, 'recovered') and result.recovered:
        state = result.restored_state
```

## Detection Strategies

| Strategy | How it works |
|---|---|
| `STATE_HASH` | Hashes agent state each step; detects when the same hash recurs. |
| `OUTPUT_REPETITION` | Monitors consecutive outputs; triggers on N identical outputs in a row. |
| `PROGRESS_STALL` | Tracks a scalar progress metric; triggers when improvement flatlines. |
| `COMPOSITE` | Combines multiple strategies with weighted voting. |

### Custom Strategy

```python
from loopguard.strategies import BaseStrategy, DetectionResult
from loopguard.tracker import StateTracker

class MyStrategy(BaseStrategy):
    def check(self, tracker: StateTracker) -> DetectionResult:
        # Your detection logic
        outputs = tracker.get_recent_outputs(10)
        if looks_like_a_loop(outputs):
            return DetectionResult(detected=True, confidence=0.9,
                                   description="Custom loop detected")
        return DetectionResult(detected=False)

guard = LoopGuard(custom_strategy=MyStrategy())
```

## Recovery Modes

| Mode | Behavior |
|---|---|
| `BACKTRACK` | Rolls back to the last good checkpoint. Optionally perturbs the state to escape the cycle. |
| `RAISE` | Raises `LoopDetectedError` for the caller to handle. |
| `FALLBACK` | Calls a user-provided fallback function to produce a fresh state. |
| `CIRCUIT_BREAKER` | Opens a circuit breaker that blocks further calls for a cooldown period. |
| `ESCALATE` | Forwards the problem to an external handler (e.g., human-in-the-loop). |

## Configuration

```python
from loopguard import LoopGuardConfig
from loopguard.config import DetectionStrategy, RecoveryMode

config = LoopGuardConfig(
    max_iterations=1000,             # Hard iteration limit
    detection_strategy=DetectionStrategy.COMPOSITE,
    recovery_mode=RecoveryMode.BACKTRACK,
    hash_window=50,                  # State hashes to retain
    repetition_threshold=3,          # Consecutive identical outputs
    stall_window=10,                 # Steps to measure progress over
    stall_tolerance=1e-6,            # Minimum required improvement
    max_backtrack_depth=20,          # Snapshots to keep
    backtrack_perturbation=True,     # Perturb state after rollback
    max_recovery_attempts=3,         # Attempts before giving up
    cooldown_seconds=60.0,           # Circuit breaker cooldown
    on_loop_detected=my_callback,    # Hook: loop detected
    on_recovery=my_recovery_hook,    # Hook: after recovery
    fallback_handler=my_fallback,    # For FALLBACK mode
    escalation_handler=my_escalate,  # For ESCALATE mode
)
```

## Project Structure

```
loopguard/
├── __init__.py          # Public API & package metadata
├── config.py            # Configuration dataclasses & enums
├── exceptions.py        # Custom exception hierarchy
├── guard.py             # Main LoopGuard class (decorator, context manager, step API)
├── detector.py          # Loop detection engine
├── tracker.py           # Execution state tracker & history
├── backtracker.py       # Snapshot management & rollback
├── recovery.py          # Recovery strategies (backtrack, circuit breaker, etc.)
├── strategies.py        # Pluggable detection strategies
├── utils.py             # Hashing, serialization, helpers
└── py.typed             # PEP 561 typed marker
tests/
├── test_tracker.py      # StateTracker tests
├── test_strategies.py   # Detection strategy tests
├── test_detector.py     # LoopDetector tests
├── test_backtracker.py  # Backtracker tests
├── test_recovery.py     # RecoveryManager tests
├── test_guard.py        # LoopGuard high-level API tests
└── test_integration.py  # End-to-end integration tests
examples/
├── basic_usage.py       # Decorator, context manager, step API demos
├── agent_loop.py        # Simulated AI agent loop scenario
└── custom_strategy.py   # Custom detection strategy example
```

## Running Tests

```bash
pip install pytest
pytest
```

## License

MIT — see [LICENSE](LICENSE) for details.
