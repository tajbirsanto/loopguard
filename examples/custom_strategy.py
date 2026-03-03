"""Custom detection strategy example.

Shows how to create your own loop detection strategy by subclassing
BaseStrategy and plugging it into LoopGuard.
"""

from loopguard import LoopGuard, LoopGuardConfig
from loopguard.config import RecoveryMode
from loopguard.exceptions import LoopDetectedError
from loopguard.strategies import BaseStrategy, DetectionResult
from loopguard.tracker import StateTracker


class ActionPatternStrategy(BaseStrategy):
    """Detect loops by looking for repeating action sequences.

    For example, if the agent repeatedly does [move_left, move_right,
    move_left, move_right], this strategy detects the pattern.
    """

    def __init__(self, min_pattern_length: int = 2, min_repeats: int = 2):
        self.min_pattern_length = min_pattern_length
        self.min_repeats = min_repeats

    def check(self, tracker: StateTracker) -> DetectionResult:
        outputs = tracker.get_recent_outputs(50)
        if len(outputs) < self.min_pattern_length * self.min_repeats:
            return DetectionResult(detected=False)

        # Try pattern lengths from min up to half the history
        for plen in range(self.min_pattern_length, len(outputs) // 2 + 1):
            pattern = outputs[-plen:]
            repeats = 0

            # Count how many times this pattern repeats backwards
            for start in range(len(outputs) - plen, -1, -plen):
                chunk = outputs[start : start + plen]
                if chunk == pattern:
                    repeats += 1
                else:
                    break

            if repeats >= self.min_repeats:
                return DetectionResult(
                    detected=True,
                    confidence=min(1.0, repeats / (self.min_repeats + 2)),
                    description=(
                        f"Action pattern of length {plen} repeated "
                        f"{repeats} times"
                    ),
                    cycle_length=plen,
                    metadata={
                        "pattern": pattern,
                        "repeats": repeats,
                    },
                )

        return DetectionResult(detected=False)


def main():
    print("=== Custom Strategy: Action Pattern Detection ===\n")

    # Create LoopGuard with our custom strategy
    guard = LoopGuard(
        LoopGuardConfig(
            max_iterations=100,
            recovery_mode=RecoveryMode.RAISE,
        ),
        custom_strategy=ActionPatternStrategy(
            min_pattern_length=2,
            min_repeats=3,
        ),
    )

    # Simulate an agent that falls into a left-right oscillation
    actions = ["think", "plan", "execute", "move_left", "move_right"] * 5
    state_counter = 0

    try:
        with guard.session() as session:
            for action in actions:
                state_counter += 1
                state = {"step": state_counter, "action": action}
                result = session.checkpoint(state, output=action)
                detected = result.detected if hasattr(result, "detected") else True
                print(f"  Step {state_counter:2d}: action={action:12s} loop_detected={detected}")
    except LoopDetectedError as e:
        print(f"\n  >> LoopDetectedError: {e}")
        print(f"     Cycle length: {e.cycle_length}")
        print(f"     Pattern: {e.pattern}")

    print(f"\n  Total steps before detection: {guard.total_steps}")


if __name__ == "__main__":
    main()
