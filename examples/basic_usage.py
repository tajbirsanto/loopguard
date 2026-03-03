"""Basic usage examples for LoopGuard.

Demonstrates the three main APIs: decorator, context manager, and step-by-step.
"""

from loopguard import LoopGuard, LoopGuardConfig
from loopguard.config import RecoveryMode
from loopguard.exceptions import LoopDetectedError, MaxIterationsError, RecoveryError


def example_decorator():
    """Using LoopGuard as a decorator."""
    print("=== Decorator API ===")

    guard = LoopGuard(
        LoopGuardConfig(
            max_iterations=50,
            recovery_mode=RecoveryMode.BACKTRACK,
            backtrack_perturbation=True,
        )
    )

    @guard.protect
    def agent_step(state: dict) -> dict:
        """Simulate an agent that increments a counter."""
        return {"counter": state["counter"] + 1}

    state = {"counter": 0}
    for _ in range(20):
        state = agent_step(state)
        print(f"  Step result: counter={state['counter']}")

    print(f"  Final state: {state}")
    print(f"  Total steps tracked: {guard.total_steps}\n")


def example_context_manager():
    """Using LoopGuard as a context manager."""
    print("=== Context Manager API ===")

    guard = LoopGuard(
        LoopGuardConfig(
            max_iterations=30,
            recovery_mode=RecoveryMode.RAISE,
        )
    )

    try:
        with guard.session() as session:
            for i in range(25):
                state = {"task": "process", "item": i}
                result = session.checkpoint(state, output=f"processed_{i}")
                print(f"  Iteration {session.iteration}: {result.detected if hasattr(result, 'detected') else 'recovered'}")
    except LoopDetectedError as e:
        print(f"  Loop detected: {e}")
    except MaxIterationsError as e:
        print(f"  Max iterations: {e}")

    print()


def example_step_api():
    """Using the imperative step-by-step API."""
    print("=== Step API ===")

    guard = LoopGuard(
        LoopGuardConfig(
            max_iterations=100,
            recovery_mode=RecoveryMode.RAISE,
        )
    )

    for i in range(10):
        state = {"position": i, "action": f"move_{i}"}
        result = guard.step(state, output=f"action_{i}", progress_metric=float(i))
        print(f"  Step {i}: detected={result.detected if hasattr(result, 'detected') else 'N/A'}")

    print(f"  Total steps: {guard.total_steps}\n")


def example_loop_detection():
    """Demonstrate actual loop detection and recovery."""
    print("=== Loop Detection Demo ===")

    guard = LoopGuard(
        LoopGuardConfig(
            max_iterations=50,
            recovery_mode=RecoveryMode.BACKTRACK,
            backtrack_perturbation=True,
            verbose=True,
        )
    )

    @guard.protect
    def stuck_agent(state: dict) -> dict:
        """Agent that always returns the same state (infinite loop)."""
        return {"status": "thinking", "result": None}

    state = {"status": "thinking", "result": None}
    for i in range(10):
        try:
            state = stuck_agent(state)
            perturbed = state.get("__loopguard_perturbed", False)
            print(f"  Step {i}: status={state.get('status')} perturbed={perturbed}")
            if perturbed:
                print("  >> Agent was backtracked and perturbed to escape the loop!")
                break
        except (LoopDetectedError, RecoveryError, MaxIterationsError) as e:
            print(f"  Caught: {type(e).__name__}: {e}")
            break

    print()


if __name__ == "__main__":
    example_decorator()
    example_context_manager()
    example_step_api()
    example_loop_detection()
