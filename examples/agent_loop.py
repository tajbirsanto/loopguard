"""Simulated AI agent loop scenario.

Demonstrates how LoopGuard protects an AI agent that can get stuck
in repetitive reasoning cycles.
"""

from loopguard import LoopGuard, LoopGuardConfig
from loopguard.config import RecoveryMode
from loopguard.exceptions import LoopDetectedError, RecoveryError


class SimpleAgent:
    """A toy agent that can get stuck in a reasoning loop."""

    def __init__(self):
        self.memory: list[str] = []
        self.state = {"phase": "plan", "attempts": 0, "goal": "solve_puzzle"}

    def think(self, state: dict) -> dict:
        """Simulate one reasoning step.

        When attempts > 5, the agent gets 'stuck' and starts repeating.
        """
        phase = state["phase"]
        attempts = state["attempts"]

        if phase == "plan" and attempts < 5:
            # Making progress
            return {
                "phase": "execute",
                "attempts": attempts + 1,
                "goal": state["goal"],
                "plan": f"plan_v{attempts + 1}",
            }
        elif phase == "execute" and attempts < 5:
            return {
                "phase": "plan",
                "attempts": attempts + 1,
                "goal": state["goal"],
                "result": f"partial_{attempts}",
            }
        else:
            # Stuck! Keep returning the same state
            return {
                "phase": "plan",
                "attempts": attempts,
                "goal": state["goal"],
                "stuck": True,
            }


def run_unprotected():
    """Run the agent without LoopGuard — gets stuck forever."""
    print("=== Unprotected Agent (limited to 20 steps) ===")
    agent = SimpleAgent()
    state = agent.state
    for i in range(20):
        state = agent.think(state)
        stuck = state.get("stuck", False)
        print(f"  Step {i:2d}: phase={state['phase']:8s} attempts={state['attempts']} stuck={stuck}")
        if i > 15:
            print("  ... would continue forever without intervention")
            break
    print()


def run_protected():
    """Run the agent with LoopGuard — automatically recovers."""
    print("=== Protected Agent (LoopGuard enabled) ===")
    agent = SimpleAgent()

    guard = LoopGuard(
        LoopGuardConfig(
            max_iterations=50,
            recovery_mode=RecoveryMode.FALLBACK,
            fallback_handler=lambda state: {
                "phase": "plan",
                "attempts": 0,
                "goal": state.get("goal", "solve_puzzle"),
                "reset": True,
            },
        )
    )

    state = agent.state
    resets = 0

    with guard.session() as session:
        for i in range(30):
            state = agent.think(state)
            try:
                result = session.checkpoint(state, output=state.get("phase"))
            except LoopDetectedError:
                print(f"  Step {i}: LOOP DETECTED — but mode is RAISE")
                break

            if hasattr(result, "recovered") and result.recovered:
                resets += 1
                state = result.restored_state
                agent.state = state
                print(f"  Step {i:2d}: RECOVERED via fallback (reset #{resets})")
            else:
                stuck = state.get("stuck", False)
                print(f"  Step {i:2d}: phase={state['phase']:8s} attempts={state['attempts']} stuck={stuck}")

            if resets >= 3:
                print("  Agent reset 3 times — stopping.")
                break

    print(f"\n  Total resets: {resets}")
    print(f"  Total steps: {guard.total_steps}\n")


if __name__ == "__main__":
    run_unprotected()
    run_protected()
