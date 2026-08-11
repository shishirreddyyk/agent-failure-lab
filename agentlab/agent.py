"""The agent loop, and the ways it goes wrong.

The design question this exists to answer: when a long-horizon agent run ends
badly, *why* did it end badly? "The agent failed" is not actionable. The
failure modes below are, and each one has a different fix -- a budget
exhaustion means the task was too big or the plan was bad; a repeated identical
call means the model is stuck and more steps will not help; a schema violation
means the tool description is unclear.

Every run returns a classified outcome, and the eval harness aggregates them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Protocol

from .tools import ToolCallInvalid, ToolExecutionError, ToolRegistry


class FailureMode(str, Enum):
    NONE = "none"
    BUDGET_EXHAUSTED = "budget_exhausted"
    """Ran out of steps. The plan was too long or went nowhere."""

    REPEATED_CALL = "repeated_call"
    """Same tool, same arguments, no new information. More steps will not help."""

    SCHEMA_VIOLATION = "schema_violation"
    """Model kept emitting calls that do not match any tool signature."""

    TOOL_FAILURE = "tool_failure"
    """A tool genuinely failed and the agent could not route around it."""

    SUBAGENT_DEPTH = "subagent_depth"
    """Delegation nested past the allowed depth."""

    NO_ANSWER = "no_answer"
    """Agent stopped without producing a final answer."""


@dataclass
class Step:
    index: int
    kind: str  # tool_call | subagent | answer
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    observation: str = ""
    error: str | None = None
    depth: int = 0


@dataclass
class RunResult:
    answer: str | None
    failure: FailureMode
    steps: list[Step] = field(default_factory=list)
    steps_used: int = 0
    detail: str = ""

    @property
    def succeeded(self) -> bool:
        return self.failure is FailureMode.NONE and self.answer is not None


class Policy(Protocol):
    """Whatever decides the next action. A model in production, a script here."""

    def next_action(self, task: str, history: list[Step], depth: int) -> dict[str, Any]: ...


@dataclass
class Budget:
    """Shared, not per-agent.

    This is the subtle one. Give each subagent its own step budget and a parent
    that spawns ten of them has quietly authorised ten times the work -- the
    total is unbounded in the number of subagents, which is exactly the
    direction a confused agent pushes. One counter, decremented by everybody.
    """

    total_steps: int
    used: int = 0

    def take(self) -> bool:
        if self.used >= self.total_steps:
            return False
        self.used += 1
        return True

    @property
    def remaining(self) -> int:
        return max(0, self.total_steps - self.used)


class Agent:
    def __init__(
        self,
        policy: Policy,
        registry: ToolRegistry,
        max_depth: int = 2,
        repeat_threshold: int = 3,
        schema_violation_threshold: int = 3,
    ) -> None:
        self.policy = policy
        self.registry = registry
        self.max_depth = max_depth
        self.repeat_threshold = repeat_threshold
        self.schema_violation_threshold = schema_violation_threshold

    def run(self, task: str, budget: Budget, depth: int = 0) -> RunResult:
        steps: list[Step] = []
        seen: dict[tuple[str, str], int] = {}
        consecutive_schema_errors = 0

        while True:
            if not budget.take():
                return RunResult(
                    None, FailureMode.BUDGET_EXHAUSTED, steps, budget.used,
                    f"exhausted {budget.total_steps} steps at depth {depth}",
                )

            action = self.policy.next_action(task, steps, depth)
            kind = action.get("kind", "answer")

            if kind == "answer":
                answer = action.get("answer")
                steps.append(Step(len(steps), "answer", "answer", observation=str(answer)))
                if answer is None:
                    return RunResult(None, FailureMode.NO_ANSWER, steps, budget.used)
                return RunResult(str(answer), FailureMode.NONE, steps, budget.used)

            if kind == "subagent":
                if depth + 1 > self.max_depth:
                    steps.append(
                        Step(len(steps), "subagent", action.get("task", ""), depth=depth,
                             error="max depth exceeded")
                    )
                    return RunResult(
                        None, FailureMode.SUBAGENT_DEPTH, steps, budget.used,
                        f"delegation past depth {self.max_depth}",
                    )

                sub_task = str(action.get("task", ""))
                # Same budget object: the child spends the parent's steps.
                sub = self.run(sub_task, budget, depth + 1)
                steps.append(
                    Step(len(steps), "subagent", sub_task, observation=str(sub.answer),
                         error=None if sub.succeeded else sub.failure.value, depth=depth)
                )
                if not sub.succeeded:
                    return RunResult(None, sub.failure, steps, budget.used,
                                     f"subagent failed: {sub.detail or sub.failure.value}")
                continue

            # tool call
            name = str(action.get("name", ""))
            arguments = dict(action.get("arguments", {}))
            signature = (name, repr(sorted(arguments.items())))
            seen[signature] = seen.get(signature, 0) + 1

            if seen[signature] >= self.repeat_threshold:
                steps.append(Step(len(steps), "tool_call", name, arguments, depth=depth,
                                  error="repeated identical call"))
                return RunResult(
                    None, FailureMode.REPEATED_CALL, steps, budget.used,
                    f"'{name}' called {seen[signature]} times with identical arguments",
                )

            try:
                observation = self.registry.call(name, arguments)
                consecutive_schema_errors = 0
                steps.append(Step(len(steps), "tool_call", name, arguments, observation, depth=depth))
            except ToolCallInvalid as err:
                consecutive_schema_errors += 1
                # Hand the validation error back rather than aborting: one bad
                # call is recoverable and a model usually fixes it next turn.
                steps.append(Step(len(steps), "tool_call", name, arguments,
                                  observation=f"invalid call: {err}", error=str(err), depth=depth))
                if consecutive_schema_errors >= self.schema_violation_threshold:
                    return RunResult(
                        None, FailureMode.SCHEMA_VIOLATION, steps, budget.used, str(err)
                    )
            except ToolExecutionError as err:
                steps.append(Step(len(steps), "tool_call", name, arguments,
                                  observation=f"tool error: {err}", error=str(err), depth=depth))
                if action.get("fatal_on_error"):
                    return RunResult(None, FailureMode.TOOL_FAILURE, steps, budget.used, str(err))


class ScriptedPolicy:
    """Replays a fixed list of actions. Deterministic scenarios, no API key."""

    def __init__(self, actions: list[dict[str, Any]], loop_last: bool = False) -> None:
        self.actions = actions
        self.loop_last = loop_last
        self.calls = 0

    def next_action(self, task: str, history: list[Step], depth: int) -> dict[str, Any]:
        index = self.calls
        self.calls += 1
        if index < len(self.actions):
            return self.actions[index]
        if self.loop_last and self.actions:
            return self.actions[-1]
        return {"kind": "answer", "answer": None}


class FunctionPolicy:
    """Wraps a callable, for scenarios that need to react to history."""

    def __init__(self, fn: Callable[[str, list[Step], int], dict[str, Any]]) -> None:
        self.fn = fn

    def next_action(self, task: str, history: list[Step], depth: int) -> dict[str, Any]:
        return self.fn(task, history, depth)
