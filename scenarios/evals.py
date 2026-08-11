"""Failure-mode eval harness.

The claim this repo is making is not "here is an agent." It is that when a
long-horizon run ends badly, the harness can say *which* way it ended badly, and
that the classification is right.

So the scenarios are adversarial by construction: each one is built to trigger
exactly one failure mode, and the harness asserts it got that mode and not a
neighbouring one. A classifier that reports BUDGET_EXHAUSTED for everything is
100% "accurate" at detecting failure and completely useless, which is why the
score below is per-mode rather than pass/fail.

Runs deterministically with scripted policies -- no API key, no network, so this
is a CI gate rather than something someone runs by hand occasionally.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from agentlab.agent import (
    Agent,
    Budget,
    FailureMode,
    FunctionPolicy,
    RunResult,
    ScriptedPolicy,
)
from agentlab.tools import ToolRegistry


def build_registry() -> ToolRegistry:
    reg = ToolRegistry()
    reg.register("echo", "Echoes text", {"text": str}, ("text",), lambda text: text)
    reg.register(
        "add", "Adds two numbers", {"a": float, "b": float}, ("a", "b"),
        lambda a, b: str(a + b),
    )
    reg.register(
        "flaky", "Fails every time", {}, (),
        lambda: (_ for _ in ()).throw(RuntimeError("upstream unavailable")),
    )
    return reg


@dataclass
class Scenario:
    name: str
    expected: FailureMode
    build: Callable[[ToolRegistry], tuple[Agent, Budget]]
    note: str


def _scripted(actions: list[dict[str, Any]], loop_last: bool = False, **agent_kwargs):
    def build(registry: ToolRegistry) -> tuple[Agent, Budget]:
        budget = Budget(agent_kwargs.pop("steps", 30))
        return Agent(ScriptedPolicy(actions, loop_last=loop_last), registry, **agent_kwargs), budget

    return build


def _function(fn, **agent_kwargs):
    def build(registry: ToolRegistry) -> tuple[Agent, Budget]:
        budget = Budget(agent_kwargs.pop("steps", 30))
        return Agent(FunctionPolicy(fn), registry, **agent_kwargs), budget

    return build


def _always_delegate(task, history, depth):
    return {"kind": "subagent", "task": f"deeper-{depth}"}


def _delegate_then_answer(task, history, depth):
    if depth == 1:
        return {"kind": "answer", "answer": "sub done"}
    if not any(s.kind == "subagent" for s in history):
        return {"kind": "subagent", "task": "sub"}
    return {"kind": "answer", "answer": "parent done"}


SCENARIOS: list[Scenario] = [
    Scenario(
        "clean-run",
        FailureMode.NONE,
        _scripted([
            {"kind": "tool_call", "name": "add", "arguments": {"a": 2, "b": 2}},
            {"kind": "answer", "answer": "4"},
        ]),
        "a well-behaved run must not be flagged as any failure",
    ),
    Scenario(
        "delegation-succeeds",
        FailureMode.NONE,
        _function(_delegate_then_answer),
        "a subagent that answers must not trip the depth or budget guards",
    ),
    Scenario(
        "budget-exhausted",
        FailureMode.BUDGET_EXHAUSTED,
        _scripted(
            # loop_last so the policy keeps working past the budget. Without it
            # the scripted actions run out first and the run ends as NO_ANSWER,
            # which is a different mode -- the harness caught that when this
            # scenario was first written the wrong way round.
            [{"kind": "tool_call", "name": "add", "arguments": {"a": 1, "b": 1}}],
            loop_last=True, steps=3, repeat_threshold=1000,
        ),
        "a plan longer than the budget stops on steps, not on a false loop",
    ),
    Scenario(
        "stuck-in-a-loop",
        FailureMode.REPEATED_CALL,
        _scripted(
            [{"kind": "tool_call", "name": "echo", "arguments": {"text": "same"}}],
            loop_last=True, steps=100,
        ),
        "identical calls must be caught before the budget runs out",
    ),
    Scenario(
        "schema-violation",
        FailureMode.SCHEMA_VIOLATION,
        _scripted(
            [{"kind": "tool_call", "name": "echo", "arguments": {"wrong": 1}}],
            loop_last=True, steps=100, repeat_threshold=1000,
        ),
        "malformed calls are the model's fault and get their own mode",
    ),
    Scenario(
        "unknown-tool",
        FailureMode.SCHEMA_VIOLATION,
        _scripted(
            [{"kind": "tool_call", "name": "ghost", "arguments": {}}],
            loop_last=True, steps=100, repeat_threshold=1000,
        ),
        "hallucinated tool names land in the same bucket as bad arguments",
    ),
    Scenario(
        "fatal-tool-failure",
        FailureMode.TOOL_FAILURE,
        _scripted([
            {"kind": "tool_call", "name": "flaky", "arguments": {}, "fatal_on_error": True},
        ]),
        "a genuine tool failure is the world's fault, not the model's",
    ),
    Scenario(
        "recovers-from-tool-error",
        FailureMode.NONE,
        _scripted([
            {"kind": "tool_call", "name": "flaky", "arguments": {}},
            {"kind": "answer", "answer": "routed around it"},
        ]),
        "a non-fatal tool error must not be reported as a failure",
    ),
    Scenario(
        "runaway-delegation",
        FailureMode.SUBAGENT_DEPTH,
        _function(_always_delegate, max_depth=2, steps=100),
        "unbounded delegation is caught by depth, not by exhausting the budget",
    ),
    Scenario(
        "no-answer",
        FailureMode.NO_ANSWER,
        _scripted([]),
        "stopping without answering is distinct from failing to get there",
    ),
]


@dataclass
class ScenarioOutcome:
    name: str
    expected: FailureMode
    actual: FailureMode
    steps_used: int
    note: str

    @property
    def correct(self) -> bool:
        return self.expected is self.actual


def run_scenario(scenario: Scenario) -> ScenarioOutcome:
    registry = build_registry()
    agent, budget = scenario.build(registry)
    result: RunResult = agent.run(scenario.name, budget)
    return ScenarioOutcome(
        name=scenario.name,
        expected=scenario.expected,
        actual=result.failure,
        steps_used=result.steps_used,
        note=scenario.note,
    )


def run_all() -> list[ScenarioOutcome]:
    return [run_scenario(s) for s in SCENARIOS]


def main() -> int:
    outcomes = run_all()
    width = max(len(o.name) for o in outcomes)

    print("\nfailure-mode classification\n")
    for o in outcomes:
        mark = "ok  " if o.correct else "MISS"
        print(f"  {mark} {o.name.ljust(width)}  expected {o.expected.value:<18} "
              f"got {o.actual.value:<18} ({o.steps_used} steps)")

    correct = sum(o.correct for o in outcomes)
    modes_covered = {o.expected for o in outcomes}

    print(f"\n{correct}/{len(outcomes)} classified correctly")
    print(f"{len(modes_covered)}/{len(FailureMode)} failure modes exercised")

    missed = [o for o in outcomes if not o.correct]
    if missed:
        print("\nmisclassified:")
        for o in missed:
            print(f"  {o.name}: {o.note}")

    return 0 if not missed else 1


if __name__ == "__main__":
    raise SystemExit(main())
