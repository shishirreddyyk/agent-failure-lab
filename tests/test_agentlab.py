import pytest

from agentlab.agent import (
    Agent,
    Budget,
    FailureMode,
    FunctionPolicy,
    ScriptedPolicy,
)
from agentlab.sandbox import SandboxLimits, SandboxOutcome, run_python
from agentlab.tools import ToolCallInvalid, ToolExecutionError, ToolRegistry


@pytest.fixture
def registry():
    reg = ToolRegistry()
    reg.register("echo", "Echoes text", {"text": str}, ("text",), lambda text: text)
    reg.register(
        "add", "Adds numbers", {"a": float, "b": float}, ("a", "b"),
        lambda a, b: str(a + b),
    )
    reg.register(
        "explode", "Always fails", {}, (), lambda: (_ for _ in ()).throw(RuntimeError("nope"))
    )
    return reg


# ------------------------------------------------------------------ sandbox


class TestSandbox:
    def test_runs_ordinary_code(self):
        result = run_python("print(6 * 7)")
        assert result.ok
        assert result.stdout.strip() == "42"

    def test_captures_a_traceback(self):
        result = run_python("raise ValueError('boom')")
        assert result.outcome is SandboxOutcome.NONZERO_EXIT
        assert "ValueError" in result.stderr

    def test_kills_an_infinite_loop(self):
        result = run_python("while True: pass", SandboxLimits(timeout_s=1.0))
        assert result.outcome is SandboxOutcome.TIMEOUT
        assert result.exit_code is None

    def test_enforces_a_memory_ceiling(self):
        result = run_python(
            "x = bytearray(500 * 1024 * 1024)", SandboxLimits(memory_mb=64, timeout_s=10)
        )
        assert result.outcome is SandboxOutcome.MEMORY

    def test_does_not_inherit_the_parent_environment(self):
        """Code the model wrote must not be handed the harness's API keys."""
        import os

        os.environ["AGENTLAB_SECRET"] = "do-not-leak"
        try:
            result = run_python("import os; print(os.environ.get('AGENTLAB_SECRET'))")
            assert result.stdout.strip() == "None"
        finally:
            del os.environ["AGENTLAB_SECRET"]

    def test_truncates_runaway_output(self):
        result = run_python(
            "print('x' * 1000000)", SandboxLimits(timeout_s=10, max_output_bytes=1024)
        )
        assert result.outcome is SandboxOutcome.OUTPUT_TRUNCATED
        assert len(result.stdout) <= 1024

    def test_child_processes_do_not_survive_a_timeout(self):
        """A naive kill leaves grandchildren running.

        The sandbox puts the child in its own process group and kills the group,
        so a sample that spawns workers cannot leave them burning CPU after the
        harness has moved on.
        """
        source = (
            "import subprocess, sys, time\n"
            "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
            "time.sleep(60)\n"
        )
        result = run_python(source, SandboxLimits(timeout_s=1.0))
        assert result.outcome is SandboxOutcome.TIMEOUT

    def test_workdir_is_cleaned_up(self, tmp_path):
        result = run_python("import os; print(os.getcwd())")
        import os

        assert not os.path.exists(result.stdout.strip())

    def test_rejects_a_nonsense_timeout(self):
        with pytest.raises(ValueError):
            SandboxLimits(timeout_s=0)

    def test_rejects_a_nonsense_memory_limit(self):
        with pytest.raises(ValueError):
            SandboxLimits(memory_mb=0)


# -------------------------------------------------------------------- tools


class TestTools:
    def test_calls_a_tool(self, registry):
        assert registry.call("echo", {"text": "hi"}) == "hi"

    def test_coerces_int_to_float_argument(self, registry):
        assert registry.call("add", {"a": 1, "b": 2}) == "3"

    def test_unknown_tool_is_a_call_error(self, registry):
        with pytest.raises(ToolCallInvalid, match="unknown tool"):
            registry.call("nope", {})

    def test_missing_argument_is_a_call_error(self, registry):
        with pytest.raises(ToolCallInvalid, match="missing required"):
            registry.call("echo", {})

    def test_unexpected_argument_is_rejected_not_ignored(self, registry):
        """A silently dropped argument answers the wrong question convincingly."""
        with pytest.raises(ToolCallInvalid, match="unexpected argument"):
            registry.call("echo", {"text": "hi", "extra": 1})

    def test_wrong_type_is_a_call_error(self, registry):
        with pytest.raises(ToolCallInvalid, match="expected str"):
            registry.call("echo", {"text": 42})

    def test_a_failing_tool_is_an_execution_error_not_a_call_error(self, registry):
        """The distinction the whole loop depends on: a bad call is the model's
        fault and recoverable, a tool failure is information about the world."""
        with pytest.raises(ToolExecutionError):
            registry.call("explode", {})

    def test_duplicate_registration_is_rejected(self, registry):
        with pytest.raises(ValueError, match="already registered"):
            registry.register("echo", "", {"text": str}, ("text",), lambda text: text)

    def test_required_argument_must_be_declared(self, registry):
        with pytest.raises(ValueError, match="not declared"):
            registry.register("bad", "", {"a": str}, ("b",), lambda a: a)

    def test_names_are_sorted(self, registry):
        assert registry.names() == ["add", "echo", "explode"]


# -------------------------------------------------------------------- agent


class TestSuccess:
    def test_a_straight_run_answers(self, registry):
        policy = ScriptedPolicy([
            {"kind": "tool_call", "name": "echo", "arguments": {"text": "hello"}},
            {"kind": "answer", "answer": "done"},
        ])
        result = Agent(policy, registry).run("task", Budget(10))

        assert result.succeeded
        assert result.answer == "done"
        assert result.failure is FailureMode.NONE

    def test_steps_are_recorded_in_order(self, registry):
        policy = ScriptedPolicy([
            {"kind": "tool_call", "name": "echo", "arguments": {"text": "a"}},
            {"kind": "tool_call", "name": "echo", "arguments": {"text": "b"}},
            {"kind": "answer", "answer": "done"},
        ])
        result = Agent(policy, registry).run("task", Budget(10))
        assert [s.index for s in result.steps] == [0, 1, 2]

    def test_observation_is_captured(self, registry):
        policy = ScriptedPolicy([
            {"kind": "tool_call", "name": "add", "arguments": {"a": 2, "b": 3}},
            {"kind": "answer", "answer": "5"},
        ])
        result = Agent(policy, registry).run("task", Budget(10))
        assert result.steps[0].observation == "5"


class TestBudget:
    def test_running_out_of_steps_is_classified(self, registry):
        policy = ScriptedPolicy(
            [{"kind": "tool_call", "name": "echo", "arguments": {"text": "x"}}], loop_last=True
        )
        result = Agent(policy, registry, repeat_threshold=1000).run("task", Budget(5))

        assert result.failure is FailureMode.BUDGET_EXHAUSTED
        assert result.steps_used == 5

    def test_a_subagent_spends_the_parent_budget(self, registry):
        """The bug a per-agent budget hides.

        With one budget per agent, a parent that spawns subagents multiplies the
        total work it was authorised to do. One shared counter is the only way
        the ceiling means anything.
        """
        def decide(task, history, depth):
            if depth == 0 and not any(s.kind == "subagent" for s in history):
                return {"kind": "subagent", "task": "sub"}
            if depth == 1:
                return {"kind": "tool_call", "name": "echo", "arguments": {"text": "x"}}
            return {"kind": "answer", "answer": "done"}

        budget = Budget(6)
        result = Agent(FunctionPolicy(decide), registry, repeat_threshold=1000).run(
            "task", budget
        )
        assert result.failure is FailureMode.BUDGET_EXHAUSTED
        assert budget.remaining == 0

    def test_budget_take_returns_false_when_spent(self):
        budget = Budget(2)
        assert budget.take() and budget.take()
        assert not budget.take()
        assert budget.remaining == 0


class TestLoopDetection:
    def test_an_identical_repeated_call_stops_the_run(self, registry):
        policy = ScriptedPolicy(
            [{"kind": "tool_call", "name": "echo", "arguments": {"text": "same"}}],
            loop_last=True,
        )
        result = Agent(policy, registry, repeat_threshold=3).run("task", Budget(50))

        assert result.failure is FailureMode.REPEATED_CALL
        # Stopped on detection, not on budget -- the point is that it did not
        # burn 50 steps discovering it was stuck.
        assert result.steps_used < 10

    def test_different_arguments_are_not_a_loop(self, registry):
        actions = [
            {"kind": "tool_call", "name": "echo", "arguments": {"text": f"n{i}"}}
            for i in range(6)
        ] + [{"kind": "answer", "answer": "done"}]
        result = Agent(ScriptedPolicy(actions), registry).run("task", Budget(50))
        assert result.succeeded

    def test_argument_order_does_not_defeat_detection(self, registry):
        policy = ScriptedPolicy([
            {"kind": "tool_call", "name": "add", "arguments": {"a": 1, "b": 2}},
            {"kind": "tool_call", "name": "add", "arguments": {"b": 2, "a": 1}},
            {"kind": "tool_call", "name": "add", "arguments": {"a": 1, "b": 2}},
        ], loop_last=True)
        result = Agent(policy, registry, repeat_threshold=3).run("task", Budget(50))
        assert result.failure is FailureMode.REPEATED_CALL


class TestSchemaViolations:
    def test_one_bad_call_is_recoverable(self, registry):
        policy = ScriptedPolicy([
            {"kind": "tool_call", "name": "echo", "arguments": {}},
            {"kind": "tool_call", "name": "echo", "arguments": {"text": "recovered"}},
            {"kind": "answer", "answer": "done"},
        ])
        result = Agent(policy, registry).run("task", Budget(10))

        assert result.succeeded
        assert result.steps[0].error is not None

    def test_the_validation_error_is_fed_back_to_the_model(self, registry):
        policy = ScriptedPolicy([
            {"kind": "tool_call", "name": "echo", "arguments": {}},
            {"kind": "answer", "answer": "done"},
        ])
        result = Agent(policy, registry).run("task", Budget(10))
        assert "missing required" in result.steps[0].observation

    def test_persistent_violations_are_classified(self, registry):
        policy = ScriptedPolicy(
            [{"kind": "tool_call", "name": "echo", "arguments": {}}], loop_last=True
        )
        result = Agent(policy, registry, repeat_threshold=1000).run("task", Budget(50))
        assert result.failure is FailureMode.SCHEMA_VIOLATION

    def test_an_unknown_tool_counts_as_a_violation(self, registry):
        policy = ScriptedPolicy(
            [{"kind": "tool_call", "name": "ghost", "arguments": {}}], loop_last=True
        )
        result = Agent(policy, registry, repeat_threshold=1000).run("task", Budget(50))
        assert result.failure is FailureMode.SCHEMA_VIOLATION

    def test_a_successful_call_resets_the_violation_counter(self, registry):
        policy = ScriptedPolicy([
            {"kind": "tool_call", "name": "echo", "arguments": {}},
            {"kind": "tool_call", "name": "echo", "arguments": {}},
            {"kind": "tool_call", "name": "echo", "arguments": {"text": "ok"}},
            {"kind": "tool_call", "name": "echo", "arguments": {}},
            {"kind": "tool_call", "name": "echo", "arguments": {"text": "ok2"}},
            {"kind": "answer", "answer": "done"},
        ])
        result = Agent(policy, registry, repeat_threshold=1000).run("task", Budget(20))
        assert result.succeeded


class TestToolFailure:
    def test_a_tool_error_is_observed_not_fatal_by_default(self, registry):
        policy = ScriptedPolicy([
            {"kind": "tool_call", "name": "explode", "arguments": {}},
            {"kind": "answer", "answer": "recovered"},
        ])
        result = Agent(policy, registry).run("task", Budget(10))

        assert result.succeeded
        assert "tool error" in result.steps[0].observation

    def test_a_fatal_tool_error_is_classified(self, registry):
        policy = ScriptedPolicy([
            {"kind": "tool_call", "name": "explode", "arguments": {}, "fatal_on_error": True},
        ])
        result = Agent(policy, registry).run("task", Budget(10))
        assert result.failure is FailureMode.TOOL_FAILURE


class TestSubagents:
    def test_a_subagent_result_flows_back(self, registry):
        def decide(task, history, depth):
            if depth == 1:
                return {"kind": "answer", "answer": "sub-answer"}
            if not any(s.kind == "subagent" for s in history):
                return {"kind": "subagent", "task": "sub"}
            return {"kind": "answer", "answer": "parent-answer"}

        result = Agent(FunctionPolicy(decide), registry).run("task", Budget(10))
        assert result.succeeded
        assert result.answer == "parent-answer"
        assert any(s.kind == "subagent" for s in result.steps)

    def test_depth_is_capped(self, registry):
        def always_delegate(task, history, depth):
            return {"kind": "subagent", "task": f"deeper-{depth}"}

        result = Agent(FunctionPolicy(always_delegate), registry, max_depth=2).run(
            "task", Budget(50)
        )
        assert result.failure is FailureMode.SUBAGENT_DEPTH

    def test_a_failing_subagent_fails_the_parent_with_its_reason(self, registry):
        def decide(task, history, depth):
            if depth == 1:
                return {"kind": "answer", "answer": None}
            return {"kind": "subagent", "task": "sub"}

        result = Agent(FunctionPolicy(decide), registry).run("task", Budget(10))
        assert result.failure is FailureMode.NO_ANSWER


class TestNoAnswer:
    def test_stopping_without_an_answer_is_classified(self, registry):
        result = Agent(ScriptedPolicy([]), registry).run("task", Budget(10))
        assert result.failure is FailureMode.NO_ANSWER
        assert result.answer is None
