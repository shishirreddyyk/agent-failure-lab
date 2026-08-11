import threading
import time

import pytest

from agentlab.context import (
    ContextOverflow,
    ContextWindow,
    Segment,
    approx_tokens,
)
from agentlab.scheduler import TaskOutcome, TaskScheduler


# ------------------------------------------------------------------ context


class TestBudgeting:
    def test_stays_under_budget(self):
        window = ContextWindow(budget_tokens=200, keep_recent=2)
        window.add(Segment.SYSTEM, "s" * 100)
        for i in range(40):
            window.add(Segment.HISTORY, f"observation {i} " + "x" * 60, step_index=i)
        assert window.total_tokens() <= 200

    def test_nothing_is_evicted_while_it_fits(self):
        window = ContextWindow(budget_tokens=10_000)
        for i in range(20):
            window.add(Segment.HISTORY, f"step {i}", step_index=i)
        assert window.stats.evicted_entries == 0

    def test_token_counter_is_a_seam(self):
        window = ContextWindow(budget_tokens=100, counter=lambda text: len(text.split()))
        window.add(Segment.HISTORY, "one two three")
        assert window.total_tokens() == 3

    def test_rejects_a_nonsense_budget(self):
        with pytest.raises(ValueError):
            ContextWindow(budget_tokens=0)

    def test_approx_tokens_is_never_zero(self):
        assert approx_tokens("") >= 1
        assert approx_tokens("a") >= 1


class TestPinning:
    def test_pinned_content_survives_pressure(self):
        window = ContextWindow(budget_tokens=150, keep_recent=1)
        window.add(Segment.SYSTEM, "SYSTEM PROMPT")
        window.add(Segment.TASK, "THE TASK")
        window.add(Segment.TOOL_SCHEMA, "TOOL SCHEMAS")
        for i in range(50):
            window.add(Segment.HISTORY, "filler " * 20, step_index=i)

        rendered = window.render()
        assert "SYSTEM PROMPT" in rendered
        assert "THE TASK" in rendered
        assert "TOOL SCHEMAS" in rendered

    def test_pinned_content_larger_than_the_window_is_a_hard_error(self):
        """No eviction policy fixes this, and dropping the tool schemas to
        make room produces an agent that fails in a confusing way instead."""
        window = ContextWindow(budget_tokens=20)
        with pytest.raises(ContextOverflow, match="pinned content"):
            window.add(Segment.SYSTEM, "x" * 4000)

    def test_recent_history_is_protected(self):
        window = ContextWindow(budget_tokens=200, keep_recent=3)
        for i in range(40):
            window.add(Segment.HISTORY, f"MARKER{i} " + "x" * 60, step_index=i)

        rendered = window.render()
        # The last three must survive -- they are what the next decision uses.
        for i in (37, 38, 39):
            assert f"MARKER{i}" in rendered

    def test_old_history_is_evicted_first(self):
        window = ContextWindow(budget_tokens=200, keep_recent=2)
        for i in range(40):
            window.add(Segment.HISTORY, f"MARKER{i} " + "x" * 60, step_index=i)
        assert "MARKER0" not in window.render()


class TestCompaction:
    def test_eviction_leaves_a_marker(self):
        window = ContextWindow(budget_tokens=200, keep_recent=2)
        for i in range(30):
            window.add(Segment.HISTORY, f"step {i} " + "x" * 60, step_index=i)

        assert "[compacted:" in window.render()
        assert window.stats.compaction_markers >= 1

    def test_the_marker_tells_the_agent_not_to_repeat_the_work(self):
        """Silently dropping an observation makes the agent re-run the tool,
        which the failure classifier then reports as REPEATED_CALL -- a symptom
        of a context bug rather than a stuck model."""
        window = ContextWindow(budget_tokens=200, keep_recent=2)
        for i in range(30):
            window.add(Segment.HISTORY, f"step {i} " + "x" * 60, step_index=i)

        assert "Do not repeat them" in window.render()

    def test_the_marker_names_the_step_range(self):
        window = ContextWindow(budget_tokens=200, keep_recent=2)
        for i in range(30):
            window.add(Segment.HISTORY, f"step {i} " + "x" * 60, step_index=i)
        assert "steps 0-" in window.render()

    def test_stats_report_what_was_reclaimed(self):
        window = ContextWindow(budget_tokens=200, keep_recent=2)
        for i in range(30):
            window.add(Segment.HISTORY, f"step {i} " + "x" * 60, step_index=i)

        assert window.stats.evicted_entries > 0
        assert window.stats.tokens_reclaimed > 0
        assert window.stats.final_tokens <= 200

    def test_repeated_pressure_does_not_grow_markers_without_bound(self):
        window = ContextWindow(budget_tokens=300, keep_recent=2)
        for i in range(200):
            window.add(Segment.HISTORY, f"step {i} " + "x" * 60, step_index=i)

        markers = window.render().count("[compacted:")
        assert window.total_tokens() <= 300
        assert markers < 20


# ---------------------------------------------------------------- scheduler


class TestSchedulerBasics:
    def test_runs_submitted_work(self):
        scheduler = TaskScheduler(workers=2, queue_size=16)
        scheduler.start()
        ids = [scheduler.submit(lambda i=i: i * 2) for i in range(10)]
        scheduler.drain()

        assert all(i is not None for i in ids)
        assert scheduler.stats.completed == 10
        assert scheduler.result(ids[3]).value == 6

    def test_records_a_failure_without_stopping_the_pool(self):
        scheduler = TaskScheduler(workers=2, queue_size=16)
        scheduler.start()

        def boom():
            raise RuntimeError("nope")

        bad = scheduler.submit(boom)
        good = [scheduler.submit(lambda: 1) for _ in range(5)]
        scheduler.drain()

        assert scheduler.result(bad).outcome is TaskOutcome.FAILED
        assert "RuntimeError" in scheduler.result(bad).error
        assert scheduler.stats.completed == len(good)

    def test_rejects_a_bad_configuration(self):
        with pytest.raises(ValueError):
            TaskScheduler(workers=0)
        with pytest.raises(ValueError):
            TaskScheduler(queue_size=0)

    def test_drain_is_idempotent(self):
        scheduler = TaskScheduler(workers=2)
        scheduler.start()
        scheduler.submit(lambda: 1)
        scheduler.drain()
        scheduler.drain()


class TestBackpressure:
    def test_a_full_queue_rejects_rather_than_growing(self):
        """An unbounded queue does not fail, it degrades -- and dies an hour
        after the incident started with no obvious moment where it broke."""
        gate = threading.Event()
        scheduler = TaskScheduler(workers=1, queue_size=4)
        scheduler.start()

        for _ in range(5):
            scheduler.submit(lambda: gate.wait(timeout=2))
        rejected = [scheduler.submit(lambda: 1) for _ in range(20)]

        gate.set()
        scheduler.drain()

        assert any(r is None for r in rejected)
        assert scheduler.stats.rejected > 0

    def test_a_rejection_is_recorded_not_lost(self):
        gate = threading.Event()
        scheduler = TaskScheduler(workers=1, queue_size=2)
        scheduler.start()
        for _ in range(3):
            scheduler.submit(lambda: gate.wait(timeout=2))

        ids_before = scheduler.stats.submitted
        for _ in range(10):
            scheduler.submit(lambda: 1)

        gate.set()
        scheduler.drain()
        assert scheduler.stats.submitted > ids_before
        assert scheduler.stats.rejected > 0

    def test_healthy_work_still_completes_under_rejection(self):
        gate = threading.Event()
        scheduler = TaskScheduler(workers=2, queue_size=4)
        scheduler.start()
        for _ in range(4):
            scheduler.submit(lambda: gate.wait(timeout=2))
        for _ in range(20):
            scheduler.submit(lambda: 1)
        gate.set()
        scheduler.drain()

        assert scheduler.stats.completed > 0


class TestLatency:
    def test_percentiles_are_reported(self):
        scheduler = TaskScheduler(workers=4, queue_size=256)
        scheduler.start()
        for _ in range(200):
            scheduler.submit(lambda: time.sleep(0.001))
        scheduler.drain()

        summary = scheduler.stats.summary()
        assert summary["p50_ms"] > 0
        assert summary["p99_ms"] >= summary["p95_ms"] >= summary["p50_ms"]

    def test_a_slow_task_is_flagged_as_a_timeout(self):
        scheduler = TaskScheduler(workers=1, queue_size=8, task_timeout_s=0.05)
        scheduler.start()
        slow = scheduler.submit(lambda: time.sleep(0.2))
        scheduler.drain()

        assert scheduler.result(slow).outcome is TaskOutcome.TIMEOUT
        assert scheduler.stats.timed_out == 1

    def test_queue_wait_is_measured_separately_from_execution(self):
        """Time spent waiting is not time spent working, and conflating them
        makes a capacity problem look like a slow task."""
        scheduler = TaskScheduler(workers=1, queue_size=32)
        scheduler.start()
        ids = [scheduler.submit(lambda: time.sleep(0.005)) for _ in range(10)]
        scheduler.drain()

        last = scheduler.result(ids[-1])
        assert last.queue_wait_s > last.latency_s

    def test_concurrency_actually_helps(self):
        def timed(workers: int) -> float:
            scheduler = TaskScheduler(workers=workers, queue_size=256)
            scheduler.start()
            started = time.monotonic()
            for _ in range(40):
                scheduler.submit(lambda: time.sleep(0.005))
            scheduler.drain()
            return time.monotonic() - started

        assert timed(8) < timed(1)
