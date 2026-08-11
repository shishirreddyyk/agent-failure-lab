"""The benchmark has to keep working, so it runs in CI at reduced size.

Invariants only. Asserting a throughput number would make the suite fail
whenever CI is busy, which trains people to ignore it.
"""

from scenarios.benchmark import (
    bench_backpressure,
    bench_context,
    bench_latency,
    bench_throughput,
)


def test_throughput_completes_every_task():
    result = bench_throughput(tasks=2000, workers=4)
    assert result["tasks"] == 2000
    assert result["tasks_per_second"] > 0


def test_latency_percentiles_are_ordered():
    result = bench_latency(tasks=200, workers=4)
    assert result["p99_ms"] >= result["p95_ms"] >= result["p50_ms"] > 0


def test_backpressure_refuses_rather_than_swelling():
    """Under deliberate oversubscription the system must say no."""
    result = bench_backpressure(workers=2, queue_size=8)
    assert result["rejected"] > 0
    assert result["completed"] == result["accepted"]


def test_compaction_holds_the_budget_over_a_long_run():
    result = bench_context(entries=1000, budget=2000)
    assert result["final_tokens"] <= result["budget"]
    assert result["tokens_reclaimed"] > 0


def test_markers_do_not_accumulate():
    """Merging is what stops a long run filling the window with notes about
    what used to be in the window."""
    result = bench_context(entries=2000, budget=2000)
    assert result["compaction_markers_in_window"] <= 3
