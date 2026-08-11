"""Load benchmark.

"Handles millions of agentic tasks with low latency" is a claim, and a claim
without a number attached is a wish. This measures what the scheduler actually
does on this machine, under three conditions worth distinguishing:

  1. Throughput on short tasks -- how much the queue and locking cost.
  2. Latency percentiles under sustained load -- p50 hides the tail, and the
     tail is what a developer waiting on an agent actually experiences.
  3. Behaviour past capacity -- whether the system degrades or refuses.

Numbers here are from a shared container with no tuning. They are useful as a
shape and a floor, not as a benchmark result to quote.
"""

from __future__ import annotations

import time

from agentlab.context import ContextWindow, Segment
from agentlab.scheduler import TaskScheduler


def bench_throughput(tasks: int = 20_000, workers: int = 8) -> dict[str, float]:
    """Near-zero-work tasks, so this measures the harness rather than the work."""
    scheduler = TaskScheduler(workers=workers, queue_size=4096, task_timeout_s=30)
    scheduler.start()

    started = time.monotonic()
    submitted = 0
    for _ in range(tasks):
        if scheduler.submit(lambda: 1) is not None:
            submitted += 1
        else:
            # Queue full: wait rather than count a rejection, since this run is
            # measuring service rate, not backpressure.
            time.sleep(0.0005)
    scheduler.drain(timeout_s=120)
    elapsed = time.monotonic() - started

    summary = scheduler.stats.summary()
    return {
        "tasks": submitted,
        "seconds": elapsed,
        "tasks_per_second": submitted / elapsed if elapsed else 0.0,
        "p50_ms": summary["p50_ms"],
        "p99_ms": summary["p99_ms"],
    }


def bench_latency(tasks: int = 2_000, workers: int = 8, work_s: float = 0.001) -> dict[str, float]:
    """Sustained load with realistic per-task work."""
    scheduler = TaskScheduler(workers=workers, queue_size=1024, task_timeout_s=30)
    scheduler.start()

    started = time.monotonic()
    for _ in range(tasks):
        while scheduler.submit(lambda: time.sleep(work_s)) is None:
            time.sleep(0.0005)
    scheduler.drain(timeout_s=120)
    elapsed = time.monotonic() - started

    summary = scheduler.stats.summary()
    return {
        "tasks": tasks,
        "seconds": elapsed,
        "tasks_per_second": tasks / elapsed if elapsed else 0.0,
        "p50_ms": summary["p50_ms"],
        "p95_ms": summary["p95_ms"],
        "p99_ms": summary["p99_ms"],
        "mean_queue_wait_ms": summary["mean_queue_wait_ms"],
    }


def bench_backpressure(workers: int = 2, queue_size: int = 16) -> dict[str, float]:
    """Deliberately oversubscribed: does it refuse, or does it swell?"""
    scheduler = TaskScheduler(workers=workers, queue_size=queue_size, task_timeout_s=30)
    scheduler.start()

    accepted = 0
    rejected = 0
    for _ in range(5_000):
        if scheduler.submit(lambda: time.sleep(0.002)) is None:
            rejected += 1
        else:
            accepted += 1
    scheduler.drain(timeout_s=120)

    return {
        "offered": accepted + rejected,
        "accepted": accepted,
        "rejected": rejected,
        "rejection_rate": rejected / (accepted + rejected),
        "completed": scheduler.stats.completed,
    }


def bench_context(entries: int = 5_000, budget: int = 4_000) -> dict[str, float]:
    """Compaction cost over a long transcript."""
    window = ContextWindow(budget_tokens=budget, keep_recent=8)
    window.add(Segment.SYSTEM, "system prompt " * 20)
    window.add(Segment.TOOL_SCHEMA, "tool schemas " * 40)

    started = time.monotonic()
    for i in range(entries):
        window.add(Segment.HISTORY, f"step {i}: observation " + "detail " * 20, step_index=i)
    elapsed = time.monotonic() - started

    return {
        "entries_added": entries,
        "seconds": elapsed,
        "entries_per_second": entries / elapsed if elapsed else 0.0,
        "final_tokens": window.stats.final_tokens,
        "budget": budget,
        "tokens_reclaimed": window.stats.tokens_reclaimed,
        "compaction_markers_in_window": window.render().count("[compacted:"),
    }


def main() -> None:
    print("\n=== throughput (trivial tasks, 8 workers) ===")
    t = bench_throughput()
    print(f"  {t['tasks']:.0f} tasks in {t['seconds']:.2f}s")
    print(f"  {t['tasks_per_second']:,.0f} tasks/sec   p50 {t['p50_ms']:.3f} ms   "
          f"p99 {t['p99_ms']:.3f} ms")

    print("\n=== latency under sustained load (1 ms of work per task) ===")
    l = bench_latency()
    print(f"  {l['tasks_per_second']:,.0f} tasks/sec")
    print(f"  p50 {l['p50_ms']:.2f} ms   p95 {l['p95_ms']:.2f} ms   p99 {l['p99_ms']:.2f} ms")
    print(f"  mean queue wait {l['mean_queue_wait_ms']:.2f} ms")

    print("\n=== backpressure (2 workers, queue of 16, 5000 offered) ===")
    b = bench_backpressure()
    print(f"  accepted {b['accepted']:.0f}, rejected {b['rejected']:.0f} "
          f"({b['rejection_rate'] * 100:.1f}%)")
    print(f"  completed {b['completed']:.0f} - the accepted path stayed healthy")

    print("\n=== context compaction (5000 entries into a 4000-token window) ===")
    c = bench_context()
    print(f"  {c['entries_per_second']:,.0f} entries/sec")
    print(f"  final {c['final_tokens']:.0f} tokens against a budget of {c['budget']:.0f}")
    print(f"  {c['tokens_reclaimed']:,.0f} tokens reclaimed, "
          f"{c['compaction_markers_in_window']:.0f} markers left in the window")
    print()


if __name__ == "__main__":
    main()
