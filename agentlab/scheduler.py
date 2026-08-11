"""Scheduling agent tasks concurrently, with numbers to back it up.

"Handles millions of agentic tasks with low latency" is a claim about queueing
behaviour, not about the agent. Three things decide whether it holds:

**Backpressure.** An unbounded queue does not fail, it degrades -- memory climbs,
latency climbs with it, and the system dies an hour after the incident started
with no obvious moment where it broke. A bounded queue that rejects work
immediately is worse for the rejected task and much better for everything else,
because the rejection is visible and the healthy path stays fast.

**Timeouts that are enforced.** A task that hangs holds a worker forever, and
enough of those starve the pool with no error anywhere.

**Percentiles, not averages.** A mean latency hides the tail entirely, and the
tail is what a developer waiting on Devin actually experiences.
"""

from __future__ import annotations

import queue
import statistics
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable


class TaskOutcome(str, Enum):
    OK = "ok"
    FAILED = "failed"
    TIMEOUT = "timeout"
    REJECTED = "rejected"
    """Refused at submission because the queue was full. Not a failure of the
    task -- a signal that the system is over capacity right now."""


@dataclass
class TaskResult:
    task_id: int
    outcome: TaskOutcome
    value: Any = None
    error: str | None = None
    latency_s: float = 0.0
    queue_wait_s: float = 0.0


@dataclass
class SchedulerStats:
    submitted: int = 0
    completed: int = 0
    failed: int = 0
    timed_out: int = 0
    rejected: int = 0
    latencies: list[float] = field(default_factory=list)
    queue_waits: list[float] = field(default_factory=list)

    def percentile(self, values: list[float], p: float) -> float:
        if not values:
            return 0.0
        ordered = sorted(values)
        # Nearest-rank: no interpolation between samples that were never taken.
        index = min(len(ordered) - 1, int(round(p / 100.0 * len(ordered) + 0.5)) - 1)
        return ordered[max(0, index)]

    def summary(self) -> dict[str, float]:
        return {
            "submitted": self.submitted,
            "completed": self.completed,
            "failed": self.failed,
            "timed_out": self.timed_out,
            "rejected": self.rejected,
            "p50_ms": self.percentile(self.latencies, 50) * 1000,
            "p95_ms": self.percentile(self.latencies, 95) * 1000,
            "p99_ms": self.percentile(self.latencies, 99) * 1000,
            "mean_queue_wait_ms": (
                statistics.fmean(self.queue_waits) * 1000 if self.queue_waits else 0.0
            ),
        }


class TaskScheduler:
    """Bounded worker pool with a bounded queue."""

    def __init__(
        self,
        workers: int = 4,
        queue_size: int = 64,
        task_timeout_s: float = 5.0,
    ) -> None:
        if workers <= 0:
            raise ValueError("need at least one worker")
        if queue_size <= 0:
            raise ValueError("queue must hold at least one task")

        self.workers = workers
        self.task_timeout_s = task_timeout_s
        self._queue: queue.Queue = queue.Queue(maxsize=queue_size)
        self._results: dict[int, TaskResult] = {}
        self._lock = threading.Lock()
        self._stats = SchedulerStats()
        self._threads: list[threading.Thread] = []
        self._running = False
        self._next_id = 0

    # ------------------------------------------------------------- lifecycle

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        for _ in range(self.workers):
            thread = threading.Thread(target=self._worker, daemon=True)
            thread.start()
            self._threads.append(thread)

    def drain(self, timeout_s: float = 30.0) -> None:
        """Waits for queued work to finish, then stops the workers.

        Draining rather than killing: a task half-executed is worse than one
        that took a moment longer to finish.
        """
        deadline = time.monotonic() + timeout_s
        while not self._queue.empty() and time.monotonic() < deadline:
            time.sleep(0.001)
        self._running = False
        for _ in self._threads:
            self._queue.put(None)
        for thread in self._threads:
            thread.join(timeout=max(0.0, deadline - time.monotonic()))
        self._threads.clear()

    # ---------------------------------------------------------------- submit

    def submit(self, fn: Callable[[], Any]) -> int | None:
        """Returns a task id, or None when the queue is full.

        Refusing immediately is the point. Blocking here would push the
        backpressure onto the caller silently and turn a capacity problem into
        a mysterious slowdown upstream.
        """
        with self._lock:
            task_id = self._next_id
            self._next_id += 1
            self._stats.submitted += 1

        try:
            self._queue.put_nowait((task_id, fn, time.monotonic()))
            return task_id
        except queue.Full:
            with self._lock:
                self._stats.rejected += 1
                self._results[task_id] = TaskResult(task_id, TaskOutcome.REJECTED)
            return None

    def result(self, task_id: int) -> TaskResult | None:
        with self._lock:
            return self._results.get(task_id)

    @property
    def stats(self) -> SchedulerStats:
        return self._stats

    # ---------------------------------------------------------------- worker

    def _worker(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                self._queue.task_done()
                return

            task_id, fn, queued_at = item
            queue_wait = time.monotonic() - queued_at
            started = time.monotonic()

            outcome = TaskOutcome.OK
            value: Any = None
            error: str | None = None

            try:
                value = fn()
                elapsed = time.monotonic() - started
                if elapsed > self.task_timeout_s:
                    # Cooperative: a Python thread cannot be preempted, so this
                    # catches an overrun after the fact rather than cutting it
                    # short. Hard cancellation needs a process, which is what
                    # the sandbox is for.
                    outcome = TaskOutcome.TIMEOUT
            except Exception as err:
                outcome = TaskOutcome.FAILED
                error = f"{type(err).__name__}: {err}"

            latency = time.monotonic() - started
            result = TaskResult(task_id, outcome, value, error, latency, queue_wait)

            with self._lock:
                self._results[task_id] = result
                self._stats.latencies.append(latency)
                self._stats.queue_waits.append(queue_wait)
                if outcome is TaskOutcome.OK:
                    self._stats.completed += 1
                elif outcome is TaskOutcome.TIMEOUT:
                    self._stats.timed_out += 1
                else:
                    self._stats.failed += 1

            self._queue.task_done()
