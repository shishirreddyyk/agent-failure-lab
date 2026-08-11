"""Sandboxed execution of agent-generated code.

An agent that writes code will eventually write code that loops forever, forks,
allocates until the machine swaps, or writes outside its working directory. None
of those are exotic -- they are what a model does on a bad sample, and a harness
that assumes otherwise takes the host down with it.

The isolation here is process-level, which is the honest limit of what pure
Python gives you. A real deployment wants a container or a microVM; this
enforces the boundaries that can be enforced from the parent process and is
explicit about the rest.
"""

from __future__ import annotations

import os
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from enum import Enum


class SandboxOutcome(str, Enum):
    OK = "ok"
    NONZERO_EXIT = "nonzero_exit"
    TIMEOUT = "timeout"
    MEMORY = "memory"
    OUTPUT_TRUNCATED = "output_truncated"


@dataclass(frozen=True)
class SandboxResult:
    outcome: SandboxOutcome
    stdout: str
    stderr: str
    exit_code: int | None
    duration_s: float

    @property
    def ok(self) -> bool:
        return self.outcome is SandboxOutcome.OK


@dataclass(frozen=True)
class SandboxLimits:
    timeout_s: float = 5.0
    memory_mb: int = 256
    max_output_bytes: int = 64 * 1024
    max_processes: int = 32

    def __post_init__(self) -> None:
        if self.timeout_s <= 0:
            raise ValueError("timeout must be positive")
        if self.memory_mb <= 0:
            raise ValueError("memory limit must be positive")


def _uid_task_baseline() -> int:
    """Best-effort count of tasks already charged to our real UID.

    RLIMIT_NPROC caps processes per real user ID for the whole host, not per
    sandbox, and the kernel charges it per *task* -- a thread counts the same
    as a process. On a busy machine (a CI runner runs plenty of, often
    multi-threaded, processes as the same user) an absolute cap is either
    meaningless or already below the live tally, so the sandboxed child cannot
    fork at all and dies with EAGAIN instead of reaching the behaviour under
    test. Measuring the live task count lets max_processes mean "tasks this
    sandbox may add" regardless of host load. Counts threads via
    /proc/<pid>/task, not just top-level processes, since undercounting here
    reintroduces the very fork failure this exists to avoid. Falls back to 0
    (an absolute cap) when the count is unavailable, e.g. off Linux.
    """
    try:
        uid = os.getuid()
        total = 0
        for entry in os.listdir("/proc"):
            if not entry.isdigit():
                continue
            try:
                if os.stat(f"/proc/{entry}").st_uid != uid:
                    continue
                total += len(os.listdir(f"/proc/{entry}/task"))
            except OSError:
                # Process exited mid-scan, or its task dir is unreadable.
                continue
        return total
    except OSError:
        return 0


def _apply_limits(limits: SandboxLimits):
    """Runs in the child between fork and exec."""

    # Computed in the parent: the child's post-fork preexec must stay
    # async-signal-safe, so it only calls setrlimit with a precomputed number.
    nproc_cap = _uid_task_baseline() + limits.max_processes
    # Never raise the soft limit above the inherited hard limit -- setrlimit
    # would fail; and if the host's own cap is the tighter one, respect it.
    hard = resource.getrlimit(resource.RLIMIT_NPROC)[1]
    if hard != resource.RLIM_INFINITY:
        nproc_cap = min(nproc_cap, hard)

    def preexec() -> None:
        # New process group. Killing the leader alone leaves grandchildren
        # running -- an agent that shells out to something that spawns its own
        # workers escapes a naive kill and keeps burning CPU after the harness
        # has moved on.
        os.setsid()

        as_bytes = limits.memory_mb * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (as_bytes, as_bytes))
        resource.setrlimit(resource.RLIMIT_NPROC, (nproc_cap, nproc_cap))
        # No core dumps: a segfaulting sample should not fill the disk.
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

    return preexec


def run_python(
    source: str,
    limits: SandboxLimits | None = None,
    env: dict[str, str] | None = None,
) -> SandboxResult:
    """Executes `source` in a throwaway directory under the given limits."""
    limits = limits or SandboxLimits()
    workdir = tempfile.mkdtemp(prefix="agentlab-")
    script = os.path.join(workdir, "main.py")
    with open(script, "w", encoding="utf-8") as fh:
        fh.write(source)

    # Deliberately minimal environment. Inheriting the parent's env leaks API
    # keys into code the model wrote, which is the kind of mistake that only
    # shows up in an incident review.
    child_env = {"PATH": "/usr/bin:/bin", "HOME": workdir, "PYTHONDONTWRITEBYTECODE": "1"}
    if env:
        child_env.update(env)

    started = os.times().elapsed
    proc = subprocess.Popen(
        [sys.executable, "-I", script],
        cwd=workdir,
        env=child_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        preexec_fn=_apply_limits(limits),
        text=True,
    )

    truncated = False
    try:
        stdout, stderr = proc.communicate(timeout=limits.timeout_s)
        outcome = SandboxOutcome.OK if proc.returncode == 0 else SandboxOutcome.NONZERO_EXIT
        exit_code = proc.returncode
    except subprocess.TimeoutExpired:
        # Kill the whole group, then reap. SIGKILL rather than SIGTERM because a
        # runaway sample is under no obligation to handle a signal.
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except ProcessLookupError:
            pass
        stdout, stderr = proc.communicate()
        outcome = SandboxOutcome.TIMEOUT
        exit_code = None
    finally:
        shutil.rmtree(workdir, ignore_errors=True)

    if len(stdout) > limits.max_output_bytes:
        stdout = stdout[: limits.max_output_bytes]
        truncated = True
    if len(stderr) > limits.max_output_bytes:
        stderr = stderr[: limits.max_output_bytes]
        truncated = True

    # An out-of-memory kill surfaces as MemoryError from the interpreter rather
    # than a distinct signal, so classify it here instead of leaving it as a
    # generic nonzero exit an operator has to decode.
    if outcome is SandboxOutcome.NONZERO_EXIT and "MemoryError" in stderr:
        outcome = SandboxOutcome.MEMORY

    if truncated and outcome is SandboxOutcome.OK:
        outcome = SandboxOutcome.OUTPUT_TRUNCATED

    duration = os.times().elapsed - started
    return SandboxResult(
        outcome=outcome,
        stdout=stdout,
        stderr=stderr,
        exit_code=exit_code,
        duration_s=duration,
    )
