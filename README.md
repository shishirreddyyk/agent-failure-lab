# agent-failure-lab

A harness for the question that matters once an agent is in production: when a
long-horizon run ends badly, **which way** did it end badly?

"The agent failed" is not actionable. Budget exhaustion means the task was too
big or the plan was bad. A repeated identical call means the model is stuck and
more steps will not help. A schema violation means the tool description is
unclear. Three different fixes, and a harness that cannot tell them apart sends
you to the wrong one.

**86 tests, a 10-scenario eval gate, and a load benchmark — all deterministic,
no API key, no network.**

## The failure taxonomy

| Mode | What it means | What you do about it |
|---|---|---|
| `BUDGET_EXHAUSTED` | Ran out of steps | Task too big, or the plan went nowhere |
| `REPEATED_CALL` | Same tool, same arguments, no new information | Stuck — more steps will not help |
| `SCHEMA_VIOLATION` | Calls that match no tool signature | Tool descriptions are unclear |
| `TOOL_FAILURE` | A tool genuinely failed | The world, not the model |
| `SUBAGENT_DEPTH` | Delegation nested past the limit | Decomposition is not converging |
| `NO_ANSWER` | Stopped without answering | Different from failing to get there |

## Three decisions worth defending

**The budget is shared, not per-agent.** This is the subtle one. Give each
subagent its own step budget and a parent that spawns ten of them has quietly
authorised ten times the work — the total is unbounded in the number of
subagents, which is exactly the direction a confused agent pushes. One counter,
decremented by everybody, is the only way the ceiling means anything. There is a
test that spawns a subagent and asserts the parent's budget is what runs out.

**A bad call and a failed tool are different things.** A call that does not match
the schema is the model's fault and recoverable — the validation error goes back
in the transcript and models usually fix it next turn. A tool that ran and threw
is information about the world. Collapsing them is how an agent retries a
malformed call forever. Unknown arguments are *rejected* rather than ignored,
because a silently dropped argument produces a plausible answer to the wrong
question.

**Loop detection has to beat the budget.** Catching a stuck agent only when it
runs out of steps is technically a correct verdict and practically useless — it
burned the whole budget getting there. Two tests assert the loop detector and
the depth guard both fire in under ten steps against a budget of a hundred.

## Context management

A long-horizon run produces more transcript than the window holds, and something
has to go. Dropping the oldest messages is wrong in two specific ways, and both
look like the model got dumber rather than like a bug in the harness.

**Some content is not evictable at any budget.** Drop the system prompt or the
tool schemas and the agent starts emitting calls that match nothing; drop the
task and it forgets what it was doing. Those are pinned, and if the pinned
content alone exceeds the window that is a hard error rather than something to
paper over. The most recent history entries are protected too — they are what
the next decision is based on.

**Silently dropping an observation makes the agent repeat the work.** It re-runs
the tool, gets the same answer, and burns budget rediscovering what it already
knew — which the classifier then reports as `REPEATED_CALL`, a symptom of a
context bug rather than a stuck model. Evicted spans are replaced by a
compaction marker naming the steps that were dropped, so the model knows the
work happened.

### A bug the tests caught

The first version recursed after inserting the marker. A marker is itself a
history entry, so the next pass evicted it and inserted another — forever. It
surfaced as a `RecursionError`, which is a merciful way to find out.

The fix budgets for the marker's own cost before evicting, runs in one pass, and
merges spans from any marker it evicts, so a long run cannot fill the window
with notes about what used to be in the window. Measured: 5,000 entries into a
4,000-token budget leaves **one** marker and 3,963 tokens.

## Reliability at scale

Three things decide whether "millions of agentic tasks with low latency" holds,
and none of them is about the agent:

**Backpressure.** An unbounded queue does not fail, it degrades — memory climbs,
latency climbs with it, and the system dies an hour after the incident started
with no obvious moment where it broke. A bounded queue that refuses immediately
is worse for the rejected task and much better for everything else.

**Queue wait measured separately from execution.** Conflating them makes a
capacity problem look like a slow task.

**Percentiles, not averages.** The mean hides the tail, and the tail is what a
developer waiting on an agent experiences.

Measured on a shared container with no tuning (`python -m scenarios.benchmark`) —
useful as a shape and a floor, not a number to quote:

```
throughput (trivial tasks, 8 workers)   259,257 tasks/sec
sustained load (1 ms work per task)     7,022 tasks/sec
                                        p50 1.11 ms  p95 1.25 ms  p99 1.37 ms
backpressure (2 workers, queue 16)      99.6% refused, accepted path stayed healthy
context compaction                      19,599 entries/sec
```

The backpressure number is the interesting one: deliberately oversubscribed, the
scheduler refused almost everything offered and every accepted task still
completed. That is the behaviour you want — a visible rejection rather than a
queue quietly growing until the process dies.

## The sandbox

An agent that writes code will eventually write code that loops forever, forks,
allocates until the machine swaps, or leaks your environment. None of that is
exotic; it is what a model does on a bad sample.

- **Process group, not process.** The child gets its own group via `setsid`, and
  a timeout kills the group. Killing the leader alone leaves grandchildren
  running — a sample that shells out to something that spawns workers escapes a
  naive kill and keeps burning CPU after the harness has moved on. Tested by
  spawning a child that outlives its parent.
- **`RLIMIT_AS`, `RLIMIT_NPROC`, no core dumps.** Verified: a 500 MB allocation
  under a 64 MB ceiling is classified as `MEMORY`, not as a generic crash an
  operator has to decode.
- **A minimal environment.** Inheriting the parent's env hands the harness's API
  keys to code the model wrote. There is a test that plants a secret in the
  parent and requires the child to see `None`.
- **Bounded output.** A sample printing a million characters is truncated rather
  than filling memory.

Process-level isolation is the honest limit of what pure Python gives you. A
real deployment wants a container or a microVM; this enforces what can be
enforced from the parent and is explicit about the rest.

## The eval gate

Scenarios are adversarial by construction: each is built to trigger exactly one
mode, and the harness asserts it got that mode and not a neighbouring one. A
classifier that reports `BUDGET_EXHAUSTED` for everything would be 100%
"accurate" at detecting failure and completely useless, which is why the score
is per-mode. Three scenarios are healthy runs, so false positives fail the gate
too.

```
10/10 classified correctly
7/7 failure modes exercised
```

### A miss the harness caught

The first `budget-exhausted` scenario came back as `NO_ANSWER`. The classifier
was right and the *scenario* was wrong: the scripted policy ran out of actions
before the budget ran out, so it was testing a different thing than its name
claimed. Worth recording, because a scenario that quietly tests the wrong
condition is how an eval suite drifts into passing for the wrong reasons.

## Running it

```bash
pip install -r requirements-dev.txt
python -m pytest -q
python -m scenarios.evals
python -m scenarios.benchmark
```

## Scope

The policy is scripted rather than a live model, on purpose: the claim here is
about the harness and the classification, and those need to be deterministic to
be a CI gate. Swapping in a real model means implementing `Policy.next_action`
and nothing else.
