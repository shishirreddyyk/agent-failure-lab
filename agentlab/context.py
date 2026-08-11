"""Context window management.

The problem: a long-horizon run produces more transcript than the window holds,
and something has to go. The naive answer -- drop the oldest messages -- is
wrong in two specific ways, and both of them look like the model got dumber
rather than like a bug in the harness.

First, **some content is not evictable at any budget**. Drop the system prompt
or the tool schemas and the agent starts emitting calls that match nothing;
drop the task and it forgets what it was doing. Those are pinned, and if the
pinned content alone exceeds the window that is a hard error rather than
something to paper over.

Second, **silently dropping an observation makes the agent repeat the work**. It
re-runs the tool, gets the same answer, and burns budget rediscovering what it
already knew -- which the failure classifier then reports as REPEATED_CALL, a
symptom of a context bug rather than a model that is stuck. Evicted spans are
therefore replaced by a compaction marker that says what was there, so the model
knows the work happened even though the detail is gone.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Callable


class Segment(str, Enum):
    SYSTEM = "system"
    TASK = "task"
    TOOL_SCHEMA = "tool_schema"
    HISTORY = "history"


PINNED: frozenset[Segment] = frozenset({Segment.SYSTEM, Segment.TASK, Segment.TOOL_SCHEMA})


class ContextOverflow(Exception):
    """Pinned content alone does not fit. The task cannot run in this window."""


@dataclass
class Entry:
    segment: Segment
    text: str
    step_index: int | None = None
    tokens: int = 0

    @property
    def pinned(self) -> bool:
        return self.segment in PINNED


def approx_tokens(text: str) -> int:
    """Rough token count.

    Deliberately a seam, not a guess baked into the algorithm: swap in a real
    tokenizer and the eviction logic is unchanged. Roughly four characters per
    token holds well enough for budgeting English and code.
    """
    return max(1, (len(text) + 3) // 4)


@dataclass
class CompactionStats:
    evicted_entries: int = 0
    evicted_tokens: int = 0
    compaction_markers: int = 0
    final_tokens: int = 0

    @property
    def tokens_reclaimed(self) -> int:
        return self.evicted_tokens


@dataclass
class ContextWindow:
    """A token-budgeted transcript that knows what it may not throw away."""

    budget_tokens: int
    keep_recent: int = 4
    """Never evict the last N history entries.

    The most recent observations are what the next decision is based on. An
    eviction policy that can reach them will happily delete the tool result the
    model is about to act on.
    """

    counter: Callable[[str], int] = approx_tokens
    entries: list[Entry] = field(default_factory=list)
    stats: CompactionStats = field(default_factory=CompactionStats)

    def __post_init__(self) -> None:
        if self.budget_tokens <= 0:
            raise ValueError("budget must be positive")
        if self.keep_recent < 0:
            raise ValueError("keep_recent cannot be negative")

    # ----------------------------------------------------------------- write

    def add(self, segment: Segment, text: str, step_index: int | None = None) -> None:
        self.entries.append(
            Entry(segment=segment, text=text, step_index=step_index, tokens=self.counter(text))
        )
        self._enforce_budget()

    # ------------------------------------------------------------------ read

    def total_tokens(self) -> int:
        return sum(e.tokens for e in self.entries)

    def pinned_tokens(self) -> int:
        return sum(e.tokens for e in self.entries if e.pinned)

    def render(self) -> str:
        return "\n".join(e.text for e in self.entries)

    def history(self) -> list[Entry]:
        return [e for e in self.entries if e.segment is Segment.HISTORY]

    # ------------------------------------------------------------- eviction

    def _enforce_budget(self) -> None:
        """Evict until the transcript fits, in one pass.

        Iterative rather than recursive, and the marker's own cost is budgeted
        for before evicting. The first version recursed after inserting the
        marker -- and since a marker is itself a history entry, the next pass
        evicted it and inserted another, forever. The tests caught it as a
        RecursionError, which is a merciful way to find out.
        """
        if self.total_tokens() <= self.budget_tokens:
            self.stats.final_tokens = self.total_tokens()
            return

        pinned = self.pinned_tokens()
        if pinned > self.budget_tokens:
            # No policy fixes this. Reporting it plainly beats evicting the
            # tool schemas and watching the agent fail in a confusing way.
            raise ContextOverflow(
                f"pinned content is {pinned} tokens against a budget of "
                f"{self.budget_tokens}; the task cannot run in this window"
            )

        history_positions = [
            i for i, e in enumerate(self.entries) if e.segment is Segment.HISTORY
        ]
        protected = set(history_positions[-self.keep_recent :]) if self.keep_recent else set()
        evictable = [i for i in history_positions if i not in protected]

        # Reserve room for the marker up front, so a pass never ends still over
        # budget by exactly the size of the note it just added.
        marker_reserve = self.counter(self._marker_text("steps 0-0"))
        target = self.budget_tokens - marker_reserve

        evicted_positions: list[int] = []
        running = self.total_tokens()
        for position in evictable:
            if running <= target:
                break
            running -= self.entries[position].tokens
            evicted_positions.append(position)

        if not evicted_positions or running > target:
            # Everything left is pinned or protected and it still does not fit.
            raise ContextOverflow(
                f"cannot fit {self.total_tokens()} tokens into {self.budget_tokens} "
                f"without evicting protected content"
            )

        evicted = [self.entries[i] for i in evicted_positions]
        insert_at = evicted_positions[0]
        evicted_ids = {id(e) for e in evicted}

        # Absorb an adjacent marker so repeated pressure cannot accumulate a
        # run of them, each costing tokens and saying nothing new.
        preceding = self.entries[insert_at - 1] if insert_at > 0 else None
        absorbed_span: str | None = None
        if preceding is not None and preceding.text.startswith("[compacted:"):
            absorbed_span = preceding.text
            evicted_ids.add(id(preceding))
            insert_at -= 1

        marker = self._marker(evicted, absorbed=absorbed_span)
        self.entries = [e for e in self.entries if id(e) not in evicted_ids]
        self.entries.insert(insert_at, marker)

        self.stats.evicted_entries += len(evicted)
        self.stats.evicted_tokens += sum(e.tokens for e in evicted)
        self.stats.compaction_markers += 1
        self.stats.final_tokens = self.total_tokens()

    @staticmethod
    def _marker_text(span: str) -> str:
        return (
            f"[compacted: {span} completed and their results were used; "
            f"detail dropped to fit the context window. Do not repeat them.]"
        )

    @staticmethod
    def _spans_in(entries: list[Entry]) -> list[int]:
        """Step numbers recorded by any marker among these entries.

        A marker can be evicted as an ordinary history entry rather than
        absorbed as an adjacent one, and when that happened the span it carried
        was silently lost -- the compaction note ended up claiming a much
        narrower range than had actually been dropped.
        """
        import re

        found: list[int] = []
        for entry in entries:
            for match in re.finditer(r"steps (\d+)-(\d+)", entry.text):
                found.append(int(match.group(1)))
                found.append(int(match.group(2)))
        return found

    def _marker(self, evicted: list[Entry], absorbed: str | None = None) -> Entry:
        """Says what was dropped so the agent does not redo it.

        Names the steps rather than the content: the point is not to preserve
        the detail -- it is gone -- but to stop the model concluding the work
        never happened and running it again.
        """
        steps = [e.step_index for e in evicted if e.step_index is not None]
        steps.extend(self._spans_in(evicted))
        if absorbed is not None:
            steps.extend(self._spans_in([Entry(Segment.HISTORY, absorbed)]))

        if steps:
            span = f"steps {min(steps)}-{max(steps)}"
        else:
            span = f"{len(evicted)} earlier entries"
        text = self._marker_text(span)
        return Entry(Segment.HISTORY, text, tokens=self.counter(text))
