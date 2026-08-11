"""Tool registry.

The interesting failure at this layer is not a tool that errors -- that is
normal and recoverable. It is a tool *call* that never should have been
dispatched: wrong name, missing argument, wrong type. Those two get separate
treatment throughout, because they need different responses. A bad call should
be handed back to the model with the validation error so it can correct itself;
a genuine tool error is information about the world.

Collapsing them is how an agent ends up retrying a malformed call forever.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable


class ToolCallInvalid(Exception):
    """The call did not match the tool's schema. The model's fault."""


class ToolExecutionError(Exception):
    """The tool ran and failed. The world's fault."""


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, type]
    required: tuple[str, ...]
    handler: Callable[..., str]

    def validate(self, arguments: dict[str, Any]) -> None:
        missing = [key for key in self.required if key not in arguments]
        if missing:
            raise ToolCallInvalid(f"{self.name}: missing required argument(s) {missing}")

        unknown = [key for key in arguments if key not in self.parameters]
        if unknown:
            # Rejecting unknown arguments rather than ignoring them is
            # deliberate: a silently dropped argument produces a plausible
            # result for the wrong request, which is the hardest kind of bug to
            # see in a trace.
            raise ToolCallInvalid(f"{self.name}: unexpected argument(s) {unknown}")

        for key, value in arguments.items():
            expected = self.parameters[key]
            if expected is float and isinstance(value, int) and not isinstance(value, bool):
                continue
            if not isinstance(value, expected):
                raise ToolCallInvalid(
                    f"{self.name}: argument '{key}' expected {expected.__name__}, "
                    f"got {type(value).__name__}"
                )


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(
        self,
        name: str,
        description: str,
        parameters: dict[str, type],
        required: tuple[str, ...],
        handler: Callable[..., str],
    ) -> None:
        if name in self._tools:
            raise ValueError(f"tool '{name}' is already registered")
        for key in required:
            if key not in parameters:
                raise ValueError(f"tool '{name}': required argument '{key}' is not declared")
        self._tools[name] = ToolSpec(name, description, parameters, required, handler)

    def names(self) -> list[str]:
        return sorted(self._tools)

    def get(self, name: str) -> ToolSpec:
        if name not in self._tools:
            raise ToolCallInvalid(
                f"unknown tool '{name}'; available: {', '.join(self.names())}"
            )
        return self._tools[name]

    def call(self, name: str, arguments: dict[str, Any]) -> str:
        spec = self.get(name)
        spec.validate(arguments)
        try:
            return spec.handler(**arguments)
        except ToolCallInvalid:
            raise
        except Exception as err:
            raise ToolExecutionError(f"{name}: {type(err).__name__}: {err}") from err
