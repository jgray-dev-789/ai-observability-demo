"""Failure injection ("chaos") for the demo.

Each mode breaks one part of the pipeline in a way that shows up differently
in traces, so you can show how an engineer finds the cause.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

MODES: dict[str, str] = {
    "slow_retrieval": "Retrieval sleeps several seconds - a latency spike on the rag.retrieve span.",
    "empty_retrieval": "Retrieval returns nothing - the model answers without grounding (hallucination risk).",
    "wrong_retrieval": "Retrieval returns irrelevant docs with high scores - a confident wrong answer.",
    "tool_error": "Tools raise an exception - ERROR status on execute_tool spans, the model has to recover.",
    "tool_latency": "Tools respond slowly - latency hides inside a tool span, not the LLM.",
    "llm_timeout": "The LLM call times out with retries off - ERROR on anthropic.messages.create, the request fails.",
    "truncated_output": "max_tokens is tiny - stop_reason=max_tokens and a cut-off answer.",
    "token_bloat": "A huge block of irrelevant context is added - input tokens and cost jump.",
    "runaway_loop": "Tools always say 'pending, call again' - the agent loops until the step limit.",
}


@dataclass
class Chaos:
    modes: set[str] = field(default_factory=set)
    slow_retrieval_seconds: float = 4.0
    tool_latency_seconds: float = 5.0

    def __post_init__(self):
        unknown = self.modes - MODES.keys()
        if unknown:
            raise ValueError(f"Unknown chaos mode(s): {', '.join(sorted(unknown))}. "
                             f"Known: {', '.join(MODES)}")

    def active(self, mode: str) -> bool:
        return mode in self.modes

    @classmethod
    def random(cls, rate: float, rng: random.Random | None = None) -> "Chaos":
        """With probability `rate`, pick one random failure mode."""
        rng = rng or random.Random()
        if rng.random() < rate:
            return cls({rng.choice(list(MODES))})
        return cls()
