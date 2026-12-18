"""The support agent: retrieval + a tool-using Claude loop, fully traced.

Span tree of one request:

    invoke_agent support-bot                 (ours: totals, cost, outcome)
      rag.retrieve                           (ours: query, doc ids, scores)
      agent.step 1                           (ours: per-step tokens, cost, stop_reason)
        anthropic.messages.create            (Anthropic SDK, gen_ai.* attributes)
        execute_tool lookup_order            (ours: tool args, result, errors)
      agent.step 2
        anthropic.messages.create
"""

from __future__ import annotations

import os
import time
import uuid
from dataclasses import dataclass, field

import anthropic
from opentelemetry.trace import Status, StatusCode

from .chaos import Chaos
from .knowledge_base import KnowledgeBase
from .pricing import cost_usd
from .telemetry import tracer
from .tools import TOOLS, execute_tool

MODEL = os.getenv("DEMO_MODEL", "claude-opus-5-5")
EFFORT = os.getenv("DEMO_EFFORT", "low")  # low keeps a chat bot snappy; raise for harder questions
MAX_STEPS = int(os.getenv("DEMO_MAX_STEPS", "6"))
MAX_TOKENS = 16000

SYSTEM = """You are the customer support assistant for Lumen Cloud, a cloud hosting company.
Answer using the knowledge base excerpts provided with each question and the tools available.
If the excerpts and tools don't contain the answer, say you don't know and offer to open a support ticket.
Keep answers short: two to four sentences."""

# Irrelevant filler used by the token_bloat chaos mode.
_BLOAT = "\n".join(f"Legacy changelog entry {i}: minor internal refactoring of module {i % 37}, no customer impact."
                   for i in range(2500))


@dataclass
class AgentResult:
    answer: str
    outcome: str  # success | refused | truncated | step_limit | llm_error
    steps: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cost_usd: float = 0.0
    latency_s: float = 0.0
    tools_called: list[str] = field(default_factory=list)
    tool_errors: int = 0
    trace_id: str = ""
    error: str = ""  # the real cause, for the operator (never shown to the end user)


class SupportAgent:
    def __init__(self, record_content: bool = True):
        # Created after setup_tracing(), so the SDK uses our tracer provider.
        # Full content mode puts prompts and responses on the spans: good for a demo,
        # but check your backend's access/retention rules before doing this with real users.
        self.client = anthropic.Anthropic(
            open_telemetry={"traces": {"content_mode": "content" if record_content else "metadata_only"}}
        )
        self.kb = KnowledgeBase()

    def run(self, question: str, chaos: Chaos | None = None, user_id: str = "demo-user") -> AgentResult:
        chaos = chaos or Chaos()
        conversation_id = f"conv-{uuid.uuid4().hex[:12]}"
        started = time.perf_counter()

        with tracer().start_as_current_span("invoke_agent support-bot") as root:
            root.set_attributes({
                "gen_ai.operation.name": "invoke_agent",
                "gen_ai.agent.name": "support-bot",
                "gen_ai.provider.name": "anthropic",
                "gen_ai.request.model": MODEL,
                "gen_ai.conversation.id": conversation_id,
                "enduser.id": user_id,
                "demo.question": question,
                "demo.chaos.modes": sorted(chaos.modes) or ["none"],
            })
            result = AgentResult(answer="", outcome="success",
                                 trace_id=format(root.get_span_context().trace_id, "032x"))

            # 1. Retrieval
            hits = self.kb.search(question, chaos)
            context = "\n\n".join(f"[{d.id}] {d.title}\n{d.text}" for d, _ in hits) or "(no relevant articles found)"
            if chaos.active("token_bloat"):
                root.add_event("chaos.injected", {"chaos.mode": "token_bloat"})
                context += "\n\n" + _BLOAT

            messages: list = [{"role": "user", "content":
                               f"<knowledge_base>\n{context}\n</knowledge_base>\n\nCustomer question: {question}"}]

            client = self.client.with_options(
                open_telemetry={**self.client.open_telemetry, "conversation_id": conversation_id}
            )
            if chaos.active("llm_timeout"):
                root.add_event("chaos.injected", {"chaos.mode": "llm_timeout"})
                client = client.with_options(timeout=0.05, max_retries=0)
            max_tokens = 40 if chaos.active("truncated_output") else MAX_TOKENS

            # 2. Agent loop
            for step in range(1, MAX_STEPS + 1):
                result.steps = step
                with tracer().start_as_current_span(f"agent.step {step}") as step_span:
                    step_span.set_attribute("agent.step", step)
                    try:
                        response = client.beta.messages.create(
                            model=MODEL,
                            max_tokens=max_tokens,
                            system=SYSTEM,
                            tools=TOOLS,
                            messages=messages,
                            output_config={"effort": EFFORT},
                            cache_control={"type": "ephemeral"},
                            # If a safety classifier declines, retry on a fallback model inside the same call.
                            betas=["server-side-fallback-2026-07-01"],
                            fallbacks="default",
                        )
                    except anthropic.APITimeoutError as exc:
                        return self._fail(root, step_span, result, started, "llm_timeout", exc)
                    except anthropic.RateLimitError as exc:
                        return self._fail(root, step_span, result, started, "rate_limited", exc)
                    except anthropic.APIStatusError as exc:
                        return self._fail(root, step_span, result, started, f"api_error_{exc.status_code}", exc)
                    except anthropic.APIConnectionError as exc:
                        return self._fail(root, step_span, result, started, "connection_error", exc)

                    u = response.usage
                    step_cost, price_known = cost_usd(response.model, u)
                    cache_read = getattr(u, "cache_read_input_tokens", 0) or 0
                    step_span.set_attributes({
                        "gen_ai.response.model": response.model,
                        "gen_ai.response.finish_reasons": [response.stop_reason or "unknown"],
                        "gen_ai.usage.input_tokens": u.input_tokens + cache_read + (getattr(u, "cache_creation_input_tokens", 0) or 0),
                        "gen_ai.usage.output_tokens": u.output_tokens,
                        "gen_ai.usage.cache_read.input_tokens": cache_read,
                        "demo.cost_usd": step_cost,
                        "demo.price_known": price_known,
                    })
                    result.input_tokens += u.input_tokens + cache_read + (getattr(u, "cache_creation_input_tokens", 0) or 0)
                    result.output_tokens += u.output_tokens
                    result.cache_read_tokens += cache_read
                    result.cost_usd += step_cost
                    if response.model != MODEL:
                        root.add_event("model.fallback", {"from": MODEL, "to": response.model})

                    messages.append({"role": "assistant", "content": response.content})
                    text = "".join(b.text for b in response.content if b.type == "text").strip()

                    if response.stop_reason == "refusal":
                        result.answer, result.outcome = "Sorry, I can't help with that request.", "refused"
                        break
                    if response.stop_reason == "max_tokens":
                        step_span.set_status(Status(StatusCode.ERROR, "output truncated at max_tokens"))
                        result.answer, result.outcome = text + " …[truncated]", "truncated"
                        break
                    if response.stop_reason == "pause_turn":
                        continue
                    if response.stop_reason != "tool_use":
                        result.answer = text
                        break

                    # 3. Run every tool call from this turn; return all results in ONE user message.
                    tool_results = []
                    for block in response.content:
                        if block.type != "tool_use":
                            continue
                        result.tools_called.append(block.name)
                        output, is_error = execute_tool(block.name, block.input, block.id, chaos)
                        result.tool_errors += is_error
                        tool_results.append({"type": "tool_result", "tool_use_id": block.id,
                                             "content": output, "is_error": is_error})
                    messages.append({"role": "user", "content": tool_results})
            else:
                result.outcome = "step_limit"
                result.answer = "I wasn't able to finish that - I've hit my step limit. Let me open a ticket for you."
                root.add_event("agent.step_limit_reached", {"agent.max_steps": MAX_STEPS})

            return self._finish(root, result, started)

    def _fail(self, root, step_span, result, started, outcome, exc) -> AgentResult:
        for span in (step_span, root):
            span.record_exception(exc)
            span.set_attribute("error.type", type(exc).__name__)
            span.set_status(Status(StatusCode.ERROR, outcome))
        result.outcome = outcome
        result.error = f"{type(exc).__name__}: {getattr(exc, 'message', None) or exc}"
        result.answer = "Sorry, I'm having trouble right now. Please try again in a moment."
        return self._finish(root, result, started)

    def _finish(self, root, result: AgentResult, started: float) -> AgentResult:
        result.latency_s = round(time.perf_counter() - started, 3)
        result.cost_usd = round(result.cost_usd, 6)
        root.set_attributes({
            "demo.outcome": result.outcome,
            "demo.answer": result.answer,
            "agent.steps": result.steps,
            "agent.tools_called": result.tools_called or ["none"],
            "agent.tool_errors": result.tool_errors,
            "gen_ai.usage.input_tokens": result.input_tokens,
            "gen_ai.usage.output_tokens": result.output_tokens,
            "gen_ai.usage.cache_read.input_tokens": result.cache_read_tokens,
            "demo.cost_usd": result.cost_usd,
        })
        if result.outcome not in ("success",):
            # Truncated/step-limit/refused answers aren't exceptions, but they're failures to the user.
            root.set_status(Status(StatusCode.ERROR, result.outcome))
        return result
