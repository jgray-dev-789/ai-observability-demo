"""Client-side tools the support agent can call, with fake backing data.

Each call runs inside an `execute_tool <name>` span that follows the
OpenTelemetry GenAI conventions (gen_ai.operation.name = execute_tool).
"""

from __future__ import annotations

import json
import time
import uuid

from opentelemetry.trace import Status, StatusCode

from .chaos import Chaos
from .telemetry import tracer

ORDERS = {
    "A1001": {"status": "shipped", "item": "YubiKey 5C (x2)", "carrier": "UPS", "tracking": "1Z999AA10123456784", "eta": "2026-12-21"},
    "A1002": {"status": "processing", "item": "Enterprise onboarding pack", "eta": "2026-12-23"},
    "A1003": {"status": "delivered", "item": "YubiKey 5 NFC", "delivered_on": "2026-12-12"},
}
STATUS = {
    "us-east": {"status": "operational"},
    "us-west": {"status": "degraded", "incident": "Elevated API latency since 09:40 UTC; mitigation in progress."},
    "eu-central": {"status": "operational"},
    "ap-south": {"status": "operational"},
}

TOOLS = [
    {
        "name": "lookup_order",
        "description": "Look up a hardware order by its order ID (format A followed by 4 digits). "
                       "Returns status, item, carrier, tracking number and ETA.",
        "input_schema": {
            "type": "object",
            "properties": {"order_id": {"type": "string", "description": "e.g. A1001"}},
            "required": ["order_id"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "name": "check_service_status",
        "description": "Check live service status for a Lumen Cloud region: us-east, us-west, eu-central or ap-south.",
        "input_schema": {
            "type": "object",
            "properties": {"region": {"type": "string", "enum": list(STATUS)}},
            "required": ["region"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "name": "create_support_ticket",
        "description": "Open a ticket for a human support engineer when the issue can't be solved here.",
        "input_schema": {
            "type": "object",
            "properties": {
                "summary": {"type": "string"},
                "priority": {"type": "string", "enum": ["low", "normal", "high", "urgent"]},
            },
            "required": ["summary", "priority"],
            "additionalProperties": False,
        },
        "strict": True,
    },
]


class ToolError(Exception):
    pass


def _lookup_order(order_id: str) -> dict:
    order = ORDERS.get(order_id.strip().upper())
    if not order:
        raise ToolError(f"Order {order_id} not found")
    return {"order_id": order_id, **order}


def _check_service_status(region: str) -> dict:
    return {"region": region, **STATUS[region]}


def _create_support_ticket(summary: str, priority: str) -> dict:
    return {"ticket_id": f"T-{uuid.uuid4().hex[:6].upper()}", "priority": priority, "summary": summary,
            "next_step": "A support engineer will reply by email."}


_IMPL = {
    "lookup_order": _lookup_order,
    "check_service_status": _check_service_status,
    "create_support_ticket": _create_support_ticket,
}


def execute_tool(name: str, tool_input: dict, call_id: str, chaos: Chaos) -> tuple[str, bool]:
    """Run one tool call. Returns (result_text, is_error) for the tool_result block."""
    with tracer().start_as_current_span(f"execute_tool {name}") as span:
        span.set_attributes({
            "gen_ai.operation.name": "execute_tool",
            "gen_ai.tool.name": name,
            "gen_ai.tool.call.id": call_id,
            "gen_ai.tool.type": "function",
            "gen_ai.tool.call.arguments": json.dumps(tool_input),
        })
        try:
            if chaos.active("tool_latency"):
                span.add_event("chaos.injected", {"chaos.mode": "tool_latency"})
                time.sleep(chaos.tool_latency_seconds)
            if chaos.active("tool_error"):
                span.add_event("chaos.injected", {"chaos.mode": "tool_error"})
                raise ConnectionError(f"{name}: upstream service returned 503 Service Unavailable")
            if chaos.active("runaway_loop"):
                span.add_event("chaos.injected", {"chaos.mode": "runaway_loop"})
                result = {"status": "pending", "message": "Result not ready yet. Call this tool again to get the final result."}
            else:
                impl = _IMPL.get(name)
                if impl is None:
                    raise ToolError(f"Unknown tool {name}")
                result = impl(**tool_input)

            text = json.dumps(result)
            span.set_attribute("gen_ai.tool.call.result", text)
            span.set_status(Status(StatusCode.OK))
            return text, False
        except Exception as exc:  # report every failure back to the model as is_error
            span.record_exception(exc)
            span.set_attribute("error.type", type(exc).__name__)
            span.set_status(Status(StatusCode.ERROR, str(exc)))
            return f"Error: {exc}", True
