"""CLI for the AI observability demo.

    python -m demo ask "Where is my order A1001?"
    python -m demo ask "Is us-west down?" --chaos tool_error
    python -m demo scenarios              # one healthy run + one run per failure mode
    python -m demo load -n 30 --chaos-rate 0.3 --concurrency 4
    python -m demo modes                  # list failure modes
"""

from __future__ import annotations

import argparse
import os
import random
import sys
from concurrent.futures import ThreadPoolExecutor

from dotenv import load_dotenv

load_dotenv()

from .chaos import MODES, Chaos  # noqa: E402
from .telemetry import setup_tracing  # noqa: E402

QUESTIONS = [
    "Where is my order A1001?",
    "Can I get a refund on my annual plan? I bought it 2 weeks ago.",
    "Is the us-west region having problems right now?",
    "What's the difference between Pro and Enterprise?",
    "How do I reset my password? We use SSO.",
    "Order A1002 still hasn't shipped, what's going on?",
    "What SLA credits do I get if Pro uptime was 99.7% last month?",
    "How do I export all my data before cancelling?",
    "Does Lumen Cloud support GPU instances?",  # not in the KB: should say "don't know"
]

SCENARIOS = [
    (None, "Where is my order A1001?"),
    ("slow_retrieval", "Can I get a refund on my annual plan?"),
    ("empty_retrieval", "What SLA credits do I get if Pro uptime was 99.7% last month?"),
    ("wrong_retrieval", "How do I reset my password? We use SSO."),
    ("tool_error", "Is the us-west region having problems right now?"),
    ("tool_latency", "Where is my order A1002?"),
    ("llm_timeout", "What's the difference between Pro and Enterprise?"),
    ("truncated_output", "Explain the refund policy and data retention in detail."),
    ("token_bloat", "How do I export my data?"),
    ("runaway_loop", "Where is my order A1003?"),
]


def _print(result, question: str, chaos: Chaos) -> None:
    modes = ",".join(sorted(chaos.modes)) or "none"
    tools = ",".join(result.tools_called) or "-"
    print(f"\nQ: {question}\n   chaos={modes}")
    print(f"A: {result.answer}")
    print(f"   outcome={result.outcome} steps={result.steps} tools={tools} tool_errors={result.tool_errors} "
          f"tokens={result.input_tokens}in/{result.output_tokens}out cost=${result.cost_usd:.4f} "
          f"latency={result.latency_s}s trace_id={result.trace_id}")
    if result.error:
        print(f"   error: {result.error}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m demo", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--metadata-only", action="store_true",
                   help="Don't record prompts/responses on spans (only ids, timing, tokens).")
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("ask", help="Ask one question")
    a.add_argument("question")
    a.add_argument("--chaos", action="append", default=[], choices=list(MODES), help="Failure mode(s) to inject")

    sub.add_parser("scenarios", help="Run a healthy request plus one request per failure mode")

    lg = sub.add_parser("load", help="Generate traffic with random failures")
    lg.add_argument("-n", type=int, default=20)
    lg.add_argument("--chaos-rate", type=float, default=0.3)
    lg.add_argument("--concurrency", type=int, default=3)
    lg.add_argument("--seed", type=int)

    sub.add_parser("modes", help="List failure modes")
    args = p.parse_args(argv)

    if args.cmd == "modes":
        for name, desc in MODES.items():
            print(f"  {name:18} {desc}")
        return 0

    setup_tracing()
    from .agent import SupportAgent

    agent = SupportAgent(record_content=not args.metadata_only)
    try:
        _run(args, agent)
    except TypeError as exc:
        if "authentication" not in str(exc):
            raise
        print("No Anthropic credentials found. Run `ant auth login`, or set ANTHROPIC_API_KEY "
              "(in your shell or in .env).", file=sys.stderr)
        return 1

    if not (os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT") or os.getenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT")):
        print("\n(Spans were printed to the console. Set OTEL_EXPORTER_OTLP_ENDPOINT to send them to a backend.)",
              file=sys.stderr)
    return 0


def _run(args, agent) -> None:
    if args.cmd == "ask":
        chaos = Chaos(set(args.chaos))
        _print(agent.run(args.question, chaos), args.question, chaos)
    elif args.cmd == "scenarios":
        for mode, q in SCENARIOS:
            chaos = Chaos({mode} if mode else set())
            _print(agent.run(q, chaos), q, chaos)
    elif args.cmd == "load":
        rng = random.Random(args.seed)
        jobs = [(rng.choice(QUESTIONS), Chaos.random(args.chaos_rate, rng), f"user-{rng.randint(1, 25):03d}")
                for _ in range(args.n)]

        def run(job):
            q, chaos, user = job
            return q, chaos, agent.run(q, chaos, user_id=user)

        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            results = list(pool.map(run, jobs))
        for q, chaos, r in results:
            _print(r, q, chaos)
        total = sum(r.cost_usd for *_, r in results)
        failed = sum(r.outcome != "success" for *_, r in results)
        print(f"\n{len(results)} requests, {failed} not successful, total cost ${total:.4f}")


if __name__ == "__main__":
    sys.exit(main())
