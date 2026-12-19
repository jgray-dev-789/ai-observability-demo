# AI Observability Demo: a traced RAG + tool-using support agent

A small Python app built to show **AI observability**. It's a customer-support agent for a fictional
company, "Lumen Cloud". For each question it retrieves knowledge-base articles, calls Claude, runs
tools (order lookup, service status, ticket creation) and loops until it has an answer. It emits an
OpenTelemetry trace for every request, and you can **inject failures** to show how each one looks
in the traces.

Everything is vendor-neutral OpenTelemetry (OTLP + GenAI semantic conventions). You can point it
at Jaeger, Arize Phoenix, Langfuse, Datadog, Honeycomb, Grafana Tempo or an OTel Collector.

## What a trace looks like

```
invoke_agent support-bot            total tokens, cost (USD), outcome, chaos mode, user id, answer
├─ rag.retrieve                     query, doc ids, BM25 scores, result count
├─ agent.step 1                     tokens, cost, stop_reason, model that actually answered
│  ├─ anthropic.messages.create     emitted by the Anthropic SDK: gen_ai.* attrs, prompt + response
│  └─ execute_tool lookup_order     tool args, result, exception + ERROR status on failure
└─ agent.step 2
   └─ anthropic.messages.create
```

The `anthropic.messages.create` spans come from the Anthropic SDK's built-in tracing, so you don't
need an instrumentation library. The rest are spans this app adds itself (see `demo/agent.py`).

### In Jaeger

A load run: each `invoke_agent` trace, with its span count and duration.

![Jaeger search results listing support-agent-demo traces](docs/images/jaeger-trace-list.png)

One trace opened in Jaeger's GenAI view: model, token counts (including cache reads) and the full
conversation sent to Claude.

![Jaeger trace detail for one invoke_agent request, GenAI view](docs/images/jaeger-trace-detail.png)

## Setup

```bash
cd ai-observability-demo
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env

ant auth login        # or put ANTHROPIC_API_KEY in .env
```

## Pick where traces go

| Option | How |
|---|---|
| **Console** (no setup) | Leave `OTEL_EXPORTER_OTLP_ENDPOINT` unset. The spans print as JSON. |
| **Jaeger** (local, no Docker) | `./scripts/run_jaeger.sh`, then open http://localhost:16686 |
| **Arize Phoenix** (local, LLM-focused UI) | `pip install arize-phoenix && phoenix serve`, then `OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:6006` |
| **Any SaaS** (Honeycomb, Datadog, Grafana, Langfuse…) | Set `OTEL_EXPORTER_OTLP_ENDPOINT` and `OTEL_EXPORTER_OTLP_HEADERS` to the vendor's OTLP/HTTP values |

## Run it

```bash
.venv/bin/python -m demo ask "Where is my order A1001?"
.venv/bin/python -m demo ask "Is us-west down?" --chaos tool_error
.venv/bin/python -m demo scenarios                 # 1 healthy run + 1 run per failure mode
.venv/bin/python -m demo load -n 30 --chaos-rate 0.3 --concurrency 4   # fill dashboards
.venv/bin/python -m demo modes                     # list failure modes
```

Each run prints its answer, outcome, tokens, cost, latency and **trace id**. Paste the trace id
into your backend to open that trace.

## Failure modes and what to point at

| `--chaos` | What breaks | What to look for in the trace |
|---|---|---|
| `slow_retrieval` | Retrieval is slow | Long `rag.retrieve` span, while the LLM spans are normal |
| `empty_retrieval` | No docs found | `rag.results.count = 0`. The answer isn't grounded in any doc, so it may be made up |
| `wrong_retrieval` | Irrelevant docs with high scores | Doc ids that don't match the question. The answer sounds confident but is wrong |
| `tool_error` | Tools raise a 503 | `execute_tool` span in ERROR, with the exception. Watch the model recover or escalate |
| `tool_latency` | Tool takes 5 s | The latency is in the tool span, not in the model call |
| `llm_timeout` | Model call times out | `anthropic.messages.create` in ERROR with `error.type`. The whole request fails |
| `truncated_output` | `max_tokens` = 40 | `finish_reasons = max_tokens`. The answer is cut off |
| `token_bloat` | Huge irrelevant context | Input tokens and `demo.cost_usd` jump many times over |
| `runaway_loop` | Tool always says "call again" | Many `agent.step` spans. `agent.step_limit_reached` event. Cost adds up |

Good queries for a dashboard: p95 latency of `invoke_agent`, sum of `demo.cost_usd` by
`demo.chaos.modes` or `enduser.id`, error rate by `demo.outcome`, and token usage over time.

## Configuration

| Variable | Default | |
|---|---|---|
| `DEMO_MODEL` | `claude-opus-5-5` | Use a cheaper model for long load runs if cost matters, e.g. `claude-haiku-5-5` |
| `DEMO_EFFORT` | `low` | `low` / `medium` / `high`: more thinking, more tokens, slower |
| `DEMO_MAX_STEPS` | `6` | Guard against runaway agent loops |
| `--metadata-only` | off | Leave prompts and responses off the spans (ids, timing and tokens only) |

**Privacy note:** by default the demo records full prompts and responses on spans
(`content_mode: content`), so the audience can read conversations in the trace. With real users,
check that your backend's access and retention settings allow this, or use `--metadata-only`.

Costs come from list prices in `demo/pricing.py`. Check them before quoting numbers in a demo.
