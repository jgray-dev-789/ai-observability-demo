"""A tiny in-memory knowledge base for a fictional SaaS company, "Lumen Cloud".

Retrieval is a small BM25 implementation in pure Python, so the demo needs no
vector database or embedding API. Each retrieval gets its own span with the
query, the documents returned and their scores - what you look at when an
answer is wrong because retrieval was wrong.
"""

from __future__ import annotations

import math
import re
import time
from collections import Counter
from dataclasses import dataclass

from opentelemetry.trace import Status, StatusCode

from .chaos import Chaos
from .telemetry import tracer


@dataclass
class Doc:
    id: str
    title: str
    text: str


DOCS = [
    Doc("kb-001", "Refund policy",
        "Lumen Cloud offers a full refund within 30 days of purchase for annual plans. "
        "Monthly plans can be cancelled anytime but are not refunded for the current month. "
        "Refunds are issued to the original payment method within 5-7 business days."),
    Doc("kb-002", "Plans and pricing",
        "Lumen Cloud has three plans: Starter ($19/month, 3 projects, community support), "
        "Pro ($79/month, unlimited projects, email support with 24h response), and "
        "Enterprise (custom pricing, SSO, 99.99% SLA, dedicated support engineer)."),
    Doc("kb-003", "Resetting your password",
        "To reset your password, open the login page and click 'Forgot password'. "
        "A reset link valid for 1 hour is emailed to you. Accounts with SSO must reset "
        "the password with their identity provider instead."),
    Doc("kb-004", "Service level agreement",
        "Pro plans have a 99.9% monthly uptime SLA. Enterprise plans have 99.99%. "
        "If uptime falls below the SLA, customers receive service credits of 10% of the "
        "monthly fee per 0.1% below target, up to 50%. Credits must be requested within 30 days."),
    Doc("kb-005", "Data export",
        "Customers can export all project data as JSON or CSV from Settings > Data > Export. "
        "Exports larger than 5 GB are delivered as a download link by email. "
        "Data is retained for 30 days after account cancellation, then deleted."),
    Doc("kb-006", "Regions and outages",
        "Lumen Cloud runs in us-east, us-west, eu-central and ap-south. "
        "Live incident status is published on the status page and can be checked by the "
        "support assistant with the service status tool."),
    Doc("kb-007", "Shipping hardware keys",
        "Enterprise customers can order hardware security keys. Orders ship within 2 "
        "business days; tracking numbers are available through order lookup."),
]

_TOKEN = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class KnowledgeBase:
    def __init__(self, docs: list[Doc] = DOCS, k1: float = 1.5, b: float = 0.75):
        self.docs = docs
        self.k1, self.b = k1, b
        self.doc_tokens = [Counter(_tokens(d.title + " " + d.text)) for d in docs]
        self.doc_len = [sum(c.values()) for c in self.doc_tokens]
        self.avg_len = sum(self.doc_len) / len(docs)
        df = Counter(t for c in self.doc_tokens for t in c)
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def _score(self, q: list[str], i: int) -> float:
        tf, dl = self.doc_tokens[i], self.doc_len[i]
        s = 0.0
        for t in q:
            if t in tf:
                f = tf[t]
                s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avg_len))
        return s

    def search(self, query: str, chaos: Chaos, top_k: int = 3, min_score: float = 1.0) -> list[tuple[Doc, float]]:
        with tracer().start_as_current_span("rag.retrieve") as span:
            span.set_attributes({
                "rag.query": query,
                "rag.top_k": top_k,
                "rag.index.size": len(self.docs),
                "rag.retriever": "bm25-in-memory",
            })

            if chaos.active("slow_retrieval"):
                span.add_event("chaos.injected", {"chaos.mode": "slow_retrieval"})
                time.sleep(chaos.slow_retrieval_seconds)

            q = _tokens(query)
            scored = sorted(((self.docs[i], self._score(q, i)) for i in range(len(self.docs))),
                            key=lambda x: x[1], reverse=True)
            results = [(d, s) for d, s in scored[:top_k] if s >= min_score]

            if chaos.active("empty_retrieval"):
                span.add_event("chaos.injected", {"chaos.mode": "empty_retrieval"})
                results = []
            elif chaos.active("wrong_retrieval"):
                span.add_event("chaos.injected", {"chaos.mode": "wrong_retrieval"})
                # Return the LEAST relevant docs, with fake high scores.
                results = [(d, 9.9) for d, _ in scored[::-1][:top_k]]

            span.set_attributes({
                "rag.results.count": len(results),
                "rag.results.doc_ids": [d.id for d, _ in results],
                "rag.results.scores": [round(s, 3) for _, s in results],
                "rag.results.top_score": round(results[0][1], 3) if results else 0.0,
            })
            if not results:
                # Not an exception, but worth flagging: the model will answer ungrounded.
                span.add_event("rag.no_relevant_context")
                span.set_status(Status(StatusCode.UNSET, "no documents above min_score"))
            return results
