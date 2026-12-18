"""USD cost per request, computed from the Messages API `usage` object.

Prices are per million tokens (Claude API list prices). Cache writes use the
5-minute rate (1.25x input); cache reads are listed separately per model.
Update this table if prices change.
"""

from __future__ import annotations

# model: (input, output, cache_read)
PRICES_PER_MTOK: dict[str, tuple[float, float, float]] = {
    "claude-opus-5-5": (4.00, 20.00, 0.20),
    "claude-opus-5": (5.00, 25.00, 0.50),
    "claude-opus-4-8": (5.00, 25.00, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00, 0.10),
    "claude-sonnet-5": (2.00, 10.00, 0.20),
    "claude-haiku-5-5": (0.10, 0.50, 0.01),
    "claude-fable-5-2": (8.00, 40.00, 0.20),
}


def cost_usd(model: str, usage) -> tuple[float, bool]:
    """Return (cost, price_known). `usage.input_tokens` excludes cache tokens."""
    prices = PRICES_PER_MTOK.get(model)
    known = prices is not None
    inp, out, cache_read = prices or PRICES_PER_MTOK["claude-opus-5-5"]
    cache_write = inp * 1.25
    total = (
        (usage.input_tokens or 0) * inp
        + (usage.output_tokens or 0) * out
        + (getattr(usage, "cache_read_input_tokens", 0) or 0) * cache_read
        + (getattr(usage, "cache_creation_input_tokens", 0) or 0) * cache_write
    ) / 1_000_000
    return round(total, 6), known
