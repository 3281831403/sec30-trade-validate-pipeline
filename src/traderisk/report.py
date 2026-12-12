"""Run summary.

A handful of counters an operator copies into a ticket, the store counters and
the three busiest buckets.  The text form is the same document with sorted
keys.
"""

from __future__ import annotations

import json


def build(state):
    """Collect the counters for a run."""
    stats = state["stats"]
    cache = state["cache"]
    flags = {}
    for record in state["records"]:
        flags[record["flag"]] = flags.get(record["flag"], 0) + 1
    top_flags = sorted(flags.items(), key=lambda pair: (-pair[1], pair[0]))[:3]
    return {
        "accepted": int(stats.get("accepted", 0)),
        "rejected": int(stats.get("rejected", 0)),
        "reject_reasons": dict(stats.get("reject_reasons", {})),
        "offers": len(state["records"]),
        "trades": len(state["index"]["vocab"]),
        "checks": int(stats.get("requests", 0)),
        "lines": int(stats.get("hits", 0)),
        "cache_hits": cache.hits,
        "cache_misses": cache.misses,
        "top_flags": [name for name, _ in top_flags],
        "version": "1",
    }


def render(report):
    """Render a summary as text."""
    return json.dumps(report, indent=1, sort_keys=True)
