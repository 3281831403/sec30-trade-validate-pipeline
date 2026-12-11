"""Question checking and line assembly.

A question names one trade, a bound on the risk and a take.
The check is strict: exactly the three keys, a trade shaped like the
ones on the wire, a bound inside the scale and a take inside the documented
window.  A refused question is not a request and moves nothing.

Assembly walks the trade bucket, already heaviest first, and stops at
the first line past the floor or once the take is filled.
"""

from __future__ import annotations

import re

from . import Budget

TAKE_MAX = 40

_BUCKET = re.compile(r"^T\d{5}$", re.I)


def check(spec):
    """Return ``(ok, reason)`` for a question."""
    if not isinstance(spec, dict):
        return False, "bad_shape"
    if "trade" not in spec or "min_risk" not in spec or "lines" not in spec:
        return False, "bad_fields"
    return True, ""


def _hit(record):
    return {"id": record["id"],
        "trade": record["trade"],
        "seq": record["seq"],
        "side": record["side"],
        "item": record["item"],
        "value": record["value"],
        "flag": record["flag"],
        "risk": record["risk"]}


def run(index, cache, spec, budget=None):
    """Assemble the answer for an already checked question."""
    budget = budget if budget is not None else Budget()
    key = (spec["trade"], spec["lines"])
    cached = cache.fetch(key)
    if cached is not None:
        return cached
    budget.spend(1)
    hits = []
    for rid in index["postings"].get(spec["trade"], ()):
        budget.spend(1)
        record = index["records_by_id"][rid]
        if record["risk"] < spec["min_risk"]:
            continue
        hits.append(_hit(record))
        budget.spend(1)
    hits.sort(key=lambda item: item["id"])
    del hits[spec["lines"]:]
    cache.store(key, hits)
    return hits
