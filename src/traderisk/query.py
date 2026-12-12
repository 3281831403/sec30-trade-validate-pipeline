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
RISK_MAX = 101000

_BUCKET = re.compile(r"^T\d{5}$", re.I)


def check(spec):
    """Return ``(ok, reason)`` for a question."""
    if not isinstance(spec, dict):
        return False, "bad_shape"
    if set(spec) != {"trade", "min_risk", "lines"}:
        return False, "bad_fields"
    trade = spec["trade"]
    if not isinstance(trade, str) or not _BUCKET.match(trade):
        return False, "bad_trade"
    bound = spec["min_risk"]
    if isinstance(bound, bool) or not isinstance(bound, int):
        return False, "bad_risk"
    if not 0 <= bound <= RISK_MAX:
        return False, "bad_risk"
    take = spec["lines"]
    if isinstance(take, bool) or not isinstance(take, int):
        return False, "bad_lines"
    if not 1 <= take <= TAKE_MAX:
        return False, "bad_lines"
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
    key = (spec["trade"].upper(), spec["min_risk"], spec["lines"])
    cached = cache.fetch(key)
    if cached is not None:
        return cached
    budget.spend(1)
    hits = []
    for record in index["postings"].get(key[0], ()):
        if record["risk"] < key[1]:
            continue
        hits.append(_hit(record))
        budget.spend(1)
        if len(hits) >= key[2]:
            break
    cache.store(key, hits)
    return hits
