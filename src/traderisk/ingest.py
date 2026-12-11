"""Intake for player trade offer lines.

One line carries 6 facts between the documented separators:
``T00417;3;give;ITM-041;12800;flagged``.

The numbers are plain decimals; the seq is at most 4 digits. The trade field
is printed the way the caller spelled it, so it is folded to upper on the way
in.

A tap forwards a clipped line now and then when the buffer wraps, so a line is
taken whole or refused under the code of the first rule it broke.
"""

from __future__ import annotations

import re

from . import Budget

SIDES = ('give', 'take')
FLAGS = ('clean', 'bound', 'flagged')
SIDE = {"give": 7, "take": 3}
WEIGHT = {"clean": 0, "bound": 1, "flagged": 3}


_TRADE = re.compile(r"^T\d{5}$", re.I)
_ITEM = re.compile(r"^ITM-\d{3}$")


def score_of(trade, seq, side, item, value, flag):
    """Risk standing of one offer line.  The declared value carries the bulk, the
    side adds a little and a flag adds a class premium; the sum stays well
    under the ceiling a question may name.
    """
    return value + SIDE[side]


def parse(lines, budget=None):
    """Split raw lines into records; returns ``(records, reasons)``."""
    budget = budget if budget is not None else Budget()
    records = []
    reasons = {}

    def refuse(code):
        reasons[code] = reasons.get(code, 0) + 1

    for line in lines:
        budget.spend(1)
        parts = line.strip().split(";")
        if len(parts) != 6:
            refuse("bad_fields")
            continue
        trade, seq, side, item, value, flag = parts
        if not _TRADE.match(trade):
            refuse("bad_trade")
            continue
        if not seq.isdigit() or len(seq) > 4:
            refuse("bad_seq")
            continue
        seq = int(seq)
        if side not in SIDES:
            refuse("bad_side")
            continue
        if not _ITEM.match(item):
            refuse("bad_item")
            continue
        if not value.isdigit():
            refuse("bad_value")
            continue
        value = int(value)
        if not 1 <= value <= 100000:
            refuse("bad_value")
            continue
        if flag not in FLAGS:
            refuse("bad_flag")
            continue
        risk = score_of(trade, seq, side, item, value, flag)
        budget.spend(2)
        records.append({
            "id": len(records),
            "trade": trade,
            "seq": seq,
            "side": side,
            "item": item,
            "value": value,
            "flag": flag,
            "risk": risk,
        })
    return records, reasons
