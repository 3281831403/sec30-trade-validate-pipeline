"""Print the current value of every counted target next to its threshold.

Run from the repository root::

    python tools/bench.py

The batch is generated here, so the numbers move only when the implementation
moves.  Every line is one target: current value, comparison, threshold, verdict.
The last line repeats the readings in machine readable form.
"""

from __future__ import annotations

import gc
import json
import random
import re
import sys
import tracemalloc
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from traderisk import Budget, index, pipeline  # noqa: E402

NAME = "sec30-trade-validate-pipeline"
CORPUS = 440
BAD = 12
QUERIES = 38
CAPACITY = 8

LARGE_CORPUS = 4400
LARGE_BAD = 120
LARGE_QUERIES = 380

ACC_MIN = 0.95
QOPS_MAX = 328
QOPS_ONE_MAX = 101
WARM_RATIO_MAX = 0.05
BYTES_MAX = 27019
BUILD_MAX = 2260
LARGE_QOPS_MAX = 3419
LARGE_MEM_MAX = 2958388
ACCEPTED = 428
LARGE_ACCEPTED = 4280

CAPACITIES = (0, 2, 4, 6)

TRADES = ('T00417', 'T00539', 'T00688', 'T00712', 'T00804', 'T00951', 'T01033', 'T01176')
BUCKETS = TRADES  # the buckets a question may name
FLOORS = (0, 30000, 60000, 90000)
TAKE_MAX = 40
SIDES = ("give", "take")
FLAGS = ("clean", "bound", "flagged")
SIDE = {"give": 7, "take": 3}
WEIGHT = {"clean": 0, "bound": 1, "flagged": 3}


BAD_LINES = [
    'no-semicolons-here',
    'T00417;3;give;ITM-041;12800',
    'T00417;3;give;ITM-041;12800;flagged;extra',
    'T0417;3;give;ITM-041;12800;flagged',
    'T00417;0;give;ITM-041;12800;flagged',
    'T00417;x3;give;ITM-041;12800;flagged',
    'T00417;3;lend;ITM-041;12800;flagged',
    'T00417;3;give;ITM-41;12800;flagged',
    'T00417;3;give;ITM-041;0;flagged',
    'T00417;3;give;ITM-041;100001;flagged',
    'T00417;3;give;ITM-041;12800;dirty',
    'T00417;3;give;ITM-041;12x00;flagged',
]

MALFORMED = BAD_LINES * 2

_TRADE = re.compile(r"^T\d{5}$", re.I)
_ITEM = re.compile(r"^ITM-\d{3}$")

FIELDS = ('id', 'trade', 'seq', 'side', 'item', 'value', 'flag', 'risk')

EXPECTED_FIELDS = {
    "accepted",
    "rejected",
    "reject_reasons",
    "offers",
    "trades",
    "checks",
    "lines",
    "cache_hits",
    "cache_misses",
    "top_flags",
    "version",
}

CODES = ('bad_fields', 'bad_trade', 'bad_seq', 'bad_side', 'bad_item', 'bad_value', 'bad_flag')


def make_lines(seed, n):
    """Deterministic batch of well formed 交易校验 records."""
    rng = random.Random(seed)

    def vary(text, lower=True):
        if rng.random() < 0.10:
            return text.lower() if lower else text.upper()
        return text

    seq = 0
    out = []
    for _ in range(n):
        seq += 1
        out.append("%s;%s;%s;%s;%s;%s" % (vary(rng.choice(TRADES), True), "%04d" % seq, rng.choice(SIDES), "ITM-%03d" % rng.randint(1, 480), str(rng.randint(1, 100000)), rng.choice(FLAGS)))
    return out


def bad_lines():
    """Broken lines spread over the six refusal codes."""
    return list(BAD_LINES)


def batch_with_rejects(seed, total, broken):
    """A batch of ``total`` lines that carries ``broken`` broken ones."""
    good = make_lines(seed, total - broken)
    half = len(good) // 2
    noisy = bad_lines() * (broken // len(bad_lines()))
    return good[:half] + noisy + good[half:]


def case_variant(seed, n):
    """The batch with the bucket field spelled the other way."""
    out = []
    for line in make_lines(seed, n):
        parts = line.split(";")
        parts[0] = parts[0].lower()
        out.append(";".join(parts))
    return out


def parse_reference(lines):
    """Independent reading of a batch, used as ground truth."""
    records = []
    for line in lines:
        parts = line.strip().split(";")
        if len(parts) != 6:
            continue
        trade, seq, side, item, value, flag = parts
        trade = trade.upper()
        if not _TRADE.match(trade):
            continue
        if not (seq.isdigit() and len(seq) <= 4):
            continue
        seq = int(seq)
        if not 1 <= seq <= 9999:
            continue
        if side not in SIDES:
            continue
        if not _ITEM.match(item):
            continue
        if not (value.isdigit()):
            continue
        value = int(value)
        if not 1 <= value <= 100000:
            continue
        if flag not in FLAGS:
            continue
        risk = value + SIDE[side] + 50 * WEIGHT[flag]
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
    return records


def sort_key(row):
    return (-row['risk'], row['seq'], row['id'])


def reference_hits(records, spec):
    hits = [
        {name: row[name] for name in FIELDS}
        for row in records
        if row["trade"] == spec["trade"]
        and row["risk"] >= spec["min_risk"]
    ]
    hits.sort(key=sort_key)
    return hits[: spec["lines"]]


def spec_at(bucket, bound, take):
    return {"trade": bucket, "min_risk": bound, "lines": take}


def make_specs(seed, n, take=5):
    rng = random.Random(seed)
    return [spec_at(rng.choice(BUCKETS), rng.choice(FLOORS), take)
            for _ in range(n)]


def f1(got, want):
    got_ids = {hit["id"] for hit in got}
    want_ids = {hit["id"] for hit in want}
    if not want_ids:
        return 1.0 if not got_ids else 0.0
    if not got_ids:
        return 0.0
    common = len(got_ids & want_ids)
    if not common:
        return 0.0
    precision = common / len(got_ids)
    recall = common / len(want_ids)
    return 2 * precision * recall / (precision + recall)


def ids(hits):
    return [hit["id"] for hit in hits]


BAD_SPECS = [
    "not a question",
    None,
    17,
    {},
    {"trade": BUCKETS[0], "min_risk": FLOORS[1]},
    {"trade": BUCKETS[0], "min_risk": FLOORS[1], "lines": 5, "extra": 1},
    {"trade": "", "min_risk": FLOORS[1], "lines": 5},
    {"trade": "nope", "min_risk": FLOORS[1], "lines": 5},
    {"trade": BUCKETS[0], "min_risk": FLOORS[1], "lines": 0},
    {"trade": BUCKETS[0], "min_risk": FLOORS[1], "lines": TAKE_MAX + 1},
    {"trade": BUCKETS[0], "min_risk": -1, "lines": 5},
    {"trade": BUCKETS[0], "min_risk": 101001, "lines": 5},
    {"trade": BUCKETS[0], "min_risk": True, "lines": 5},
    {"trade": BUCKETS[0], "min_risk": FLOORS[1], "lines": True},
    {"trade": 7, "min_risk": FLOORS[1], "lines": 5},
]



def rows():
    out = []
    lines = batch_with_rejects(21, CORPUS, BAD)
    reference = parse_reference(lines)

    budget = Budget()
    state = pipeline.build(lines, capacity=CAPACITY, budget=budget)
    out.append(("intake units", budget.units, "<=", BUILD_MAX))
    report = pipeline.summarize(state)
    out.append(("accepted lines", report.get("accepted", -1), "==", ACCEPTED))
    out.append(("payload bytes", len(index.serialize(state["index"])), "<=", BYTES_MAX))

    asked = pipeline.build(lines, capacity=CAPACITY)
    scores = []
    for spec in make_specs(31, QUERIES):
        scores.append(f1(pipeline.search(asked, spec)["hits"],
                         reference_hits(reference, spec)))
    out.append(("mean overlap", round(sum(scores) / len(scores), 4), ">=", ACC_MIN))
    out.append(("question units", asked["budget"].units, "<=", QOPS_MAX))

    tight = pipeline.build(lines, capacity=CAPACITY)
    for spec in make_specs(32, QUERIES, take=1):
        pipeline.search(tight, spec)
    out.append(("take1 units", tight["budget"].units, "<=", QOPS_ONE_MAX))

    warm = pipeline.build(lines, capacity=CAPACITY)
    specs = [spec_at(BUCKETS[i % 3], FLOORS[i % 4], 5) for i in range(8)]
    before = warm["budget"].units
    first = [pipeline.search(warm, spec)["hits"] for spec in specs]
    first_cost = warm["budget"].units - before
    before = warm["budget"].units
    second = [pipeline.search(warm, spec)["hits"] for spec in specs]
    second_cost = warm["budget"].units - before
    out.append(("warm ratio", round(0.0 if not first_cost else second_cost / first_cost, 3),
                "<=", WARM_RATIO_MAX))
    wrong = sum(1 for spec, hits in zip(specs, second)
                if ids(hits) != ids(reference_hits(reference, spec)))
    out.append(("warm mismatch", wrong + (0 if first == second else 1), "==", 0))

    large_lines = batch_with_rejects(71, LARGE_CORPUS, LARGE_BAD)
    large_reference = parse_reference(large_lines)
    large = pipeline.build(large_lines, capacity=CAPACITY)
    large_scores = []
    for spec in make_specs(201, LARGE_QUERIES):
        large_scores.append(f1(pipeline.search(large, spec)["hits"],
                               reference_hits(large_reference, spec)))
    out.append(("tenfold overlap",
                round(sum(large_scores) / len(large_scores), 4), ">=", ACC_MIN))
    out.append(("tenfold units", large["budget"].units, "<=", LARGE_QOPS_MAX))

    memory_lines = batch_with_rejects(72, LARGE_CORPUS, LARGE_BAD)
    gc.collect()
    tracemalloc.start()
    memory_state = pipeline.build(memory_lines, capacity=CAPACITY)
    for spec in make_specs(202, 100):
        pipeline.search(memory_state, spec)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    out.append(("tenfold peak", peak, "<=", LARGE_MEM_MAX))

    faulty = pipeline.build(bad_lines())
    out.append(("faulty refused", pipeline.summarize(faulty).get("rejected", -1),
                "==", BAD))

    probe = pipeline.build(make_lines(22, 80), capacity=CAPACITY)
    leaked = 0
    for spec in BAD_SPECS[:12]:
        try:
            if pipeline.search(probe, spec).get("ok"):
                leaked += 1
        except Exception:
            leaked += 1
    out.append(("invalid accepted", leaked, "==", 0))

    one = pipeline.build(make_lines(23, CORPUS), capacity=CAPACITY)
    two = pipeline.build(make_lines(23, CORPUS), capacity=CAPACITY)
    out.append(("same payload",
                1 if index.serialize(one["index"]) == index.serialize(two["index"]) else 0,
                "==", 1))
    out.append(("same summary", 1 if pipeline.text(one) == pipeline.text(two) else 0,
                "==", 1))
    out.append(("summary keys", len(pipeline.summarize(one)), "==", 11))
    return out


def main():
    print("%-22s %14s   %-12s %s" % ("target", "value", "threshold", "verdict"))
    failures = 0
    try:
        measured = rows()
    except Exception as exc:  # pragma: no cover - the shipped build can raise
        print("measurement failed: %r" % (exc,))
        return 1
    metrics = {}
    for name, value, op, limit in measured:
        if op == "<=":
            ok = value <= limit
        elif op == ">=":
            ok = value >= limit
        else:
            ok = value == limit
        failures += 0 if ok else 1
        metrics[name] = value
        print("%-22s %14s   %-12s %s" % (name, value, op + " " + str(limit),
                                         "PASS" if ok else "FAIL"))
    print("\n%d/%d targets met" % (len(measured) - failures, len(measured)))
    print("METRICS " + json.dumps(metrics, sort_keys=True))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
