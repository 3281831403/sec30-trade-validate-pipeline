"""Player trade offer lines.

Targets:
  accuracy      overlap against an independent reading, positions exact
  latency       question units, warm re-asks nearly free, tenfold scale
  payload       serialized bytes, round trip, stability
  intake        units for the base batch, no work for refused lines
  consistency   store, index and the reference agree at every capacity;
                a returned list belongs to its caller
  robustness    broken lines and malformed questions refused, no trace
  determinism   two runs over one batch render identical bytes and text
  observability the summary carries every documented column
"""

from __future__ import annotations

import json
import random
import re

from traderisk import pipeline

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



def test_batch_reports_clean_and_broken_lines():
    lines = make_lines(11, 46) + bad_lines()
    state = pipeline.build(lines)
    report = pipeline.summarize(state)
    assert report["accepted"] == 46
    assert report["rejected"] == BAD
    assert report["offers"] == 46
    assert sum(report["reject_reasons"].values()) == BAD


def test_hit_shape_and_ranking():
    lines = make_lines(12, 120)
    reference = parse_reference(lines)
    state = pipeline.build(lines)
    spec = spec_at(BUCKETS[0], FLOORS[0], 5)
    answer = pipeline.search(state, spec)
    assert answer["ok"] is True
    hits = answer["hits"]
    want = reference_hits(reference, spec)
    assert isinstance(hits, list)
    assert hits
    assert len(hits) <= 5
    for hit in hits:
        assert set(hit) == set(FIELDS)
        assert isinstance(hit["id"], int) and not isinstance(hit["id"], bool)
        assert hit["trade"] == BUCKETS[0]
    assert [sort_key(hit) for hit in hits] == [sort_key(hit) for hit in want]


def test_bound_narrows_the_bucket():
    lines = make_lines(13, 160)
    reference = parse_reference(lines)
    state = pipeline.build(lines)
    spec = spec_at(BUCKETS[1], FLOORS[2], 8)
    got = [hit["id"] for hit in pipeline.search(state, spec)["hits"]]
    want = [hit["id"] for hit in reference_hits(reference, spec)]
    assert got == want
    assert all(hit["risk"] >= FLOORS[2]
               for hit in pipeline.search(state, spec)["hits"])


def test_broken_lines_stay_out_of_the_payload():
    good = make_lines(14, 24)
    lines = good[:12] + bad_lines() + good[12:]
    state = pipeline.build(lines)
    report = pipeline.summarize(state)
    assert report["accepted"] == 24
    assert report["rejected"] == BAD
    assert report["offers"] == 24


def test_summary_column_set():
    lines = make_lines(15, 40)
    state = pipeline.build(lines)
    report = pipeline.summarize(state)
    assert set(report) == EXPECTED_FIELDS
    assert report["version"] == "1"
    assert report["accepted"] == 40
    assert isinstance(report["top_flags"], list)
    assert len(report["top_flags"]) <= 3
    rendered = pipeline.text(state)
    assert json.loads(rendered)["accepted"] == 40
