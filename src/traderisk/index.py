"""Trade postings over accepted records.

A question names one trade, so every line is filed under the
trade it names.  Each bucket is ordered heaviest first, ties falling
back to the record key and then to intake order, so a reader can stop as soon
as the floor is crossed or the take is filled.

The payload is one compact JSON document: rows are positional arrays and the
trade table is the only map, which keeps the bytes close to the data.
"""

from __future__ import annotations

import io
import json

from . import Budget

_MAGIC = "TR2"
_FIELDS = ('id', 'trade', 'seq', 'side', 'item', 'value', 'flag', 'risk')


def bucket_of(record):
    """The trade one record belongs to."""
    return record["trade"]


def rank_key(record):
    """Ordering key of one record: risk standing first, then the record key, then intake order."""
    return (-record["risk"], record["seq"], record["id"])


def build(records, budget=None):
    """File every line under its trade; one unit per record and per
    filing."""
    budget = budget if budget is not None else Budget()
    postings = {}
    for record in records:
        budget.spend(1)
        bucket = bucket_of(record)
        budget.spend(1)
        postings.setdefault(bucket, []).append(record)
    for bucket, rows in postings.items():
        budget.spend(len(rows))
        rows.sort(key=rank_key)
        postings[bucket] = rows
    by_id = {record["id"]: record for record in records}
    return {
        "records": list(records),
        "records_by_id": by_id,
        "postings": postings,
        "vocab": sorted(postings),
    }


def serialize(index):
    """Write the index out as bytes.

    Rows are encoded one at a time straight into a byte buffer, so neither a
    text copy of the whole document nor a list of every row exists in memory
    alongside the index.
    """
    records = sorted(index["records"], key=lambda record: record["id"])
    buffer = io.BytesIO()
    writer = io.TextIOWrapper(buffer, encoding="utf-8", write_through=True)
    writer.write('{"f":')
    writer.write(json.dumps(list(_FIELDS), separators=(",", ":")))
    writer.write(',"m":')
    writer.write(json.dumps(_MAGIC))
    writer.write(',"p":')
    writer.write(json.dumps({bucket: [record["id"] for record in bucket_rows]
                             for bucket, bucket_rows in sorted(index["postings"].items())},
                            separators=(",", ":"), sort_keys=True))
    writer.write(',"r":[')
    for position, record in enumerate(records):
        if position:
            writer.write(",")
        writer.write(json.dumps([record[name] for name in _FIELDS],
                                separators=(",", ":")))
    writer.write("]}")
    writer.detach()
    return buffer.getvalue()


def deserialize(data):
    """Rebuild an index from :func:`serialize` output."""
    payload = json.loads(data.decode("utf-8"))
    if payload.get("m") != _MAGIC:
        raise ValueError("unknown index payload")
    names = list(payload["f"])
    records = [dict(zip(names, row)) for row in payload["r"]]
    by_id = {record["id"]: record for record in records}
    postings = {bucket: [by_id[rid] for rid in ids]
                for bucket, ids in payload["p"].items()}
    for rows in postings.values():
        rows.sort(key=rank_key)
    return {
        "records": records,
        "records_by_id": by_id,
        "postings": postings,
        "vocab": sorted(postings),
    }
