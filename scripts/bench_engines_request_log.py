"""Join benchmark requests to gateway timings by ID, then by order.

Prefer a timing row over the sparse settlement event for the same request.
Ordered matching skips claimed IDs and warmup rows.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

ENGINE_SOURCE = "apxinf.ledger"

# Prefixes an OpenAI-compatible surface may put in front of the ledger id.
_RESPONSE_PREFIXES = ("chatcmpl-", "cmpl-")


def normalize_request_id(value):
    """Ledger/response id -> comparable key (None-safe)."""
    if not isinstance(value, str):
        return ""
    text = value.strip()
    for prefix in _RESPONSE_PREFIXES:
        if text.startswith(prefix):
            text = text[len(prefix):]
            break
    return text.strip().lower()


def parse_timestamp(value):
    """Parse the ledger's ISO timestamp (`...Z` or `+00:00`); None when unusable."""
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        stamp = datetime.fromisoformat(text)
    except ValueError:
        return None
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=timezone.utc)
    return stamp


def load_ledger(path):
    """Ledger rows in file order. Lines without a `request_id` are ignored."""
    rows = []
    if not path:
        return rows
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(row, dict) and normalize_request_id(row.get("request_id")):
                    rows.append(row)
    except OSError:
        return []
    return rows


def _has_durations(row):
    return row.get("prefill_ms") is not None or row.get("decode_ms") is not None


def index_ledger(rows):
    """request_id -> best row: a row carrying durations beats a sparse row."""
    index = {}
    for row in rows:
        key = normalize_request_id(row.get("request_id"))
        if not key:
            continue
        prior = index.get(key)
        if prior is None or (_has_durations(row) and not _has_durations(prior)):
            index[key] = row
    return index


def _apply(record, row, join):
    record["engine_prefill_ms"] = row.get("prefill_ms")
    record["engine_decode_ms"] = row.get("decode_ms")
    record["engine_decode_ms_per_token"] = row.get("decode_ms_per_token")
    record["engine_decode_tokens"] = row.get("completion_tokens")
    record["engine_ttft_ms"] = row.get("ttft_ms")
    record["engine_ledger_request_id"] = row.get("request_id")
    record["engine_ledger_join"] = join
    record["engine_source"] = ENGINE_SOURCE


def attach_request_log(records, path, window=None, n_warmup=0):
    """Attach timings in place and return the number of matched requests."""
    rows = load_ledger(path)
    if not rows:
        return 0
    index = index_ledger(rows)
    matched = 0
    claimed = set()
    unmatched = []
    for record in records:
        key = normalize_request_id(record.get("response_id"))
        row = index.get(key)
        if row is None:
            unmatched.append(record)
            continue
        _apply(record, row, "request_id")
        claimed.add(key)
        matched += 1

    if not unmatched:
        return matched

    if window:
        start, end = parse_timestamp(window[0]), parse_timestamp(window[1])
        if start is not None and end is not None:
            in_window = [
                row for row in rows
                if (stamp := parse_timestamp(row.get("ts"))) is not None and start <= stamp <= end
            ]
            rows = in_window or rows

    spare = [row for row in rows if normalize_request_id(row.get("request_id")) not in claimed]
    if n_warmup:
        spare = spare[int(n_warmup):]
    for record, row in zip(unmatched, spare):
        _apply(record, row, "ordered")
        matched += 1
    return matched
