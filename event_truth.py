# -*- coding: utf-8 -*-
"""Strict parsing and validation for event-level FDIA ground truth."""

import ast
import csv
from pathlib import Path

import numpy as np


REQUIRED_COLUMNS = (
    'event_id', 'start', 'end', 'length', 'buses', 'severity', 'delta_norm',
)


def _read_csv_rows(path):
    if not Path(path).is_file():
        raise FileNotFoundError(path)
    with open(path, 'r', encoding='utf-8-sig', newline='') as fh:
        rows = [
            row for row in fh
            if row.strip() and not row.lstrip().startswith('#')
        ]
    if not rows:
        raise ValueError(f'{path}: empty events file')
    return list(csv.DictReader(rows))


def parse_buses(value, n_bus=None):
    try:
        buses = ast.literal_eval(str(value).strip())
    except (SyntaxError, ValueError) as exc:
        raise ValueError(f'invalid buses value: {value!r}') from exc
    if not isinstance(buses, (list, tuple)) or not buses:
        raise ValueError(f'buses must be a non-empty list: {value!r}')
    out = [int(bus) for bus in buses]
    if len(set(out)) != len(out):
        raise ValueError(f'duplicate bus ids: {out}')
    if n_bus is not None and any(bus < 0 or bus >= n_bus for bus in out):
        raise ValueError(f'bus ids out of range [0, {n_bus}): {out}')
    return out


def read_events(path, n_bus=None):
    rows = _read_csv_rows(path)
    missing = [name for name in REQUIRED_COLUMNS if name not in rows[0]]
    if missing:
        raise ValueError(f'{path}: missing columns {missing}')
    events = []
    seen_ids = set()
    for lineno, row in enumerate(rows, start=2):
        try:
            event_id = int(row['event_id'])
            start = int(row['start'])
            end = int(row['end'])
            length = int(row['length'])
            buses = parse_buses(row['buses'], n_bus=n_bus)
            severity = float(row['severity'])
            delta_norm = float(row['delta_norm'])
        except (TypeError, ValueError) as exc:
            raise ValueError(f'{path}:{lineno}: {exc}') from exc
        if event_id in seen_ids:
            raise ValueError(f'{path}: duplicate event_id {event_id}')
        seen_ids.add(event_id)
        if end < start:
            raise ValueError(f'{path}:{lineno}: end < start')
        if length != end - start + 1:
            raise ValueError(
                f'{path}:{lineno}: length={length}, expected {end - start + 1}')
        if not np.isfinite(severity) or not np.isfinite(delta_norm):
            raise ValueError(f'{path}:{lineno}: non-finite severity metadata')
        events.append({
            'event_id': event_id,
            'start': start,
            'end': end,
            'length': length,
            'buses': buses,
            'severity': severity,
            'delta_norm': delta_norm,
        })
    events.sort(key=lambda item: (item['start'], item['event_id']))
    for prev, cur in zip(events, events[1:]):
        if cur['start'] <= prev['end']:
            raise ValueError(
                f'{path}: overlapping events {prev["event_id"]} and '
                f'{cur["event_id"]}')
    return events


def event_to_test_slice(event, start_idx):
    return event['start'] - start_idx, event['end'] - start_idx


def validate_against_labels(events, labels, start_idx, n_bus=None):
    labels = np.asarray(labels)
    expected = np.zeros(len(labels), dtype=np.int8)
    truth = np.full((len(labels), n_bus or 0), -1, dtype=np.int32)
    if n_bus is None:
        width = max((max(event['buses']) for event in events), default=-1) + 1
        truth = np.full((len(labels), width), -1, dtype=np.int32)
    per_event = []
    for event in events:
        lo, hi = event_to_test_slice(event, start_idx)
        if lo < 0 or hi >= len(labels):
            raise ValueError(
                f'event {event["event_id"]} test slice [{lo}, {hi}] outside '
                f'labels [0, {len(labels) - 1}] (start_idx={start_idx})')
        actual = int(labels[lo:hi + 1].sum())
        if actual != event['length']:
            raise ValueError(
                f'event {event["event_id"]}: labels contain {actual} attack '
                f'frames, events.csv declares {event["length"]}')
        expected[lo:hi + 1] = 1
        truth[lo:hi + 1, :] = -1
        truth[lo:hi + 1, np.asarray(event['buses'], dtype=int)] = event['event_id']
        per_event.append({
            **event,
            'test_start': int(lo),
            'test_end': int(hi),
        })
    if not np.array_equal(expected, labels.astype(np.int8)):
        missing = int(np.sum((labels == 1) & (expected == 0)))
        extra = int(np.sum((labels == 0) & (expected == 1)))
        raise ValueError(
            f'events.csv and labels disagree: {missing} unlisted attack '
            f'frames, {extra} non-event attack frames')
    return per_event, truth


def frame_truth(event_by_id, truth_map, frame_index):
    ids = truth_map[frame_index]
    return sorted({
        int(bus) for bus, event_id in enumerate(ids) if event_id >= 0
    })
