"""Portable tables use the same normalized result as HTML and JSON."""
import csv
import json
from pathlib import Path


def cell(value):
    if value is None:
        return ''
    if isinstance(value, (dict,list,tuple)):
        return json.dumps(value,ensure_ascii=False,sort_keys=True)
    return str(value)


def write_csv(path, rows, fields=()):
    rows = list(rows)
    fields = list(dict.fromkeys([*fields, *(k for row in rows for k in row)]))
    with Path(path).open('w',encoding='utf-8',newline='') as handle:
        writer = csv.DictWriter(handle,fieldnames=fields)
        writer.writeheader()
        writer.writerows({k:cell(v) for k,v in row.items()} for row in rows)
