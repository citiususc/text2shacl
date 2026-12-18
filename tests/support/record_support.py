"""Synthetic case records using the public persistence contract.

Preserves separately supplied test result/request fields; no legacy files or
campaign data, and no inferred phase state.
"""
import json
from pathlib import Path
from text2shacl.runtime.persistence.records import write_case_records


def write_details(directory, details):
    directory = Path(directory)
    result_path = directory / 'result.json'
    result = json.loads(result_path.read_text()) if result_path.exists() else {}
    for key in ('format', 'level', 'shape', 'records', 'details_in_trace', 'details'):
        result.pop(key, None)
    shape_path = directory / 'shapes.ttl'
    return write_case_records(str(directory), level='full', request=None,
                              result=result, details=details,
                              shape=shape_path.read_text() if shape_path.exists() else None)
