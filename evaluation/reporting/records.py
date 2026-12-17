"""Normalized campaigns and canonical read-only persistence access."""
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Campaign:
    root: Path
    manifest: dict = field(default_factory=dict)
    cases: list = field(default_factory=list)
    inputs: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)
    official: dict | None = None
    evaluator: dict | None = None


def metric(definition, numerator, denominator, value, state='evaluated'):
    return dict(definition=definition, numerator=numerator, denominator=denominator,
                value=value, state=state)
