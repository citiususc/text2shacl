"""Versioned, lossless records of a run's state that can be resumed: a run suspended on a person (an interaction), or
interrupted at a safe point (``text2shacl.runtime.run_control``: a pause, a budget stop) — the record then says so
(``interruption``: reason and the node to re-enter). JSON only, explicit envelopes, never pickle. Loading never executes
model work."""
from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import re
from dataclasses import fields, is_dataclass

from rdflib import BNode, Graph, Literal, URIRef

from text2shacl.runtime.human_interaction import InteractionRefused, SUSPENDED, execution_phase
from text2shacl.workflows import base
from text2shacl.runtime import execution_budget
from text2shacl.ontology import ontology_entities
from text2shacl.config import schema

FORMAT = "text2shacl-suspended-state/1"


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(value):
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


# A persisted dataclass is named by its module and class. No wire aliases of former module names — a state
# persisted by the former package is refused as incompatible, never translated.
INTERRUPTION_REASONS = ("manual_pause", "budget")  # a cancel is terminal: it leaves no state to resume


def _wire_name(cls):
    return f"{cls.__module__}.{cls.__name__}"


def _classes():
    return {_wire_name(c): c for module in (base, schema, execution_budget)
            for c in vars(module).values() if isinstance(c, type) and is_dataclass(c)}


def _encode(value):
    """Explicit envelopes avoid collisions with arbitrary user JSON dictionaries."""
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float and math.isfinite(value):
        return value
    if isinstance(value, Literal):
        return {"type": "literal", "value": str(value), "language": value.language,
                "datatype": str(value.datatype) if value.datatype else None}
    if isinstance(value, (URIRef, BNode)):
        return {"type": type(value).__name__, "value": str(value)}
    if isinstance(value, Graph):
        return {"type": "graph", "triples": [[_encode(t) for t in triple] for triple in value],
                "namespaces": [[p, str(n)] for p, n in value.namespaces()]}
    if isinstance(value, bytes):
        return {"type": "bytes", "value": base64.b64encode(value).decode("ascii")}
    if is_dataclass(value) and not isinstance(value, type):
        name = _wire_name(type(value))
        if name in _classes():
            return {"type": "dataclass", "class": name,
                    "fields": {f.name: _encode(getattr(value, f.name)) for f in fields(value)}}
    if isinstance(value, dict):
        if not all(type(k) is str for k in value):
            raise TypeError("suspended state dictionaries require string keys")
        return {"type": "dict", "items": {k: _encode(v) for k, v in value.items()}}
    if isinstance(value, (list, tuple)):
        return {"type": "tuple" if isinstance(value, tuple) else "list", "items": [_encode(v) for v in value]}
    raise TypeError(f"cannot persist suspended state value of type {type(value).__name__}")


def _decode(value):
    if not isinstance(value, dict):
        return value
    kind = value["type"]
    if kind == "dict":
        return {k: _decode(v) for k, v in value["items"].items()}
    if kind in ("list", "tuple"):
        items = [_decode(v) for v in value["items"]]
        return tuple(items) if kind == "tuple" else items
    if kind == "dataclass":
        return _classes()[value["class"]](**{k: _decode(v) for k, v in value["fields"].items()})
    if kind == "bytes":
        return base64.b64decode(value["value"], validate=True)
    if kind == "URIRef":
        return URIRef(value["value"])
    if kind == "BNode":
        return BNode(value["value"])
    if kind == "literal":
        return Literal(value["value"], lang=value["language"], datatype=value["datatype"], normalize=False)
    if kind == "graph":
        graph = Graph(bind_namespaces="none")
        for prefix, namespace in value["namespaces"]:
            graph.bind(prefix, namespace)
        for triple in value["triples"]:
            graph.add(tuple(_decode(t) for t in triple))
        return graph
    raise ValueError(f"unknown suspended state encoding {kind!r}")


def _fingerprint(system):
    return _digest(_encode({
        "configuration": system.config.as_dict(), "interaction_mode": system.interaction_mode,
        "review_sensitivity": system.review_sensitivity, "review_presentation": system.review_presentation,
        "profiles": [p.identity() for p in system.validation_profiles],
        "budgets": system.budgets, "model_settings": system.model_settings,
        "on_demand_settings": system.on_demand_settings, "context_consumers": system.context_consumers,
        "context_evidence": system.context_evidence, "defer_composition": system.defer_composition,
        # An injected Linker embedder binds the state to its embedding space (a resume with another
        # space is refused before the state is consumed); absent without one, so earlier states keep their digest.
        **({"linker_embedding_space": system.linker_embedding_space}
           if getattr(system, "linker_embedding_space", None) is not None else {}),
    }))


_CONSUMED = re.compile(r"consumed-[0-9a-f]{64}\.json")


def checkpoint_sequence(directory):
    """The sequence of the next interruption checkpoint written in ``directory`` (a run's or a batch item's): 1 +
    the states this directory has consumed (their exclusive ``consumed-<sha256>.json`` markers), or None before
    any. A checkpoint may hold exactly the state an earlier one held (paused again before the same node, with no call
    in between); its sequence keeps its digest, and so its consumption marker, its own."""
    consumed = sum(1 for name in os.listdir(directory) if _CONSUMED.fullmatch(name)) if os.path.isdir(directory) else 0
    return consumed + 1 if consumed else None


def suspended_state_record(state, *, system, interruption=None, sequence=None):
    """Capture every state field; unsupported values fail instead of being stringified. ``interruption``
    ({reason, entry_node}): the state is a safe-point checkpoint (not suspended on a person) to re-enter at
    ``entry_node``; without it the state must be suspended. ``sequence`` (an interruption's, from
    ``checkpoint_sequence``; absent for a directory's first, so earlier checkpoints keep their digest) is bound into
    the digest as ``checkpoint_sequence``."""
    if sequence is not None and (interruption is None or isinstance(sequence, bool) or not isinstance(sequence, int)
                                 or sequence < 2):
        raise ValueError("a checkpoint sequence is an interruption's, an integer from 2")
    if interruption is None and execution_phase(state) != SUSPENDED:
        raise InteractionRefused("incompatible_state", "state", "only a suspended state can be persisted")
    if interruption is not None:
        if set(interruption) != {"reason", "entry_node"} or interruption["reason"] not in INTERRUPTION_REASONS \
                or not isinstance(interruption["entry_node"], str) or not interruption["entry_node"]:
            raise ValueError(f"an interruption record is {{reason: {'|'.join(INTERRUPTION_REASONS)}, entry_node}}, "
                             f"not {interruption!r}")
        if execution_phase(state) == SUSPENDED:
            raise InteractionRefused("incompatible_state", "state", "a suspended state is not an interruption")
    # Reuse preparation for ontology resources. All other graphs (including checkpoint
    # artifacts), RDF terms, bytes and tuples have explicit lossless encodings.
    values = {k: v for k, v in state.items() if k not in ("ontology_graph", "ontology_terms")}
    body = {"state": _encode(values), "configuration_fingerprint": _fingerprint(system),
            "ontology_sha256": hashlib.sha256(state["request"].ontology.encode("utf-8")).hexdigest(),
            "ontology_resources": [k for k in ("ontology_graph", "ontology_terms") if k in state]}
    if interruption is not None:
        body["interruption"] = dict(interruption)
    if sequence is not None:
        body["checkpoint_sequence"] = sequence
    return {"format": FORMAT, "body": body, "sha256": _digest(body)}


def finished_state_record(state, *, system):
    """The end state of a run that finished (it has a ``generation_result`` and waits for nobody), as a digest-bound
    record of the same format, ``finished: true``: what a combined batch persists of each finished item when the batch
    may be interrupted, so a later process restores it instead of running the item again."""
    if execution_phase(state) == SUSPENDED or state.get("generation_result") is None:
        raise ValueError("only a finished run's state (with its generation result) is persisted as finished")
    values = {k: v for k, v in state.items() if k not in ("ontology_graph", "ontology_terms")}
    body = {"state": _encode(values), "configuration_fingerprint": _fingerprint(system),
            "ontology_sha256": hashlib.sha256(state["request"].ontology.encode("utf-8")).hexdigest(),
            "ontology_resources": [k for k in ("ontology_graph", "ontology_terms") if k in state],
            "finished": True}
    return {"format": FORMAT, "body": body, "sha256": _digest(body)}


def record_finished(record) -> bool:
    """Whether a verified record holds a finished run's state (``finished_state_record``)."""
    return record["body"].get("finished") is True


def record_interruption(record):
    """The record's interruption ({reason, entry_node}), or None for a state suspended on a person. Read after
    ``restore_suspended_state`` verified the record."""
    interruption = record["body"].get("interruption")
    return dict(interruption) if interruption is not None else None


def restore_suspended_state(record, *, system):
    """Verify integrity and compatibility before rebuilding any resources."""
    if not isinstance(record, dict) or record.get("format") != FORMAT:
        raise InteractionRefused("incompatible_state", "state", "unsupported suspended state format")
    try:
        intact = _digest(record["body"]) == record["sha256"]
    except (KeyError, TypeError, ValueError):
        intact = False
    if not intact:
        raise InteractionRefused("state_integrity", "state", "suspended state integrity check failed")
    body = record["body"]
    if body.get("configuration_fingerprint") != _fingerprint(system):
        raise InteractionRefused("configuration_mismatch", "system", "suspended state configuration differs")
    try:
        state = _decode(body["state"])
        interruption = body.get("interruption")
        finished = body.get("finished", False)
        if finished not in (False, True) or (finished and (interruption is not None
                                                            or execution_phase(state) == SUSPENDED
                                                            or state.get("generation_result") is None)):
            raise ValueError("record holds an inconsistent finished state")
        if interruption is None and not finished and execution_phase(state) != SUSPENDED:
            raise ValueError("record does not hold a suspended state")
        if interruption is not None and (execution_phase(state) == SUSPENDED
                                         or interruption.get("reason") not in INTERRUPTION_REASONS):
            raise ValueError("record holds an inconsistent interruption")
        request = state["request"]
        if hashlib.sha256(request.ontology.encode("utf-8")).hexdigest() != body["ontology_sha256"]:
            raise ValueError("ontology integrity check failed")
        _, _, graph = system._prepare(request)
        resources = {"ontology_graph": graph, "ontology_terms": ontology_entities(graph)}
        for key in body["ontology_resources"]:
            state[key] = resources[key]
        return state
    except (KeyError, TypeError, ValueError) as exc:
        raise InteractionRefused("incompatible_state", "state", str(exc)) from exc
