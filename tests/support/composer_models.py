"""Scripted Document Composer models for the mock-based tests.

``PlanComposer`` stands in for the composer's LLM. It reads the inventory and the composition guidance from the payload
it is sent, and replies with a plan:
- by default, the plan a model following the default guidance would propose (``default_plan``);
- otherwise, what each scripted reply gives: a plan, a function of (inventory, guidance), a raw string or an exception.

It establishes nothing about a real model's composition quality. It only drives the deterministic contract around it.
"""

from __future__ import annotations

import json
import re

from langchain_core.messages import AIMessage, HumanMessage

SH = "http://www.w3.org/ns/shacl#"
# The single-valued SHACL parameters (text2shacl.shacl.composition._SINGLE): two different values never merge.
SINGLE = {SH + x for x in ("severity", "deactivated", "closed", "ignoredProperties", "datatype", "in", "languageIn",
                           "maxCount", "maxExclusive", "maxInclusive", "maxLength", "minCount", "minExclusive",
                           "minInclusive", "minLength", "nodeKind", "pattern", "flags", "qualifiedMaxCount",
                           "qualifiedMinCount", "qualifiedValueShape", "qualifiedValueShapesDisjoint", "uniqueLang",
                           "path")}


def payload_of(messages) -> dict:
    """The composer's payload: the first human message (later ones are retries)."""
    return json.loads(next(m for m in messages if isinstance(m, HumanMessage)).content)


def local(value: str) -> str:
    text = value.strip("<>")
    text = re.split(r"[#/]", text)[-1] or "Thing"
    words = re.findall(r"[A-Za-z0-9]+", text)
    return "".join(w[0].upper() + w[1:] for w in words) or "Thing"


def _allocate(stem, used):
    name, n = stem, 1
    while name in used:
        n += 1
        name = f"{stem}{n}"
    used.add(name)
    return name


def _node_conflict(items) -> bool:
    """Whether consolidating these roots would give a single-valued node parameter two values, or a pattern other flags
    (text2shacl.shacl.composition: ``node_value_conflict``)."""
    values = {}
    for item in items:
        for component in item["node_components"]:
            values.setdefault(component["predicate"], set()).add(component["value"])
    pattern = {(tuple(sorted(c["value"] for c in i["node_components"] if c["predicate"] == SH + "pattern")),
                tuple(sorted(c["value"] for c in i["node_components"] if c["predicate"] == SH + "flags")))
               for i in items if any(c["predicate"] in (SH + "pattern", SH + "flags") for c in i["node_components"])}
    return any(len(v) > 1 for p, v in values.items() if p in SINGLE) or len(pattern) > 1


def default_plan(inventory, guidance=None, *, per_constraint=False, anonymous=False, merge_paths=True, comment=None, language=None,
                 sections=None):
    """The plan of a model following the default guidance: one NodeShape per compatible target and partition, named
    PropertyShapes merged by path where allowed, descriptive names, no internal ids. ``per_constraint``, ``anonymous``,
    ``merge_paths``, ``comment`` and ``sections`` are the variations the tests' user guidance asks for."""
    namespace = inventory["shape_namespace"]
    used = {iri[len(namespace):] for iri in inventory["reserved_iris"] if iri.startswith(namespace)}
    groups = []
    for item in inventory["constraints"]:
        targets = tuple(sorted((t["predicate"], t["value"]) for t in item["targets"]))
        group = None
        if not per_constraint and not item["consolidation_blockers"] and not item["fixed_iri"]:
            group = next((g for g in groups if g["targets"] == targets and g["partition"] == item["partition"]
                          and g["mergeable"] and not _node_conflict(g["items"] + [item])), None)
        if group is None:
            group = {"targets": targets, "partition": item["partition"], "items": [],
                     "mergeable": not item["consolidation_blockers"] and not item["fixed_iri"],
                     "fixed": item["fixed_iri"]}
            groups.append(group)
        group["items"].append(item)
    node_shapes = []
    for group in groups:
        stem = "".join(local(value) for _, value in group["targets"]) or "Untargeted"
        if per_constraint and group["items"][0]["property_shapes"]:
            stem += local(group["items"][0]["property_shapes"][0]["path"])
        # The default guidance (section 3): names describe what is validated, never the review state (partition);
        # shapes of different partitions sharing a target are told apart by the numeric suffix.
        name = group["fixed"] or _allocate(stem + "Shape", used)
        base = "".join(local(value) for _, value in group["targets"])
        entries = []
        for item in group["items"]:
            for prop in item["property_shapes"]:
                entry = None
                if merge_paths and prop["path_iri"] and not prop["merge_blockers"] and not prop["fixed_iri"]:
                    for other in entries:
                        if other["path_iri"] != prop["path_iri"] or not other["mergeable"]:
                            continue
                        values = {}
                        for component in other["components"] + prop["components"]:
                            values.setdefault(component["predicate"], set()).add(component["value"])
                        if all(len(v) == 1 for p, v in values.items() if p in SINGLE):
                            entry = other
                            break
                if entry is None:
                    entry = {"path_iri": prop["path_iri"], "components": [], "sources": [], "prop": prop,
                             "mergeable": not prop["merge_blockers"] and not prop["fixed_iri"]}
                    entries.append(entry)
                entry["sources"].append(prop["handle"])
                entry["components"] += prop["components"]
        property_shapes = []
        for entry in entries:
            prop = entry["prop"]
            if prop["fixed_iri"]:
                prop_name = prop["fixed_iri"]
            elif anonymous and prop["may_be_anonymous"]:
                prop_name = None
            else:
                prop_name = _allocate(base + local(prop["path"]) + "PropertyShape", used)
            annotations = ([{"predicate": "rdfs:comment", "value": comment(prop), "language": language}]
                           if comment else [])
            property_shapes.append({"name": prop_name, "sources": entry["sources"], "annotations": annotations})
        node_shapes.append({"name": name, "constraints": [i["key"] for i in group["items"]],
                            "property_shapes": property_shapes, "annotations": []})
    plan = {"node_shapes": node_shapes, "unapplied_instructions": []}
    if sections is not None:
        plan["sections"] = sections(node_shapes)
    return plan


class PlanComposer:
    """The composer's model, scripted. Each reply is a plan (dict), a function of (inventory, guidance) giving a plan,
    a raw string, or an exception. With no scripted reply left, it answers ``default_plan``."""

    def __init__(self, *replies, fallback=default_plan):
        self.replies, self.calls, self.fallback = list(replies), [], fallback

    def invoke(self, messages):
        self.calls.append(list(messages))
        sent = payload_of(messages)
        reply = self.replies.pop(0) if self.replies else self.fallback
        if isinstance(reply, Exception):
            raise reply
        if callable(reply):
            reply = reply(sent["inventory"], sent["composition_guidance"])
        return AIMessage(content=reply if isinstance(reply, str) else json.dumps(reply))

    def payloads(self):
        return [payload_of(call) for call in self.calls]
