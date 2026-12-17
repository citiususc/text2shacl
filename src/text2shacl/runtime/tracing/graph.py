"""The conceptual agent graph of a system, derived from its real workflow.

A system passes the topology of its compiled workflow (technical nodes and the
edges between them, as plain data) and the metadata of how each technical
node is represented (``NodeSpec``). The topology is never written by hand:
this module only collapses it.

Collapsing: every technical node maps to an agent; hidden nodes (START, END,
finalize, ...) are walked through; nodes of one agent become one; each
remaining transition between two different agents is a conceptual edge, with
the technical transitions it stands for; a transition both ways is a loop.
Nothing runtime enters the description, so its hash identifies the
architecture.
"""

from __future__ import annotations

from collections import deque
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

from text2shacl.runtime.tracing.schema import (
    GRAPH_SCHEMA_VERSION,
    AgentSpec,
    GraphDescription,
    NodeSpec,
)
from text2shacl.runtime.tracing.serialization import sha256_json

START, END = "__start__", "__end__"


def describe_graph(system_id: str, display_name: str, technical_nodes: Sequence[str],
                   technical_edges: Iterable[Tuple[str, str, bool]], node_specs: Mapping[str, NodeSpec],
                   agent_specs: Sequence[AgentSpec]) -> GraphDescription:
    """The conceptual graph of a workflow. Raises ValueError when a technical
    node has no NodeSpec, or a spec names an agent the system does not declare."""
    edges = sorted({(s, t, bool(c)) for s, t, c in technical_edges})
    nodes = [n for n in technical_nodes if n not in (START, END)]
    missing = [n for n in nodes if n not in node_specs]
    if missing:
        raise ValueError(f"technical nodes without a NodeSpec: {', '.join(missing)}")
    agents = {spec.agent_id: spec for spec in agent_specs}
    unknown = sorted({spec.agent_id for spec in node_specs.values() if spec.agent_id and spec.agent_id not in agents})
    if unknown:
        raise ValueError(f"node specs name undeclared agents: {', '.join(unknown)}")

    def visual(node):
        spec = node_specs.get(node)
        return spec is not None and spec.visual and spec.agent_id is not None

    successors: Dict[str, List[Tuple[str, bool]]] = {}
    for source, target, conditional in edges:
        successors.setdefault(source, []).append((target, conditional))

    def reach(node) -> Dict[str, Tuple[bool, List[str]]]:
        """The visual nodes reached from ``node`` through hidden ones: target ->
        (conditional anywhere on the way, the technical path's first hop)."""
        found, seen = {}, {node}
        queue = deque((target, conditional) for target, conditional in successors.get(node, ()))
        while queue:
            current, conditional = queue.popleft()
            if current in seen:
                continue
            seen.add(current)
            if visual(current):
                found.setdefault(current, conditional)
                continue
            for target, more in successors.get(current, ()):
                queue.append((target, conditional or more))
        return found

    conceptual: Dict[Tuple[str, str], dict] = {}
    for node in [START, *nodes]:
        if node != START and not visual(node):
            continue
        for target, conditional in reach(node).items():
            if node == START:
                continue
            source_agent, target_agent = node_specs[node].agent_id, node_specs[target].agent_id
            if source_agent == target_agent:
                continue  # one agent visiting itself again is a trace matter, not an edge
            edge = conceptual.setdefault((source_agent, target_agent), {"conditional": False, "technical": set()})
            edge["conditional"] = edge["conditional"] or conditional
            edge["technical"].add((node, target))
    pairs = set(conceptual)
    order = {spec.agent_id: n for n, spec in enumerate(agent_specs)}
    used = [spec for spec in agent_specs if any(s.agent_id == spec.agent_id for s in node_specs.values())]
    exits = sorted({node_specs[n].agent_id for n in nodes if visual(n) and _ends(n, successors, visual)},
                   key=order.get)
    return {
        "graph_schema_version": GRAPH_SCHEMA_VERSION,
        "system_id": system_id,
        "display_name": display_name,
        "agents": [{
            "agent_id": spec.agent_id, "display_name": spec.display_name, "agent_type": spec.agent_type.value,
            "implementation": spec.implementation,
            "actions": list(dict.fromkeys(action for n in nodes if node_specs[n].agent_id == spec.agent_id
                                          for action in (node_specs[n].action,
                                                         *(a for a, _ in node_specs[n].variants)))),
            "technical_nodes": [n for n in nodes if node_specs[n].agent_id == spec.agent_id],
        } for spec in used],
        "edges": [{"source": s, "target": t, "conditional": conceptual[(s, t)]["conditional"],
                   "loop": (t, s) in pairs, "technical_edges": [list(e) for e in sorted(conceptual[(s, t)]["technical"])]}
                  for s, t in sorted(conceptual, key=lambda pair: (order[pair[0]], order[pair[1]]))],
        "entry_agents": sorted({node_specs[n].agent_id for n in reach(START)}, key=order.get),
        "exit_agents": exits,
        "technical": {
            "start": START, "end": END,
            "nodes": [{"id": n, "agent_id": node_specs[n].agent_id, "action": node_specs[n].action,
                       "execution_kind": node_specs[n].execution_kind.value, "visual": visual(n),
                       **({"variants": [{"action": a, "execution_kind": k.value} for a, k in node_specs[n].variants]}
                          if node_specs[n].variants else {})} for n in nodes],
            "edges": [{"source": s, "target": t, "conditional": c} for s, t, c in edges],
        },
    }


def _ends(node, successors, visual) -> bool:
    """Whether ``node`` can end the run without another visual node."""
    seen, queue = {node}, deque(t for t, _ in successors.get(node, ()))
    while queue:
        current = queue.popleft()
        if current == END:
            return True
        if current in seen or visual(current):
            continue
        seen.add(current)
        queue.extend(t for t, _ in successors.get(current, ()))
    return False


def graph_sha256(description: GraphDescription) -> str:
    """SHA-256 of the canonical JSON of a description (no runtime data in it)."""
    return sha256_json(description)
