"""The tracing vocabulary: levels, configuration, node metadata and the JSON shapes.

Operational configuration only: nothing here changes what a system generates.
Plain Python (no LangGraph): a system describes its own topology and passes it
in as neutral data.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple, TypedDict

TRACE_SCHEMA_VERSION = "1.1"  # 1.1: attempts[].accepted is the attempt's own disposition
GRAPH_SCHEMA_VERSION = "1.0"


class TraceLevel(str, Enum):
    """OFF < SUMMARY < FULL; each level contains everything of the one below."""

    OFF = "OFF"
    SUMMARY = "SUMMARY"
    FULL = "FULL"


class AgentType(str, Enum):
    LLM = "LLM"
    HYBRID = "HYBRID"
    DETERMINISTIC = "DETERMINISTIC"


class ExecutionKind(str, Enum):
    AGENT_CALL = "AGENT_CALL"                                   # an agent on one constraint (or one rule)
    GLOBAL_AGENT_CALL = "GLOBAL_AGENT_CALL"                     # an agent on the whole requirement
    CONTEXT_EXPANSION = "CONTEXT_EXPANSION"                     # more verified context for one constraint
    DETERMINISTIC_REEVALUATION = "DETERMINISTIC_REEVALUATION"   # an agent's decision re-made by code, no model
    SYSTEM = "SYSTEM"                                           # the orchestrator itself (configuration, errors)


_LEVELS = (TraceLevel.OFF, TraceLevel.SUMMARY, TraceLevel.FULL)


@dataclass(frozen=True)
class TraceConfig:
    """Where and how much of a run is recorded. OFF (the default) writes nothing.

    ``run_directory``, ``graph_ref``, ``input_refs``, ``batch_id`` and ``rule_id``
    are set by a batch for each of its rules (``BatchTraceSession.rule_config``):
    the rule's trace goes into the batch's directory and points at the batch's
    single graph snapshot instead of writing its own."""

    level: TraceLevel = TraceLevel.OFF
    output_dir: str = "runs"
    capture_model_io: bool = False
    run_directory: Optional[str] = None
    graph_ref: Optional[str] = None
    input_refs: Dict[str, str] = field(default_factory=dict)
    batch_id: Optional[str] = None
    rule_id: Optional[str] = None
    # "classic": one <timestamp>__trace.json (and model_io/*.json); "run": a
    # run directory's trace/ — events.jsonl (one record per line: the run,
    # each step, each artifact, the end) and model_io.jsonl.
    layout: str = "classic"

    def __post_init__(self):
        try:
            object.__setattr__(self, "level", TraceLevel(self.level))
        except ValueError:
            raise ValueError(f"trace level must be one of {', '.join(level.value for level in _LEVELS)}")
        if not isinstance(self.capture_model_io, bool):
            raise ValueError("capture_model_io must be a boolean")
        if not isinstance(self.output_dir, str) or not self.output_dir:
            raise ValueError("output_dir must be a non-empty path")
        if self.layout not in ("classic", "run"):
            raise ValueError("layout must be classic or run")

    @property
    def enabled(self) -> bool:
        return self.level is not TraceLevel.OFF

    @property
    def full(self) -> bool:
        return self.level is TraceLevel.FULL

    @property
    def model_io(self) -> bool:
        return self.full and self.capture_model_io

    def describe(self) -> Dict[str, Any]:
        return {"level": self.level.value, "capture_model_io": self.capture_model_io}


@dataclass(frozen=True)
class AgentSpec:
    """A conceptual agent as the graph shows it."""

    agent_id: str
    display_name: str
    agent_type: AgentType
    implementation: str


@dataclass(frozen=True)
class NodeSpec:
    """How one technical workflow node is represented: which agent it runs and
    in which role. Topology never lives here — only in the workflow itself."""

    agent_id: Optional[str]
    action: str
    execution_kind: ExecutionKind
    visual: bool = True
    # Other (action, execution kind) pairs one step of this node may record,
    # when that step does something else than the node's default: the trace
    # says what really ran (a model call is never filed under a no-model kind).
    variants: Tuple[Tuple[str, ExecutionKind], ...] = ()


# -- JSON shapes (documentation of what the modules produce) --------------------------------------------

class GraphAgent(TypedDict):
    agent_id: str
    display_name: str
    agent_type: str
    implementation: str
    actions: List[str]
    technical_nodes: List[str]


class GraphEdge(TypedDict):
    source: str
    target: str
    conditional: bool
    # Both directions exist: a loop the trace may go round several times.
    loop: bool
    # The workflow transitions this conceptual edge stands for.
    technical_edges: List[List[str]]


class GraphDescription(TypedDict):
    graph_schema_version: str
    system_id: str
    display_name: str
    agents: List[GraphAgent]
    edges: List[GraphEdge]
    entry_agents: List[str]
    exit_agents: List[str]
    technical: Dict[str, Any]


class TraceError(TypedDict):
    type: str
    message: Optional[str]
    # CONSTRAINT: one constraint stopped; RUN: the run stopped.
    scope: str


class TraceStep(TypedDict, total=False):
    # SUMMARY
    step_id: str
    seq: int
    run_id: str
    technical_node: str
    agent_id: Optional[str]
    action: str
    execution_kind: str
    llm_used: Optional[bool]
    llm_calls: Optional[int]
    stage: Optional[str]
    constraint_id: Optional[str]
    constraint_ids: List[str]
    round: Optional[int]
    parent_step_ids: List[str]
    outcome: str
    error: Optional[TraceError]
    duration_ms: Optional[float]
    # The recovery attempt the step is (a correction, a route fallback), or None:
    # {index, max_retries, mechanism, reason_code}.
    recovery: Optional[Dict[str, Any]]
    # FULL
    input: Any
    output: Any
    decision: Optional[Dict[str, Any]]
    attempts: List[Dict[str, Any]]
    model: Optional[Dict[str, Any]]
    references: Dict[str, Any]
    artifacts: List[Dict[str, Any]]


SUMMARY_FIELDS = ("step_id", "seq", "run_id", "technical_node", "agent_id", "action", "execution_kind", "llm_used",
                  "llm_calls", "stage", "constraint_id", "constraint_ids", "round", "parent_step_ids", "outcome",
                  "error", "duration_ms", "recovery")
FULL_FIELDS = SUMMARY_FIELDS + ("input", "output", "decision", "attempts", "model", "references", "artifacts")
