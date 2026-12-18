"""Structured, persistent, versioned traces of multi-agent runs.

Shared by every system and independent of LangGraph: a system describes its
own workflow (``describe_execution_graph``) and reports its steps to a
``TraceRecorder``; this package turns them into a conceptual agent graph, a
step-by-step trace and, when tracing is on, a run directory. Observability
only: nothing here changes what a system generates.
"""

from text2shacl.runtime.tracing.graph import describe_graph, graph_sha256
from text2shacl.runtime.tracing.recorder import (
    BatchTraceSession,
    RecordingModel,
    TraceRecorder,
    ontology_input,
)
from text2shacl.runtime.tracing.schema import (
    GRAPH_SCHEMA_VERSION,
    TRACE_SCHEMA_VERSION,
    AgentSpec,
    AgentType,
    ExecutionKind,
    NodeSpec,
    TraceConfig,
    TraceLevel,
)

__all__ = ["AgentSpec", "AgentType", "BatchTraceSession", "ExecutionKind", "GRAPH_SCHEMA_VERSION", "NodeSpec",
           "RecordingModel", "TRACE_SCHEMA_VERSION", "TraceConfig", "TraceLevel", "TraceRecorder", "describe_graph",
           "graph_sha256", "ontology_input"]
