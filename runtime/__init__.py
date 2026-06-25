"""Unified runtime layer for the IR system.

Import EngineRuntime and RuntimeConfig from here.
RuntimeMode is a Literal type alias — import it when you need the type annotation.
"""

from runtime.engine_runtime import EngineRuntime, build_retriever, execute_query_search
from runtime.prf_mode import (
    PRFRuntimeState,
    refinement_config_for_runtime,
    resolve_prf_runtime_state,
)
from runtime.interactive_search import (
    IndexedSession,
    RefinementOptions,
    build_indexed_session,
    preview_refinement,
    refinement_config_for_search,
    run_interactive_search,
    runtime_config_from_index_settings,
)
from runtime.runtime_mode import RuntimeConfig, RuntimeMode

__all__ = [
    "EngineRuntime",
    "RuntimeConfig",
    "RuntimeMode",
    "IndexedSession",
    "RefinementOptions",
    "build_indexed_session",
    "build_retriever",
    "execute_query_search",
    "PRFRuntimeState",
    "refinement_config_for_runtime",
    "resolve_prf_runtime_state",
    "preview_refinement",
    "refinement_config_for_search",
    "run_interactive_search",
    "runtime_config_from_index_settings",
]
