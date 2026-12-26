"""LangGraph StateGraph assembly and configurable checkpointer factory."""

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from titan.agent.llm import as_text_llm, build_chat_model, configure_langsmith
from titan.agent.prompts import SYSTEM_PROMPT
from titan.agent.nodes import (
    AgentRuntime,
    AgentRuntimeConfig,
    make_agent_node,
    make_approval_node,
    make_history_compaction_node,
    make_final_response_node,
    make_initialize_node,
    make_planner_node,
    make_project_analysis_node,
    make_tool_node,
    make_verification_node,
)
from titan.agent.routing import (
    route_after_agent,
    route_after_approval,
    route_after_verification,
)
from titan.agent.state import AgentState
from titan.sandbox.command_executor import ExecuteCommand
from titan.tools.registry import build_tools


@contextmanager
def open_sqlite_checkpointer(db_path: str | Path) -> Iterator[SqliteSaver]:
    """Open a local SQLite checkpointer suitable for development and interrupt/resume."""
    path = Path(db_path)
    if str(db_path) != ":memory:":
        path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False)
    try:
        saver = SqliteSaver(conn)
        saver.setup()
        yield saver
    finally:
        conn.close()


def build_agent_graph(
    project_root: str | Path,
    *,
    model: BaseChatModel | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
    config: AgentRuntimeConfig | None = None,
    executor: ExecuteCommand | None = None,
    enable_write: bool = True,
    enable_execution: bool = True,
    enable_git: bool = True,
    enable_research: bool = False,
    extra_tools: list[BaseTool] | None = None,
    system_prompt: str | None = None,
) -> CompiledStateGraph:
    """Assemble and compile TITAN's single-agent LangGraph workflow."""
    configure_langsmith()

    runtime_config = config or AgentRuntimeConfig()
    chat_model = model or build_chat_model()
    cmd_executor = executor or ExecuteCommand(project_root)

    registry_tools = build_tools(
        project_root,
        llm=as_text_llm(chat_model) if enable_research else None,
        enable_write=enable_write,
        enable_execution=enable_execution,
        enable_git=enable_git,
        enable_research=enable_research,
        executor=cmd_executor,
    )
    if not enable_research:
        registry_tools = [
            t for t in registry_tools if t.name not in ("research_topic", "retrieve_knowledge")
        ]
    registry_tools.extend(extra_tools or [])

    runtime = AgentRuntime(
        model=chat_model,
        tools=registry_tools,
        executor=cmd_executor,
        config=runtime_config,
        system_prompt=system_prompt or SYSTEM_PROMPT,
    )

    graph = StateGraph(AgentState)
    graph.add_node("compact_history", make_history_compaction_node(runtime))
    graph.add_node("initialize", make_initialize_node(runtime_config))
    graph.add_node("project_analysis", make_project_analysis_node(runtime_config))
    graph.add_node("planner", make_planner_node(runtime))
    graph.add_node("agent", make_agent_node(runtime))
    graph.add_node("tools", make_tool_node(runtime))
    graph.add_node("approval", make_approval_node())
    graph.add_node("verification", make_verification_node(runtime))
    graph.add_node("final", make_final_response_node(runtime))

    graph.add_edge(START, "compact_history")
    graph.add_edge("compact_history", "initialize")
    graph.add_edge("initialize", "project_analysis")
    graph.add_edge("project_analysis", "planner")
    graph.add_edge("planner", "agent")

    graph.add_conditional_edges(
        "agent",
        route_after_agent,
        {
            "tools": "tools",
            "approval": "approval",
            "verification": "verification",
            "agent": "agent",
            "final": "final",
        },
    )
    graph.add_edge("tools", "agent")
    graph.add_conditional_edges(
        "approval",
        route_after_approval,
        {
            "tools": "tools",
            "agent": "agent",
        },
    )
    graph.add_conditional_edges(
        "verification",
        route_after_verification,
        {
            "agent": "agent",
            "final": "final",
        },
    )
    graph.add_edge("final", END)

    return graph.compile(checkpointer=checkpointer)
