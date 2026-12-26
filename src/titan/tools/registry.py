"""One place where the harness collects every tool it gives the LLM."""

from pathlib import Path
from typing import TYPE_CHECKING

from langchain_core.tools import BaseTool

from titan.sandbox.command_executor import ExecuteCommand
from titan.tools.execution import build_execution_tools
from titan.tools.filesystem import build_filesystem_tools
from titan.tools.filesystem.summarizer import LLM
from titan.tools.git import build_git_tools

if TYPE_CHECKING:
    from titan.tools.research import ResearchConfig


def build_tools(
    project_root: str | Path,
    llm: LLM | None = None,
    research_config: "ResearchConfig | None" = None,
    *,
    enable_write: bool = False,
    enable_execution: bool = False,
    enable_git: bool = False,
    enable_research: bool = False,
    executor: ExecuteCommand | None = None,
) -> list[BaseTool]:
    """Collect registered tools bound to project_root."""
    tools: list[BaseTool] = [
        *build_filesystem_tools(project_root, llm=llm, enable_write=enable_write),
    ]
    if enable_research:
        # Optional extra: imported only when asked for.
        from titan.tools.research import build_research_tools

        tools.extend(build_research_tools(project_root, llm=llm, config=research_config))
    if enable_execution:
        tools.extend(build_execution_tools(project_root, executor=executor))
    if enable_git:
        tools.extend(build_git_tools(project_root, executor=executor))
    return tools
