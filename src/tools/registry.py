"""One place where the harness collects every tool it gives the LLM."""

from pathlib import Path

from langchain_core.tools import BaseTool

from sandbox.command_executor import ExecuteCommand
from tools.execution import build_execution_tools
from tools.filesystem import build_filesystem_tools
from tools.filesystem.summarizer import LLM
from tools.git import build_git_tools
from tools.research import ResearchConfig, build_research_tools


def build_tools(
    project_root: str | Path,
    llm: LLM | None = None,
    research_config: ResearchConfig | None = None,
    *,
    enable_write: bool = True,
    enable_execution: bool = True,
    enable_git: bool = True,
    executor: ExecuteCommand | None = None,
) -> list[BaseTool]:
    """Collect registered tools bound to project_root."""
    tools: list[BaseTool] = [
        *build_filesystem_tools(project_root, llm=llm, enable_write=enable_write),
        *build_research_tools(project_root, llm=llm, config=research_config),
    ]
    if enable_execution:
        tools.extend(build_execution_tools(project_root, executor=executor))
    if enable_git:
        tools.extend(build_git_tools(project_root, executor=executor))
    return tools
