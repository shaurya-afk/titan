"""Read-only git tools executed strictly inside the Bubblewrap sandbox."""

from pathlib import Path

from langchain_core.tools import BaseTool, ToolException, tool

from titan.sandbox.bwrap import SandboxError
from titan.sandbox.command_executor import ExecuteCommand
from titan.tools.execution.tools import format_command_result


def _validate_relative_path(path: str) -> str:
    cleaned = path.strip()
    if not cleaned:
        return ""
    if cleaned.startswith("/") or ".." in Path(cleaned).parts:
        raise ToolException(f"Invalid relative path: {path}")
    return cleaned


def build_git_tools(
    project_root: str | Path,
    executor: ExecuteCommand | None = None,
    timeout: int = 60,
    max_output_chars: int = 20_000,
) -> list[BaseTool]:
    """Build read-only git inspection tools backed by ExecuteCommand."""
    runner = executor or ExecuteCommand(
        project_root=project_root,
        timeout=timeout,
        max_output_chars=max_output_chars,
    )

    @tool
    def git_status() -> str:
        """Show short git status for the active project workspace."""
        command = ["git", "status", "--short"]
        try:
            result = runner.execute(command)
        except SandboxError as exc:
            raise ToolException(f"Sandbox error: {exc}") from exc
        return format_command_result(command, result)

    @tool
    def git_diff(path: str = "", staged: bool = False) -> str:
        """Show git diff for the active project workspace (optionally one path or staged changes)."""
        rel = _validate_relative_path(path)
        command = ["git", "diff"]
        if staged:
            command.append("--staged")
        if rel:
            command.extend(["--", rel])
        try:
            result = runner.execute(command)
        except SandboxError as exc:
            raise ToolException(f"Sandbox error: {exc}") from exc
        return format_command_result(command, result)

    git_status.handle_tool_error = True
    git_diff.handle_tool_error = True
    return [git_status, git_diff]
