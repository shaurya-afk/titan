"""LangChain tool wrapper for Bubblewrap-backed command execution."""

from pathlib import Path

from langchain_core.tools import BaseTool, ToolException, tool

from titan.sandbox.bwrap import SandboxError
from titan.sandbox.command_executor import ExecuteCommand


def format_command_result(command: list[str], result: dict[str, object]) -> str:
    """Render an ExecuteCommand dictionary concisely for the LLM."""
    parts = [
        f"Command: {' '.join(command)}",
        f"Exit code: {result.get('exit_code')}",
    ]
    stdout = str(result.get("stdout") or "").strip()
    stderr = str(result.get("stderr") or "").strip()
    if stdout:
        parts.append(f"Stdout:\n{stdout}")
    if stderr:
        parts.append(f"Stderr:\n{stderr}")
    return "\n".join(parts)


def build_execution_tools(
    project_root: str | Path,
    executor: ExecuteCommand | None = None,
    timeout: int = 120,
    max_output_chars: int = 20_000,
) -> list[BaseTool]:
    """Build sandbox-backed command execution tools bound to project_root."""
    runner = executor or ExecuteCommand(
        project_root=project_root,
        timeout=timeout,
        max_output_chars=max_output_chars,
    )

    @tool
    def execute_command(command: list[str]) -> str:
        """Execute a command inside the Bubblewrap sandbox (no shell, no network).
        Pass the program and each argument as separate list items, e.g. ['python3', '-m', 'py_compile', 'app.py']."""
        if not command or not all(isinstance(part, str) and part != "" for part in command):
            raise ToolException("Command must be a non-empty list of non-empty strings.")
        try:
            result = runner.execute(command)
        except SandboxError as exc:
            raise ToolException(f"Sandbox error: {exc}") from exc
        return format_command_result(command, result)

    execute_command.handle_tool_error = True
    return [execute_command]
