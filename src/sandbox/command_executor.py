"""Sandbox-backed command executor with timeout and output bounds."""

from pathlib import Path
from typing import Any

from sandbox.bwrap import BubblewrapSandbox, SandboxError


def _truncate_output(text: str, max_chars: int) -> str:
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n[output truncated]"


class ExecuteCommand:
    """Runs commands inside Bubblewrap with bounded output and timeout."""

    def __init__(
        self,
        project_root: str | Path,
        timeout: int = 120,
        max_output_chars: int = 20_000,
    ) -> None:
        self.sandbox = BubblewrapSandbox(project_root)
        self.timeout = timeout
        self.max_output_chars = max_output_chars

    def execute(
        self,
        command: list[str],
        timeout: int | None = None,
    ) -> dict[str, Any]:
        """Execute a command list inside Bubblewrap without a shell."""
        if not isinstance(command, list) or not command or not all(
            isinstance(part, str) for part in command
        ):
            raise SandboxError("Command must be a non-empty list of strings.")

        effective_timeout = self.timeout if timeout is None else timeout
        result = self.sandbox.run(command, timeout=effective_timeout)

        return {
            "exit_code": result.returncode,
            "stdout": _truncate_output(result.stdout, self.max_output_chars),
            "stderr": _truncate_output(result.stderr, self.max_output_chars),
        }
