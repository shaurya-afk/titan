"""Cross-platform command runner with timeouts and bounded output."""

import subprocess
import sys
from pathlib import Path
from typing import Any

from titan.sandbox.bwrap import BubblewrapSandbox, SandboxError


def _truncate_output(text: str, max_chars: int) -> str:
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n[output truncated]"


class ExecuteCommand:
    """Run project commands in Bubblewrap on Linux or natively on Windows."""

    def __init__(
        self,
        project_root: str | Path,
        timeout: int = 120,
        max_output_chars: int = 20_000,
    ) -> None:
        self.project_root = Path(project_root).resolve(strict=True)
        if not self.project_root.is_dir():
            raise SandboxError("Project root must be a directory.")
        self.sandbox = BubblewrapSandbox(self.project_root) if sys.platform.startswith("linux") else None
        if not (sys.platform.startswith("linux") or sys.platform == "win32"):
            raise SandboxError("Command execution is supported on Linux and Windows only.")
        self.timeout = timeout
        self.max_output_chars = max_output_chars

    @property
    def requires_approval(self) -> bool:
        """Windows execution is native, so every command must be approved first."""
        return sys.platform == "win32"

    def execute(
        self,
        command: list[str],
        timeout: int | None = None,
    ) -> dict[str, Any]:
        """Execute a command list without a shell, bounded by timeout and output limits."""
        if not isinstance(command, list) or not command or not all(
            isinstance(part, str) for part in command
        ):
            raise SandboxError("Command must be a non-empty list of strings.")

        effective_timeout = self.timeout if timeout is None else timeout
        if self.sandbox is not None:
            result = self.sandbox.run(command, timeout=effective_timeout)
        else:
            try:
                result = subprocess.run(
                    command,
                    cwd=self.project_root,
                    text=True,
                    capture_output=True,
                    timeout=effective_timeout,
                    check=False,
                    shell=False,
                )
            except subprocess.TimeoutExpired as exc:
                raise SandboxError(
                    f"Command exceeded the {effective_timeout}-second timeout."
                ) from exc
            except OSError as exc:
                raise SandboxError(f"Could not start command: {exc}") from exc

        return {
            "exit_code": result.returncode,
            "stdout": _truncate_output(result.stdout, self.max_output_chars),
            "stderr": _truncate_output(result.stderr, self.max_output_chars),
        }
