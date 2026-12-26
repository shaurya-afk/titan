"""Cross-platform smoke checks for Titan's command executor."""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from titan.sandbox.bwrap import SandboxError
from titan.sandbox.command_executor import ExecuteCommand


def main() -> None:
    with TemporaryDirectory() as temp_dir:
        project = Path(temp_dir)
        try:
            executor = ExecuteCommand(project, max_output_chars=200)
        except SandboxError as exc:
            if sys.platform.startswith("linux"):
                raise
            print(f"Command executor unavailable on this platform: {exc}")
            return

        if sys.platform == "win32":
            commands = [
                [sys.executable, "--version"],
                [sys.executable, "-c", "import os; print(os.getcwd())"],
                [sys.executable, "-c", "print('x' * 500)"],
            ]
            assert executor.requires_approval is True
            expected_cwd = str(project.resolve())
        else:
            commands = [
                ["python3", "--version"],
                ["pwd"],
                ["python3", "-c", "print('x' * 500)"],
            ]
            assert executor.requires_approval is False
            expected_cwd = "/workspace"

        results = [executor.execute(command) for command in commands]
        for command, result in zip(commands, results, strict=True):
            print(f"$ {' '.join(command)}")
            print(result["stdout"])
            assert result["exit_code"] == 0, result["stderr"]
        assert results[1]["stdout"].strip() == expected_cwd
        assert "[output truncated]" in results[2]["stdout"]


if __name__ == "__main__":
    main()
