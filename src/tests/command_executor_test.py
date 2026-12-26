from pathlib import Path

from titan.sandbox.command_executor import ExecuteCommand

PROJECT_ROOT = Path(__file__).resolve().parents[2]

executor = ExecuteCommand(str(PROJECT_ROOT))

commands = [
    ["python3", "--version"],
    ["ls"],
    ["pwd"],
]

for command in commands:
    result = executor.execute(command)

    print(f"$ {' '.join(command)}")
    print(result["stdout"])

    assert result["exit_code"] == 0, result["stderr"]