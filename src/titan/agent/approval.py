"""Ask the user before any tool changes a file."""

from pathlib import Path

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import ToolMessage

from titan.agent import ui

WRITE_TOOLS = frozenset({
    "write_file", "edit_file", "delete_file", "move_file", "create_directory",
})


class WriteApproval(AgentMiddleware):
    def __init__(self, project_root: Path):
        super().__init__()
        self.root = project_root.resolve()

    async def awrap_tool_call(self, request, handler):
        call = request.tool_call

        if call["name"] not in WRITE_TOOLS:
            return await handler(request)

        ui.show_change(call["name"], call["args"], self.root)

        try:
            answer = input("Allow this change? [y/N] ").strip().lower()
        except EOFError:
            answer = ""

        if answer in ("y", "yes"):
            return await handler(request)

        ui.out("  Rejected.", "yellow")
        return ToolMessage(
            "The user rejected this change. It was not made. Do not retry it unasked.",
            tool_call_id=call["id"],
            name=call["name"],
            status="error",
        )
