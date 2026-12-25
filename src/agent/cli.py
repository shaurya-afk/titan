"""TITAN's chat interface."""

import argparse
import asyncio
import os
import signal
import time
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, ToolMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from agent.core import build_agent
from agent.sessions import SessionStore

HOME = Path.home() / ".titan"
ENV_FILE = Path(__file__).resolve().parents[2] / ".env"  # TITAN's own .env

HELP = """/new            start a new chat
/sessions       list saved chats for this project
/resume [id]    resume a chat (latest if no id)
/history        show this chat's messages
/model          show the current model
/help           show this help
/exit           quit"""


class Chat:
    def __init__(self, project: Path, store: SessionStore, saver):
        self.project = project
        self.store = store
        self.model = os.environ["NVIDIA_MODEL"]
        self.agent = build_agent(project, saver)
        self.session_id = store.new_id()

    @property
    def config(self) -> dict:
        return {"configurable": {"thread_id": self.session_id}, "recursion_limit": 50}

    async def messages(self) -> list:
        state = await self.agent.aget_state(self.config)
        return state.values.get("messages", [])

    async def repair(self) -> None:
        """An interrupted turn can leave tool calls with no result, which APIs reject."""
        messages = await self.messages()
        answered = {m.tool_call_id for m in messages if isinstance(m, ToolMessage)}
        missing = [
            ToolMessage("Interrupted before completion.", tool_call_id=call["id"])
            for m in messages
            for call in getattr(m, "tool_calls", [])
            if call["id"] not in answered
        ]
        if missing:
            await self.agent.aupdate_state(self.config, {"messages": missing}, as_node="tools")

    async def send(self, text: str) -> None:
        await self.repair()
        self.store.save(self.session_id, str(self.project), text, self.model)

        stream = self.agent.astream(
            {"messages": [HumanMessage(text)]},
            self.config,
            stream_mode="updates",
        )

        async for update in stream:
            for node_output in update.values():
                for message in (node_output or {}).get("messages", []):
                    if message.type != "ai":
                        continue
                    if str(message.text):
                        print(f"\ntitan> {message.text}")
                    for call in message.tool_calls:
                        print(f"  [tool] {call['name']} {call['args']}")

    async def resume(self, session_id: str | None) -> None:
        if session_id is None:
            recent = self.store.recent(str(self.project), 1)
            session_id = recent[0][0] if recent else None

        if session_id is None or not self.store.exists(session_id, str(self.project)):
            print("No such chat for this project. Try /sessions.")
            return

        self.session_id = session_id
        print(f"Resumed {session_id}.")
        await self.history(last=6)

    async def history(self, last: int | None = None) -> None:
        shown = [
            m for m in await self.messages()
            if m.type in ("human", "ai") and str(m.text)
        ]
        for message in shown[-last:] if last else shown:
            speaker = "you" if message.type == "human" else "titan"
            print(f"\n{speaker}> {message.text}")

    async def command(self, line: str) -> bool:
        """Handle a slash command. Returns False to quit."""
        name, _, argument = line.partition(" ")
        argument = argument.strip()

        if name in ("/exit", "/quit"):
            return False
        if name == "/new":
            self.session_id = self.store.new_id()
            print("Started a new chat.")
        elif name == "/sessions":
            rows = self.store.recent(str(self.project))
            for session_id, title, model, updated in rows:
                when = time.strftime("%d %b %H:%M", time.localtime(updated))
                print(f"{session_id}  {when}  [{model}]  {title}")
            if not rows:
                print("No saved chats yet.")
        elif name == "/resume":
            await self.resume(argument or None)
        elif name == "/history":
            await self.history()
        elif name == "/model":
            print(f"Current model: {self.model}")
        elif name == "/help":
            print(HELP)
        else:
            print("Unknown command. Type /help.")

        return True


async def chat_loop(args: argparse.Namespace) -> None:
    project = Path(args.project).resolve(strict=True)

    for name in ("NVIDIA_MODEL", "NVIDIA_API_KEY"):
        if not os.getenv(name):
            raise SystemExit(f"{name} is missing from {ENV_FILE}")

    HOME.mkdir(exist_ok=True)
    database = HOME / "titan.db"

    async with AsyncSqliteSaver.from_conn_string(str(database)) as saver:
        chat = Chat(project, SessionStore(database), saver)
        print(f"TITAN | model: {chat.model} | project: {project}")
        print("Type /help for commands.")

        if args.resume is not None:
            await chat.resume(args.resume or None)

        while True:
            try:
                line = input(f"\n[{chat.model} | {chat.session_id}] you> ").strip()
            except EOFError:
                break

            if not line:
                continue

            try:
                if line.startswith("/"):
                    if not await chat.command(line):
                        break
                else:
                    await chat.send(line)
            except Exception as exc:
                print(f"Error: {type(exc).__name__}: {exc}")


def _interrupt(signum, frame):
    raise KeyboardInterrupt


def main() -> None:
    parser = argparse.ArgumentParser(prog="titan", description="Chat with TITAN.")
    parser.add_argument("--project", default=".", help="project folder (default: current)")
    parser.add_argument("--resume", nargs="?", const="", help="resume a chat by id, or the latest")
    args = parser.parse_args()

    load_dotenv(ENV_FILE)

    # Without this, asyncio swallows the first Ctrl+C while input() is waiting.
    signal.signal(signal.SIGINT, _interrupt)

    try:
        asyncio.run(chat_loop(args))
    except KeyboardInterrupt:
        print("\nBye.")


if __name__ == "__main__":
    main()
