"""TITAN's chat interface."""

import argparse
import asyncio
import signal
import time
from pathlib import Path

from langchain_core.messages import HumanMessage, ToolMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from prompt_toolkit import PromptSession
from prompt_toolkit.completion import WordCompleter
from prompt_toolkit.history import FileHistory
from prompt_toolkit.key_binding import KeyBindings

from titan.agent import ui
from titan.agent.config import HOME, load_settings
from titan.agent.core import build_agent
from titan.agent.sessions import SessionStore

HELP = """/new            start a new chat
/sessions       list saved chats for this project
/resume [id]    resume a chat (latest if no id)
/history        show this chat's messages
/model          show the current model
/help           show this help
/exit           quit
Alt+Enter (or Esc, then Enter) adds a new line."""

COMMANDS = ["/new", "/sessions", "/resume", "/history", "/model", "/help", "/exit"]


def prompt_session() -> PromptSession:
    keys = KeyBindings()

    @keys.add("escape", "enter")
    def new_line(event):
        event.current_buffer.insert_text("\n")

    return PromptSession(
        history=FileHistory(str(HOME / "history")),
        completer=WordCompleter(COMMANDS, sentence=True),
        key_bindings=keys,
    )


class Chat:
    def __init__(self, project: Path, store: SessionStore, saver, api_key: str, model: str):
        self.project = project
        self.store = store
        self.model = model
        self.agent = build_agent(project, saver, api_key, model)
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
            stream_mode=["messages", "updates"],
        )
        buffer = ""
        ui.thinking()

        try:
            async for mode, data in stream:
                if mode == "messages":
                    chunk, metadata = data
                    if metadata.get("langgraph_node") == "model" and str(chunk.text):
                        buffer += str(chunk.text)
                        ui.streaming(buffer)
                    continue

                for node, output in data.items():
                    messages = (output or {}).get("messages", [])
                    if node == "model":
                        buffer = ""
                        for message in messages:
                            if str(message.text):
                                ui.reply(str(message.text))
                            for call in getattr(message, "tool_calls", []):
                                ui.tool_line(call["name"], call["args"])
                    ui.thinking()
        finally:
            ui.stop()

    async def resume(self, session_id: str | None) -> None:
        if session_id is None:
            recent = self.store.recent(str(self.project), 1)
            session_id = recent[0][0] if recent else None

        if session_id is None or not self.store.exists(session_id, str(self.project)):
            ui.out("No such chat for this project. Try /sessions.", "yellow")
            return

        self.session_id = session_id
        ui.out(f"Resumed {session_id}.", "dim")
        await self.history(last=6)

    async def history(self, last: int | None = None) -> None:
        shown = [
            m for m in await self.messages()
            if m.type in ("human", "ai") and str(m.text)
        ]
        for message in shown[-last:] if last else shown:
            ui.out()
            if message.type == "human":
                ui.out(f"> {message.text}", "bold cyan")
            else:
                ui.reply(str(message.text))

    async def command(self, line: str) -> bool:
        """Handle a slash command. Returns False to quit."""
        name, _, argument = line.partition(" ")
        argument = argument.strip()

        if name in ("/exit", "/quit"):
            return False
        if name == "/new":
            self.session_id = self.store.new_id()
            ui.out("Started a new chat.", "dim")
        elif name == "/sessions":
            rows = self.store.recent(str(self.project))
            for session_id, title, _, updated in rows:
                when = time.strftime("%d %b %H:%M", time.localtime(updated))
                ui.out(f"{session_id}  {when}  {' '.join(title.split())}")
            if not rows:
                ui.out("No saved chats yet.")
        elif name == "/resume":
            await self.resume(argument or None)
        elif name == "/history":
            await self.history()
        elif name == "/model":
            ui.out(f"Current model: {self.model}")
        elif name == "/help":
            ui.out(HELP)
        else:
            ui.out("Unknown command. Type /help.", "yellow")

        return True


async def chat_loop(args: argparse.Namespace, api_key: str, model: str) -> None:
    project = Path(args.project).resolve(strict=True)

    HOME.mkdir(exist_ok=True)
    database = HOME / "titan.db"

    async with AsyncSqliteSaver.from_conn_string(str(database)) as saver:
        chat = Chat(project, SessionStore(database), saver, api_key, model)

        shown = project
        if project.is_relative_to(Path.home()):
            shown = Path("~") / project.relative_to(Path.home())
        ui.out(f"TITAN  {model.split('/')[-1]}  {shown}", "bold")
        ui.out("/help for commands", "dim")

        if args.resume is not None:
            await chat.resume(args.resume or None)

        session = prompt_session()

        while True:
            try:
                ui.out()
                line = (await session.prompt_async("> ")).strip()
            except (EOFError, KeyboardInterrupt):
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
                ui.error(exc)


def _interrupt(signum, frame):
    raise KeyboardInterrupt


def main() -> None:
    parser = argparse.ArgumentParser(prog="titan", description="Chat with TITAN.")
    parser.add_argument("--project", default=".", help="project folder (default: current)")
    parser.add_argument("--resume", nargs="?", const="", help="resume a chat by id, or the latest")
    parser.add_argument("--setup", action="store_true", help="enter a new API key")
    args = parser.parse_args()

    try:
        api_key, model = load_settings(setup=args.setup)
    except (KeyboardInterrupt, EOFError):
        raise SystemExit("\nSetup cancelled.")

    # Without this, asyncio swallows the first Ctrl+C while input() is waiting.
    signal.signal(signal.SIGINT, _interrupt)

    try:
        asyncio.run(chat_loop(args, api_key, model))
    except KeyboardInterrupt:
        pass
    finally:
        ui.stop()
    print("\nBye.")


if __name__ == "__main__":
    main()
