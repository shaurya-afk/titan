"""TITAN's graph-backed terminal interface."""

import argparse
import asyncio
import signal
import time
from pathlib import Path
from uuid import uuid4

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command
from prompt_toolkit import PromptSession
from prompt_toolkit.completion import WordCompleter
from prompt_toolkit.history import FileHistory
from prompt_toolkit.key_binding import KeyBindings

from titan.agent import ui
from titan.agent.config import HOME, load_settings
from titan.agent.core import NVIDIA_BASE_URL, build_system_prompt, load_project_notes
from titan.agent.graph import build_agent_graph
from titan.agent.llm import as_text_llm, build_chat_model
from titan.agent.nodes import AgentRuntimeConfig
from titan.agent.sessions import SessionStore
from titan.agent.state import initial_state
from titan.tools.deep_research import build_research_tool
from titan.tools.web import build_web_tools

HELP = "/new starts a chat | /sessions lists chats | /resume [id] resumes | /history shows context | /model shows model | /help | /exit"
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
    def __init__(self, project: Path, store: SessionStore, saver, api_key: str, model_name: str):
        self.project = project
        self.store = store
        self.model_name = model_name
        self.session_id = store.new_id()
        self.chat_model = build_chat_model(
            model_name,
            api_key=api_key,
            base_url=NVIDIA_BASE_URL,
        )
        self.seen_urls: set[str] = set()

        def progress(message: str) -> None:
            ui.stop()
            ui.out(f"  {message}", "dim")
            ui.thinking()

        extra_tools = [
            *build_web_tools(self.seen_urls),
            build_research_tool(as_text_llm(self.chat_model), self.seen_urls, progress),
        ]
        self.agent = build_agent_graph(
            project,
            model=self.chat_model,
            checkpointer=saver,
            config=AgentRuntimeConfig(),
            enable_write=True,
            enable_execution=True,
            enable_git=True,
            enable_research=False,
            extra_tools=extra_tools,
            system_prompt=build_system_prompt(project),
        )

    @property
    def config(self) -> dict:
        return {"configurable": {"thread_id": self.session_id}, "recursion_limit": 80}

    async def messages(self) -> list:
        state = await self.agent.aget_state(self.config)
        return state.values.get("messages", [])

    async def history(self, last: int | None = None) -> None:
        state = await self.agent.aget_state(self.config)
        summary = state.values.get("conversation_summary", "")
        if summary:
            ui.out("Earlier conversation (compacted):", "bold dim")
            ui.out(summary)
        shown = [
            message for message in state.values.get("messages", [])
            if message.type in ("human", "ai") and str(message.text)
        ]
        for message in shown[-last:] if last else shown:
            ui.out()
            if message.type == "human":
                ui.out(f"> {message.text}", "bold cyan")
            else:
                ui.reply(str(message.text))

    def _ask_approval(self, interrupt_value: dict) -> dict[str, object]:
        request = interrupt_value.get("request") or next(
            iter(interrupt_value.get("requests") or [{}]), {}
        )
        ui.stop()
        ui.out("\nApproval required", "bold yellow")
        ui.out(f"Action: {request.get('tool_name', 'command')}", "yellow")
        if request.get("reason"):
            ui.out(f"Reason: {request['reason']}")
        if request.get("args_preview"):
            ui.out(f"Details: {request['args_preview']}")
        try:
            answer = input("Allow this action? [y/N] ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            answer = ""
        return {"approved": answer in ("y", "yes")}

    async def send(self, text: str) -> None:
        self.store.save(self.session_id, str(self.project), text, self.model_name)
        task_state = initial_state(uuid4().hex, text, str(self.project))
        ui.thinking()
        try:
            task_state["messages"] = [HumanMessage(content=text)]
            result = await self.agent.ainvoke(task_state, self.config)
            while result.get("__interrupt__"):
                interrupts = result["__interrupt__"]
                item = interrupts[0]
                decision = self._ask_approval(item.value or {})
                result = await self.agent.ainvoke(Command(resume=decision), self.config)

            ui.stop()
            report = str(result.get("final_response") or "Task ended without a final report.")
            ui.reply(report)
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

    async def command(self, line: str) -> bool:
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
            ui.out(f"Current model: {self.model_name}")
        elif name == "/help":
            ui.out(HELP)
        else:
            ui.out("Unknown command. Type /help.", "yellow")
        return True


async def chat_loop(args: argparse.Namespace, api_key: str, model: str) -> None:
    project = Path(args.project).resolve(strict=True)
    if not project.is_dir():
        raise SystemExit("The project path must be a directory.")

    HOME.mkdir(exist_ok=True)
    database = HOME / "titan.db"
    async with AsyncSqliteSaver.from_conn_string(str(database)) as saver:
        chat = Chat(project, SessionStore(database), saver, api_key, model)
        shown = project
        if project.is_relative_to(Path.home()):
            shown = Path("~") / project.relative_to(Path.home())
        ui.out(f"TITAN  {model.split('/')[-1]}  {shown}", "bold")
        ui.out("/help for commands", "dim")
        notes_name, _ = load_project_notes(project)
        if notes_name:
            ui.out(f"Loaded {notes_name}", "dim")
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
