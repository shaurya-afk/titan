"""Unit and integration tests for TITAN's LangGraph agent architecture."""

import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from titan.agent.graph import build_agent_graph, open_sqlite_checkpointer
from titan.agent.nodes import (
    AgentRuntime,
    AgentRuntimeConfig,
    _select_bounded_messages,
    make_final_response_node,
    make_history_compaction_node,
    make_initialize_node,
    make_planner_node,
    make_project_analysis_node,
    make_verification_node,
)
from titan.agent.policy import (
    classify_command_approval,
    classify_tool_calls,
    classify_write_approval,
)
from titan.agent.routing import (
    route_after_agent,
    route_after_approval,
    route_after_verification,
)
from titan.agent.schemas import ExecutionPlan, PlanStep
from titan.agent.state import initial_state
from titan.tools.registry import build_tools


class FakeExecutor:
    """Deterministic sandbox executor substitute for offline unit tests."""

    def __init__(self, responses: dict[tuple[str, ...], dict[str, Any]] | None = None) -> None:
        self.responses = responses or {}
        self.commands_run: list[list[str]] = []
        self.requires_approval = False

    def execute(self, command: list[str], timeout: int | None = None) -> dict[str, Any]:
        self.commands_run.append(list(command))
        key = tuple(command)
        if key in self.responses:
            return dict(self.responses[key])
        if command[:2] == ["git", "status"]:
            return {"exit_code": 0, "stdout": "M app.py\n", "stderr": ""}
        if command[:2] == ["git", "diff"]:
            return {"exit_code": 0, "stdout": " app.py | 2 +-\n", "stderr": ""}
        if command[:3] == ["python3", "-m", "py_compile"]:
            return {"exit_code": 0, "stdout": "", "stderr": ""}
        return {"exit_code": 0, "stdout": "ok\n", "stderr": ""}


class FakeStructuredModel:
    """Mock returned by FakeChatModel.with_structured_output()."""

    def __init__(self, result: Any) -> None:
        self._result = result

    async def ainvoke(self, _messages: Any) -> Any:
        if isinstance(self._result, Exception):
            raise self._result
        return self._result


class FakeChatModel:
    """Scripted async chat model supporting bind_tools and with_structured_output."""

    def __init__(
        self,
        responses: list[AIMessage],
        structured_plan: Any = None,
    ) -> None:
        self._responses = list(responses)
        self._structured_plan = structured_plan
        self.bound_tool_names: list[str] = []
        self.calls: list[Any] = []

    def bind_tools(self, tools: list[Any]) -> "FakeChatModel":
        self.bound_tool_names = [t.name for t in tools]
        return self

    def with_structured_output(self, _schema: Any) -> FakeStructuredModel:
        if self._structured_plan is None:
            return FakeStructuredModel(RuntimeError("Structured output disabled"))
        return FakeStructuredModel(self._structured_plan)

    async def ainvoke(self, messages: Any) -> AIMessage:
        self.calls.append(messages)
        if not self._responses:
            raise AssertionError("FakeChatModel ran out of scripted responses.")
        return self._responses.pop(0)


def test_state_initialization() -> None:
    with TemporaryDirectory() as temp_dir:
        init_node = make_initialize_node(AgentRuntimeConfig(max_retries=3, max_turns=12))

        state = initial_state(
            task_id="task-1",
            user_request="Add greet function",
            project_root=temp_dir,
            max_retries=3,
            max_turns=12,
        )
        assert state["task_id"] == "task-1"
        assert state["status"] == "initializing"
        assert state["plan"] == []
        assert state["messages"] == []
        assert state["approval_status"] == "none"

        out = init_node(state)
        assert out["status"] == "analyzing"
        assert Path(out["project_root"]) == Path(temp_dir).resolve()
        assert len(out["messages"]) == 1
        assert isinstance(out["messages"][0], HumanMessage)

        bad_root = initial_state("t2", "Do work", str(Path(temp_dir) / "does-not-exist"))
        assert init_node(bad_root)["status"] == "failed"

        empty_req = initial_state("t3", "   ", temp_dir)
        assert init_node(empty_req)["status"] == "failed"


def test_project_analysis() -> None:
    with TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        (root / "pyproject.toml").write_text('[project]\ndependencies = ["langgraph", "pydantic"]\n')
        (root / "main.py").write_text("print('hi')\n")
        (root / ".env").write_text("SECRET=must-not-appear\n")

        node = make_project_analysis_node(AgentRuntimeConfig())
        state = initial_state("t-analyze", "Inspect", str(root))
        state["status"] = "analyzing"

        out = node(state)
        assert out["status"] == "planning"
        assert "main.py" in out["project_map"]
        assert ".env" not in out["project_map"]
        assert "Python" in out["project_info"]["languages"]
        assert "LangGraph" in out["project_info"]["frameworks"]
        assert "pyproject.toml" in out["project_info"]["dependency_files"]
        assert "main.py" in out["project_info"]["entry_points"]


async def test_planner_validation_and_fallback() -> None:
    with TemporaryDirectory() as temp_dir:
        cfg = AgentRuntimeConfig()
        valid_plan = ExecutionPlan(
            summary="Add helper",
            steps=[
                PlanStep(id="step_1", description="Read app.py"),
                PlanStep(id="step_2", description="Update app.py", depends_on=["step_1"]),
            ],
        )
        runtime = AgentRuntime(
            model=FakeChatModel([], structured_plan=valid_plan),  # type: ignore[arg-type]
            tools=[],
            executor=FakeExecutor(),  # type: ignore[arg-type]
            config=cfg,
        )
        state = initial_state("t-plan", "Add helper", temp_dir)
        state["status"] = "planning"
        out = await make_planner_node(runtime)(state)
        assert out["status"] == "running"
        assert len(out["plan"]) == 2
        assert out["plan"][0]["status"] == "pending"

        # Fallback JSON text parsing when structured output raises.
        fallback_json = json.dumps({
            "summary": "Fallback plan",
            "steps": [{"id": "s1", "description": "Inspect files", "status": "pending"}],
        })
        runtime_fallback = AgentRuntime(
            model=FakeChatModel([AIMessage(content=f"```json\n{fallback_json}\n```")]),  # type: ignore[arg-type]
            tools=[],
            executor=FakeExecutor(),  # type: ignore[arg-type]
            config=cfg,
        )
        out_fb = await make_planner_node(runtime_fallback)(state)
        assert out_fb["plan"][0]["id"] == "s1"


async def test_history_compaction_keeps_recent_context() -> None:
    runtime = AgentRuntime(
        model=FakeChatModel([AIMessage(content="Compact summary: earlier decisions and results.")]),  # type: ignore[arg-type]
        tools=[],
        executor=FakeExecutor(),  # type: ignore[arg-type]
        config=AgentRuntimeConfig(max_history_messages=4, compact_after_messages=6),
    )
    state = initial_state("t-compact", "new request", ".")
    state["messages"] = [HumanMessage(id=f"m{i}", content=f"turn {i}") for i in range(9)]
    result = await make_history_compaction_node(runtime)(state)
    assert result["conversation_summary"] == "Compact summary: earlier decisions and results."
    assert len(result["messages"]) == 5
    assert result["messages"][-1].id == "m4"


async def test_windows_verification_requests_each_command_approval() -> None:
    class NativeExecutor(FakeExecutor):
        def __init__(self) -> None:
            super().__init__()
            self.requires_approval = True

    with TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        model = FakeChatModel(
            responses=[
                AIMessage(content="", tool_calls=[{
                    "id": "done-native",
                    "name": "complete_task",
                    "args": {"summary": "No files needed changes."},
                }]),
                AIMessage(content="Verification complete."),
            ],
            structured_plan=ExecutionPlan(summary="Check task", steps=[]),
        )
        executor = NativeExecutor()
        graph = build_agent_graph(
            root,
            model=model,  # type: ignore[arg-type]
            checkpointer=MemorySaver(),
            executor=executor,  # type: ignore[arg-type]
            enable_research=False,
        )
        config = {"configurable": {"thread_id": "native-approval"}}
        result = await graph.ainvoke(initial_state("native", "Check the project", str(root)), config=config)  # type: ignore[arg-type]
        approvals = 0
        while result.get("__interrupt__"):
            request = result["__interrupt__"][0].value
            assert request["request"]["tool_name"] == "execute_command"
            approvals += 1
            result = await graph.ainvoke(Command(resume={"approved": True}), config=config)  # type: ignore[arg-type]
        assert approvals == 2, f"approval interrupts: {approvals}, commands: {executor.commands_run}"
        assert len(executor.commands_run) == 2
        assert result["verification_results"]["passed"] is True


def test_bounded_message_history_keeps_tool_pairs() -> None:
    messages = [
        HumanMessage(content="first"),
        AIMessage(
            content="",
            tool_calls=[{"id": "c1", "name": "read_file", "args": {"path": "a.py"}}],
        ),
        ToolMessage(content="code a", tool_call_id="c1", name="read_file"),
        AIMessage(
            content="",
            tool_calls=[{"id": "c2", "name": "read_file", "args": {"path": "b.py"}}],
        ),
        ToolMessage(content="code b", tool_call_id="c2", name="read_file"),
    ]
    bounded = _select_bounded_messages(messages, max_messages=3)
    # Must NOT split AIMessage(c2) and ToolMessage(c2).
    assert len(bounded) == 2
    assert isinstance(bounded[0], AIMessage)
    assert isinstance(bounded[1], ToolMessage)
    assert bounded[1].tool_call_id == "c2"


def test_policy_classification() -> None:
    assert classify_command_approval(["python3", "-m", "py_compile", "app.py"]) is None
    assert classify_command_approval(["rm", "-rf", "build"]) is not None
    assert classify_command_approval(["uv", "add", "requests"]) is not None
    assert classify_command_approval(["git", "push", "origin", "main"]) is not None
    assert classify_command_approval(["git", "reset", "--hard"]) is not None

    assert classify_write_approval("app.py") is None
    assert classify_write_approval(".env") is not None
    assert classify_write_approval("pyproject.toml") is not None
    assert classify_write_approval("src/sandbox/bwrap.py") is not None

    restricted = classify_tool_calls([
        {"id": "1", "name": "read_file", "args": {"path": "app.py"}},
        {"id": "2", "name": "write_file", "args": {"path": "pyproject.toml", "content": ""}},
        {"id": "3", "name": "delete_file", "args": {"path": "app.py"}},
        {"id": "4", "name": "move_file", "args": {"source": "a.py", "destination": "b.py"}},
        {"id": "5", "name": "move_file", "args": {"source": "a.py", "destination": "pyproject.toml"}},
    ])
    assert [r.tool_call_id for r in restricted] == ["2", "3", "4", "5"]


def test_filesystem_mutation_tools() -> None:
    with TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        (root / ".env").write_text("SECRET=1\n")
        tools = {t.name: t for t in build_tools(root, enable_write=True)}
        assert {
            "write_file",
            "edit_file",
            "delete_file",
            "move_file",
            "create_directory",
        }.issubset(tools)

        assert "Created directory" in tools["create_directory"].invoke({"path": "pkg/sub"})
        assert (root / "pkg" / "sub").is_dir()

        assert "Wrote" in tools["write_file"].invoke({"path": "pkg/sub/a.py", "content": "x = 1\n"})
        assert "Updated" in tools["edit_file"].invoke({
            "path": "pkg/sub/a.py",
            "target": "x = 1",
            "replacement": "x = 2",
        })
        assert "Moved" in tools["move_file"].invoke({
            "source": "pkg/sub/a.py",
            "destination": "pkg/sub/b.py",
        })
        assert not (root / "pkg" / "sub" / "a.py").exists()
        assert (root / "pkg" / "sub" / "b.py").read_text() == "x = 2\n"

        assert "Deleted" in tools["delete_file"].invoke({"path": "pkg/sub/b.py"})
        assert not (root / "pkg" / "sub" / "b.py").exists()

        # Safety checks: escapes, secrets, directories, and missing files must fail.
        for bad_path in ("../outside.py", ".env", "pkg/sub", "missing.py"):
            res = tools["delete_file"].invoke({"path": bad_path})
            assert not res.startswith("Deleted "), f"delete_file should refuse {bad_path}: {res}"
        assert (root / ".env").exists()

        for bad_dir in ("../escape", ".git/hooks"):
            res = tools["create_directory"].invoke({"path": bad_dir})
            assert not res.startswith("Created directory "), f"create_directory should refuse {bad_dir}: {res}"


def test_routing_rules() -> None:
    base = initial_state("t-route", "Test routing", ".")

    # Tool call -> tools
    s_tool = dict(base)
    s_tool["messages"] = [
        AIMessage(content="", tool_calls=[{"id": "c1", "name": "read_file", "args": {"path": "a.py"}}])
    ]
    assert route_after_agent(s_tool) == "tools"  # type: ignore[arg-type]

    # Restricted tool call -> approval
    s_restr = dict(base)
    s_restr["messages"] = [
        AIMessage(
            content="",
            tool_calls=[{"id": "c2", "name": "execute_command", "args": {"command": ["rm", "a.py"]}}],
        )
    ]
    assert route_after_agent(s_restr) == "approval"  # type: ignore[arg-type]

    # Explicit completion signal -> verification
    s_done = dict(base)
    s_done["completion_signal"] = {"summary": "done", "changed_files": []}
    assert route_after_agent(s_done) == "verification"  # type: ignore[arg-type]

    # Plain text without completion signal must NOT jump to verification.
    s_plain = dict(base)
    s_plain["messages"] = [AIMessage(content="I think I am finished.")]
    s_plain["stalled_turns"] = 1
    assert route_after_agent(s_plain) == "agent"  # type: ignore[arg-type]
    s_plain["stalled_turns"] = 2
    assert route_after_agent(s_plain) == "final"  # type: ignore[arg-type]

    # Approval routing
    s_app = dict(base)
    s_app["approval_status"] = "rejected"
    assert route_after_approval(s_app) == "agent"  # type: ignore[arg-type]

    s_app_ok = dict(s_restr)
    s_app_ok["approval_status"] = "approved"
    assert route_after_approval(s_app_ok) == "tools"  # type: ignore[arg-type]

    # Verification routing & retry exhaustion
    s_ver_ok = dict(base)
    s_ver_ok["verification_results"] = {"passed": True}
    assert route_after_verification(s_ver_ok) == "final"  # type: ignore[arg-type]

    s_ver_retry = dict(base)
    s_ver_retry["verification_results"] = {"passed": False}
    s_ver_retry["retry_count"] = 1
    s_ver_retry["max_retries"] = 2
    assert route_after_verification(s_ver_retry) == "agent"  # type: ignore[arg-type]

    s_ver_stop = dict(base)
    s_ver_stop["verification_results"] = {"passed": False}
    s_ver_stop["retry_count"] = 2
    s_ver_stop["max_retries"] = 2
    assert route_after_verification(s_ver_stop) == "final"  # type: ignore[arg-type]


async def test_verification_and_retry_handling() -> None:
    with TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        (root / "app.py").write_text("x = 1\n")

        executor = FakeExecutor(
            responses={
                ("python3", "-m", "py_compile", "app.py"): {
                    "exit_code": 1,
                    "stdout": "",
                    "stderr": "SyntaxError: invalid syntax",
                }
            }
        )
        runtime = AgentRuntime(
            model=FakeChatModel([]),  # type: ignore[arg-type]
            tools=[],
            executor=executor,  # type: ignore[arg-type]
            config=AgentRuntimeConfig(max_retries=2),
        )

        state = initial_state("t-ver", "Fix app.py", str(root), max_retries=2)
        state["changed_files"] = ["app.py"]

        fail_out = await make_verification_node(runtime)(state)
        assert fail_out["verification_results"]["passed"] is False
        assert fail_out["retry_count"] == 1
        assert route_after_verification({**state, **fail_out}) == "agent"  # type: ignore[arg-type]

        # Now pretend syntax check passes.
        executor.responses[("python3", "-m", "py_compile", "app.py")] = {
            "exit_code": 0,
            "stdout": "",
            "stderr": "",
        }
        pass_out = await make_verification_node(runtime)(state)
        assert pass_out["verification_results"]["passed"] is True
        assert pass_out["status"] == "completed"


async def test_final_response_uses_actual_evidence() -> None:
    runtime = AgentRuntime(
        model=FakeChatModel([AIMessage(content="")]),  # triggers deterministic fallback
        tools=[],
        executor=FakeExecutor(),  # type: ignore[arg-type]
        config=AgentRuntimeConfig(),
    )
    state = initial_state("t-final", "Update app", ".")
    state["changed_files"] = ["app.py"]
    state["verification_results"] = {
        "passed": False,
        "checks": [{"command": ["python3", "-m", "py_compile", "app.py"], "exit_code": 1, "passed": False}],
        "issues": ["SyntaxError"],
    }
    out = await make_final_response_node(runtime)(state)
    assert out["status"] == "failed"
    assert "FAILED (exit 1)" in out["final_response"]
    assert "app.py" in out["final_response"]


async def test_approval_interrupt_reject_and_approve() -> None:
    with TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        (root / "pyproject.toml").write_text('[project]\nname = "demo"\n')
        executor = FakeExecutor()

        # Case 1: Rejected restricted write must NEVER touch pyproject.toml.
        reject_model = FakeChatModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[{
                        "id": "w_rej",
                        "name": "write_file",
                        "args": {"path": "pyproject.toml", "content": "BROKEN"},
                    }],
                ),
                AIMessage(
                    content="",
                    tool_calls=[{
                        "id": "done_1",
                        "name": "complete_task",
                        "args": {"summary": "Aborted restricted write after rejection."},
                    }],
                ),
                AIMessage(content="Report: rejected write was not executed."),
            ],
            structured_plan=ExecutionPlan(
                summary="Try restricted edit",
                steps=[PlanStep(id="s1", description="Edit pyproject.toml", requires_approval=True)],
            ),
        )
        graph = build_agent_graph(
            root,
            model=reject_model,  # type: ignore[arg-type]
            checkpointer=MemorySaver(),
            executor=executor,  # type: ignore[arg-type]
        )
        cfg = {"configurable": {"thread_id": "thread-reject"}}
        interrupted = await graph.ainvoke(
            initial_state("t-rej", "Update pyproject", str(root)),
            config=cfg,  # type: ignore[arg-type]
        )
        assert "__interrupt__" in interrupted
        assert (root / "pyproject.toml").read_text() == '[project]\nname = "demo"\n'

        resumed = await graph.ainvoke(
            Command(resume={"approved": False, "feedback": "Do not modify pyproject.toml"}),
            config=cfg,  # type: ignore[arg-type]
        )
        assert (root / "pyproject.toml").read_text() == '[project]\nname = "demo"\n'
        assert "rejected" in resumed["final_response"].lower()

        # Verify rejected tool call produced a matching error ToolMessage.
        tool_msgs = [
            m for m in resumed["messages"]
            if isinstance(m, ToolMessage) and m.tool_call_id == "w_rej"
        ]
        assert len(tool_msgs) == 1
        assert tool_msgs[0].status == "error"

        # Case 2: Approved restricted write executes cleanly.
        approve_model = FakeChatModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[{
                        "id": "w_ok",
                        "name": "write_file",
                        "args": {"path": "pyproject.toml", "content": '[project]\nname = "updated"\n'},
                    }],
                ),
                AIMessage(
                    content="",
                    tool_calls=[{
                        "id": "done_2",
                        "name": "complete_task",
                        "args": {"summary": "Updated pyproject.toml.", "changed_files": ["pyproject.toml"]},
                    }],
                ),
                AIMessage(content="Report: pyproject.toml updated after approval."),
            ],
            structured_plan=ExecutionPlan(
                summary="Edit pyproject",
                steps=[PlanStep(id="s1", description="Edit pyproject.toml", requires_approval=True)],
            ),
        )
        graph2 = build_agent_graph(
            root,
            model=approve_model,  # type: ignore[arg-type]
            checkpointer=MemorySaver(),
            executor=executor,  # type: ignore[arg-type]
        )
        cfg2 = {"configurable": {"thread_id": "thread-approve"}}
        interrupted2 = await graph2.ainvoke(
            initial_state("t-app", "Update pyproject", str(root)),
            config=cfg2,  # type: ignore[arg-type]
        )
        assert "__interrupt__" in interrupted2
        resumed2 = await graph2.ainvoke(
            Command(resume={"approved": True}),
            config=cfg2,  # type: ignore[arg-type]
        )
        assert (root / "pyproject.toml").read_text() == '[project]\nname = "updated"\n'
        assert resumed2["status"] == "completed"

        # Case 3: delete_file on an ordinary file ALWAYS prompts for allow/reject.
        temp_file = root / "temp_delete_me.py"
        temp_file.write_text("x = 1\n")

        delete_reject_model = FakeChatModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[{
                        "id": "del_rej",
                        "name": "delete_file",
                        "args": {"path": "temp_delete_me.py"},
                    }],
                ),
                AIMessage(
                    content="",
                    tool_calls=[{
                        "id": "done_3",
                        "name": "complete_task",
                        "args": {"summary": "Kept file after user rejected delete."},
                    }],
                ),
                AIMessage(content="Report: deletion rejected, file kept."),
            ],
            structured_plan=ExecutionPlan(
                summary="Delete temp file",
                steps=[PlanStep(id="s1", description="Delete temp_delete_me.py", requires_approval=True)],
            ),
        )
        graph3 = build_agent_graph(
            root,
            model=delete_reject_model,  # type: ignore[arg-type]
            checkpointer=MemorySaver(),
            executor=executor,  # type: ignore[arg-type]
        )
        cfg3 = {"configurable": {"thread_id": "thread-del-reject"}}
        int3 = await graph3.ainvoke(
            initial_state("t-del-rej", "Delete temp_delete_me.py", str(root)),
            config=cfg3,  # type: ignore[arg-type]
        )
        assert "__interrupt__" in int3
        assert int3["__interrupt__"][0].value["requests"][0]["tool_name"] == "delete_file"
        assert temp_file.exists()

        res3 = await graph3.ainvoke(
            Command(resume={"approved": False, "feedback": "Keep it"}),
            config=cfg3,  # type: ignore[arg-type]
        )
        assert temp_file.exists()
        del_msgs = [
            m for m in res3["messages"]
            if isinstance(m, ToolMessage) and m.tool_call_id == "del_rej"
        ]
        assert len(del_msgs) == 1 and del_msgs[0].status == "error"

        # Case 4: Allowing delete_file actually removes the file.
        delete_allow_model = FakeChatModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[{
                        "id": "del_ok",
                        "name": "delete_file",
                        "args": {"path": "temp_delete_me.py"},
                    }],
                ),
                AIMessage(
                    content="",
                    tool_calls=[{
                        "id": "done_4",
                        "name": "complete_task",
                        "args": {"summary": "Deleted temp_delete_me.py."},
                    }],
                ),
                AIMessage(content="Report: temp_delete_me.py deleted after approval."),
            ],
            structured_plan=ExecutionPlan(
                summary="Delete temp file",
                steps=[PlanStep(id="s1", description="Delete temp_delete_me.py", requires_approval=True)],
            ),
        )
        graph4 = build_agent_graph(
            root,
            model=delete_allow_model,  # type: ignore[arg-type]
            checkpointer=MemorySaver(),
            executor=executor,  # type: ignore[arg-type]
        )
        cfg4 = {"configurable": {"thread_id": "thread-del-allow"}}
        int4 = await graph4.ainvoke(
            initial_state("t-del-ok", "Delete temp_delete_me.py", str(root)),
            config=cfg4,  # type: ignore[arg-type]
        )
        assert "__interrupt__" in int4
        res4 = await graph4.ainvoke(
            Command(resume={"approved": True}),
            config=cfg4,  # type: ignore[arg-type]
        )
        assert not temp_file.exists()
        assert "temp_delete_me.py" in res4["changed_files"]


async def test_integration_full_workflow_and_tools() -> None:
    with TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        (root / "app.py").write_text("def greet():\n    return 'hi'\n")
        executor = FakeExecutor()

        # Verify registry exposes write/execution/git tools only when enabled.
        read_only = {t.name for t in build_tools(root)}
        assert "write_file" not in read_only
        assert "execute_command" not in read_only
        full = {
            t.name
            for t in build_tools(
                root,
                enable_write=True,
                enable_execution=True,
                enable_git=True,
                executor=executor,  # type: ignore[arg-type]
            )
        }
        assert {"write_file", "edit_file", "execute_command", "git_status", "git_diff"}.issubset(full)

        model = FakeChatModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[{
                        "id": "r1",
                        "name": "read_file",
                        "args": {"path": "app.py"},
                    }],
                ),
                AIMessage(
                    content="",
                    tool_calls=[{
                        "id": "e1",
                        "name": "edit_file",
                        "args": {
                            "path": "app.py",
                            "target": "return 'hi'",
                            "replacement": "return 'hello'",
                        },
                    }],
                ),
                AIMessage(
                    content="",
                    tool_calls=[{
                        "id": "c1",
                        "name": "complete_task",
                        "args": {
                            "summary": "Updated greet() to return 'hello'.",
                            "changed_files": ["app.py"],
                        },
                    }],
                ),
                AIMessage(content="Completed: greet() updated and py_compile passed."),
            ],
            structured_plan=ExecutionPlan(
                summary="Update greet return value",
                steps=[
                    PlanStep(id="step_1", description="Read app.py"),
                    PlanStep(id="step_2", description="Edit greet()"),
                ],
            ),
        )

        # Verify MemorySaver works seamlessly with async graph execution.
        graph = build_agent_graph(
            root,
            model=model,  # type: ignore[arg-type]
            checkpointer=MemorySaver(),
            executor=executor,  # type: ignore[arg-type]
        )
        run_cfg = {"configurable": {"thread_id": "integration-1"}}
        final_state = await graph.ainvoke(
            initial_state("task-int", "Change greet to return hello", str(root)),
            config=run_cfg,  # type: ignore[arg-type]
        )
        while final_state.get("__interrupt__"):
            final_state = await graph.ainvoke(
                Command(resume={"approved": True}),
                config=run_cfg,  # type: ignore[arg-type]
            )

        assert (root / "app.py").read_text() == "def greet():\n    return 'hello'\n"
        assert final_state["status"] == "completed"
        assert "app.py" in final_state["changed_files"]
        assert final_state["verification_results"]["passed"] is True
        assert any(cmd[:3] == ["python3", "-m", "py_compile"] for cmd in executor.commands_run)
        assert "Completed" in final_state["final_response"]
        assert "read_file" in model.bound_tool_names
        assert "complete_task" in model.bound_tool_names

        # Also verify SQLite checkpointer initializes and persists cleanly.
        db_path = root / ".titan" / "checkpoints.sqlite"
        with open_sqlite_checkpointer(db_path) as saver:
            assert db_path.exists()
            assert saver is not None


def main() -> None:
    test_state_initialization()
    test_project_analysis()
    asyncio.run(test_planner_validation_and_fallback())
    asyncio.run(test_history_compaction_keeps_recent_context())
    asyncio.run(test_windows_verification_requests_each_command_approval())
    test_bounded_message_history_keeps_tool_pairs()
    test_policy_classification()
    test_filesystem_mutation_tools()
    test_routing_rules()
    asyncio.run(test_verification_and_retry_handling())
    asyncio.run(test_final_response_uses_actual_evidence())
    asyncio.run(test_approval_interrupt_reject_and_approve())
    asyncio.run(test_integration_full_workflow_and_tools())
    print("All agent architecture checks passed.")


if __name__ == "__main__":
    main()
