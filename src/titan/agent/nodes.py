"""Node implementations for TITAN's single-agent LangGraph workflow."""

import json
import logging
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, RemoveMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool, tool
from langgraph.prebuilt import ToolNode
from langgraph.types import interrupt
from pydantic import ValidationError

from titan.agent.policy import classify_tool_calls
from titan.agent.prompts import FINAL_RESPONSE_PROMPT, PLANNER_PROMPT, SYSTEM_PROMPT
from titan.agent.routing import CONTROL_TOOL_NAMES
from titan.agent.schemas import (
    CommandVerification,
    CompletionSignal,
    ExecutionPlan,
    PlanStep,
    ProjectInfo,
    VerificationResult,
)
from titan.agent.state import AgentState
from titan.sandbox.bwrap import SandboxError
from titan.sandbox.command_executor import ExecuteCommand
from titan.tools.filesystem.config import ExtractionConfig
from titan.tools.filesystem.paths import resolve_in_project, resolve_root
from titan.tools.filesystem.project_map import create_project_map, render_tree
from titan.tools.filesystem.scanner import scan_files

logger = logging.getLogger(__name__)

_EXTENSION_TO_LANGUAGE = {
    ".py": "Python",
    ".pyi": "Python",
    ".js": "JavaScript",
    ".jsx": "JavaScript",
    ".mjs": "JavaScript",
    ".cjs": "JavaScript",
    ".ts": "TypeScript",
    ".tsx": "TypeScript",
    ".go": "Go",
    ".rs": "Rust",
    ".java": "Java",
    ".kt": "Kotlin",
    ".cs": "C#",
    ".cpp": "C++",
    ".c": "C",
    ".rb": "Ruby",
    ".php": "PHP",
    ".sh": "Shell",
    ".bash": "Shell",
}

_DEPENDENCY_FILENAMES = frozenset({
    "pyproject.toml",
    "requirements.txt",
    "requirements-dev.txt",
    "package.json",
    "cargo.toml",
    "go.mod",
    "pom.xml",
    "build.gradle",
    "build.gradle.kts",
})

_ENTRY_POINT_FILENAMES = frozenset({
    "main.py",
    "app.py",
    "cli.py",
    "__main__.py",
    "manage.py",
    "index.js",
    "index.ts",
    "main.go",
    "main.rs",
})

_FRAMEWORK_MARKERS = {
    "fastapi": "FastAPI",
    "flask": "Flask",
    "django": "Django",
    "langchain": "LangChain",
    "langgraph": "LangGraph",
    "pydantic": "Pydantic",
    "pytest": "pytest",
    "chromadb": "ChromaDB",
    "react": "React",
    "next": "Next.js",
    "express": "Express",
}


@dataclass(frozen=True)
class AgentRuntimeConfig:
    """Configuration values controlling TITAN's agent nodes and bounds."""

    max_retries: int = 2
    max_turns: int = 25
    max_history_messages: int = 20
    compact_after_messages: int = 32
    compact_summary_chars: int = 6_000
    max_map_depth: int = 3
    max_map_chars: int = 6_000
    max_tool_summary_chars: int = 600
    verification_commands: tuple[tuple[str, ...], ...] = ()
    extraction_config: ExtractionConfig = field(default_factory=ExtractionConfig)


@dataclass
class AgentRuntime:
    """Dependencies injected into graph node closures."""

    model: BaseChatModel
    tools: list[BaseTool]
    executor: ExecuteCommand
    config: AgentRuntimeConfig
    system_prompt: str = SYSTEM_PROMPT


def build_control_tools() -> list[BaseTool]:
    """Create lightweight control tools bound alongside registry tools."""

    @tool
    def complete_task(
        summary: str,
        changed_files: list[str] | None = None,
        remaining_issues: list[str] | None = None,
    ) -> str:
        """Signal explicitly that implementation is finished and ready for verification."""
        return f"Completion signaled: {summary}"

    @tool
    def update_plan_step(step_id: str, status: str) -> str:
        """Update a plan step status to pending, in_progress, completed, or failed."""
        return f"Updated {step_id} -> {status}"

    @tool
    def request_approval(action: str, reason: str) -> str:
        """Pause execution and request explicit human approval before proceeding."""
        return f"Approval requested for '{action}': {reason}"

    return [complete_task, update_plan_step, request_approval]


def _extract_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
        )
    return str(content)


def _truncate(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n[truncated]"


def _detect_frameworks(root: Path, dependency_files: list[str], config: ExtractionConfig) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()
    for rel in dependency_files[:6]:
        try:
            path = resolve_in_project(root, rel)
            if path.stat().st_size > config.max_file_size:
                continue
            text = path.read_text(encoding="utf-8", errors="replace").lower()
        except (OSError, ValueError):
            continue
        for marker, label in _FRAMEWORK_MARKERS.items():
            if marker in text and label not in seen:
                seen.add(label)
                found.append(label)
    return found


def _select_bounded_messages(
    messages: list[BaseMessage],
    max_messages: int,
) -> list[BaseMessage]:
    """Return a bounded suffix of messages without splitting AIMessage/ToolMessage pairs."""
    if len(messages) <= max_messages:
        return list(messages)

    # Group AIMessage with its immediately following ToolMessage(s).
    groups: list[list[BaseMessage]] = []
    i = 0
    while i < len(messages):
        msg = messages[i]
        group = [msg]
        i += 1
        if isinstance(msg, AIMessage) and msg.tool_calls:
            while i < len(messages) and isinstance(messages[i], ToolMessage):
                group.append(messages[i])
                i += 1
        groups.append(group)

    selected: list[list[BaseMessage]] = []
    total = 0
    for group in reversed(groups):
        if selected and total + len(group) > max_messages:
            break
        selected.append(group)
        total += len(group)

    selected.reverse()
    return [msg for group in selected for msg in group]


def make_history_compaction_node(runtime: AgentRuntime):
    """Summarize and remove old messages before a new task grows the checkpoint."""

    async def compact_history(state: AgentState) -> dict[str, Any]:
        messages = list(state.get("messages") or [])
        threshold = max(runtime.config.max_history_messages + 1, runtime.config.compact_after_messages)
        if len(messages) <= threshold:
            return {}

        recent = _select_bounded_messages(messages, runtime.config.max_history_messages)
        recent_ids = {message.id for message in recent}
        old_messages = [message for message in messages if message.id not in recent_ids]
        if not old_messages:
            return {}

        transcript: list[str] = []
        for message in old_messages:
            role = getattr(message, "type", type(message).__name__)
            content = _extract_text(getattr(message, "content", ""))
            calls = getattr(message, "tool_calls", None)
            if calls:
                content += "\nTool calls: " + json.dumps(calls, ensure_ascii=False, default=str)
            if content.strip():
                transcript.append(f"{role}: {content}")
        if not transcript:
            return {"messages": [RemoveMessage(id=message.id) for message in old_messages]}

        prompt = (
            "Update this durable coding-session summary. Preserve the user's goals and preferences, "
            "important decisions, files and symbols changed or inspected, commands and test outcomes, "
            "open issues, and facts needed to continue. Keep it factual and concise.\n\n"
            f"Previous summary:\n{state.get('conversation_summary') or '(none)'}\n\n"
            "Older conversation to compact:\n"
            + "\n\n".join(transcript)
        )
        try:
            response = await runtime.model.ainvoke([
                SystemMessage(content="Summarize coding-session context without inventing facts."),
                HumanMessage(content=prompt),
            ])
            summary = _extract_text(getattr(response, "content", response)).strip()
            if not summary:
                return {}
        except Exception:
            logger.exception("History compaction failed; keeping the existing checkpoint history.")
            return {}

        summary = _truncate(summary, runtime.config.compact_summary_chars)
        return {
            "conversation_summary": summary,
            "messages": [RemoveMessage(id=message.id) for message in old_messages],
        }

    return compact_history


def _format_plan_summary(plan: list[dict[str, Any]], current_step: int) -> str:
    if not plan:
        return "No plan steps."
    lines: list[str] = []
    for idx, step in enumerate(plan):
        marker = "->" if idx == current_step else "  "
        lines.append(
            f"{marker} [{step.get('status', 'pending')}] {step.get('id', idx)}: "
            f"{step.get('description', '')}"
        )
    return "\n".join(lines)


def _apply_plan_updates(
    plan: list[dict[str, Any]],
    current_step: int,
    tool_calls: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    """Apply any update_plan_step calls to a shallow copy of the plan."""
    valid_statuses = {"pending", "in_progress", "completed", "failed"}
    updated = [dict(step) for step in plan]
    for call in tool_calls:
        if call.get("name") != "update_plan_step":
            continue
        args = call.get("args") or {}
        step_id = str(args.get("step_id") or "")
        new_status = str(args.get("status") or "").lower()
        if new_status not in valid_statuses:
            continue
        for step in updated:
            if step.get("id") == step_id:
                step["status"] = new_status
                break

    new_current = current_step
    for idx, step in enumerate(updated):
        if step.get("status") in ("pending", "in_progress"):
            new_current = idx
            break
    else:
        if updated:
            new_current = len(updated) - 1
    return updated, new_current


def _parse_plan_json(text: str, fallback_request: str) -> ExecutionPlan:
    """Best-effort JSON parsing fallback for weaker OpenAI-compatible endpoints."""
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    candidate = fenced.group(1) if fenced else text.strip()
    start = candidate.find("{")
    end = candidate.rfind("}")
    if start != -1 and end > start:
        try:
            data = json.loads(candidate[start : end + 1])
            return ExecutionPlan.model_validate(data)
        except (json.JSONDecodeError, ValidationError):
            pass

    return ExecutionPlan(
        summary=fallback_request[:120],
        steps=[
            PlanStep(id="step_1", description=f"Inspect relevant files for: {fallback_request[:120]}"),
            PlanStep(id="step_2", description="Implement the minimal required change and verify it."),
        ],
    )


def _last_ai_message(messages: list[BaseMessage]) -> AIMessage | None:
    for message in reversed(messages):
        if isinstance(message, AIMessage):
            return message
    return None


def make_initialize_node(config: AgentRuntimeConfig):
    """Validate project root and initialize workflow metadata."""

    def initialize_node(state: AgentState) -> dict[str, Any]:
        user_request = (state.get("user_request") or "").strip()
        if not user_request:
            return {
                "status": "failed",
                "errors": ["User request must not be empty."],
            }

        try:
            root = resolve_root(state["project_root"])
        except (OSError, ValueError) as exc:
            return {
                "status": "failed",
                "errors": [f"Invalid project root: {exc}"],
            }

        return {
            "project_root": str(root),
            "user_request": user_request,
            "status": "analyzing",
            "retry_count": state.get("retry_count", 0),
            "max_retries": state.get("max_retries", config.max_retries),
            "step_turns": 0,
            "max_turns": state.get("max_turns", config.max_turns),
            "stalled_turns": 0,
            "approval_required": False,
            "approval_status": "none",
            "pending_approvals": [],
            "approved_tool_call_ids": [],
            "completion_signal": None,
            "messages": [HumanMessage(content=user_request)] if not state.get("messages") else [],
        }

    return initialize_node


def make_project_analysis_node(config: AgentRuntimeConfig):
    """Build a compact project map and detect metadata without dumping full source files."""

    def project_analysis_node(state: AgentState) -> dict[str, Any]:
        if state.get("status") == "failed":
            return {}

        root = resolve_root(state["project_root"])
        files = scan_files(root, config.extraction_config)
        tree = create_project_map(files)
        rendered = "\n".join(render_tree(tree, config.max_map_depth)) or "Project is empty."
        project_map = _truncate(rendered, config.max_map_chars)

        languages = sorted({
            _EXTENSION_TO_LANGUAGE[f.extension]
            for f in files
            if f.extension in _EXTENSION_TO_LANGUAGE
        })
        dependency_files = sorted(
            f.path for f in files if f.name.lower() in _DEPENDENCY_FILENAMES
        )
        entry_points = sorted(
            f.path for f in files if f.name.lower() in _ENTRY_POINT_FILENAMES
        )
        config_files = sorted(
            f.path for f in files if f.category == "configuration"
        )[:20]
        frameworks = _detect_frameworks(root, dependency_files, config.extraction_config)

        info = ProjectInfo(
            languages=languages,
            frameworks=frameworks,
            dependency_files=dependency_files,
            entry_points=entry_points,
            config_files=config_files,
            file_count=len(files),
        )

        return {
            "project_map": project_map,
            "project_info": info.model_dump(),
            "relevant_files": entry_points[:5] + dependency_files[:5],
            "status": "planning",
        }

    return project_analysis_node


def make_planner_node(runtime: AgentRuntime):
    """Generate a validated ExecutionPlan from the user request and project map."""

    async def planner_node(state: AgentState) -> dict[str, Any]:
        if state.get("status") == "failed":
            return {}

        user_prompt = (
            f"User request:\n{state['user_request']}\n\n"
            f"Project info:\n{json.dumps(state.get('project_info') or {}, indent=2)}\n\n"
            f"Project map:\n{state.get('project_map', '')}"
        )
        messages = [
            SystemMessage(content=PLANNER_PROMPT),
            HumanMessage(content=user_prompt),
        ]

        plan: ExecutionPlan | None = None
        try:
            structured_model = runtime.model.with_structured_output(ExecutionPlan)
            result = await structured_model.ainvoke(messages)
            if isinstance(result, ExecutionPlan):
                plan = result
            elif isinstance(result, dict):
                plan = ExecutionPlan.model_validate(result)
        except Exception as exc:
            logger.debug("Structured planner output failed, falling back to text parse: %s", exc)

        if plan is None:
            try:
                raw_response = await runtime.model.ainvoke(messages)
                plan = _parse_plan_json(_extract_text(raw_response.content), state["user_request"])
            except Exception as exc:
                logger.exception("Planner node failed.")
                return {
                    "status": "failed",
                    "errors": [f"Planning failed: {exc}"],
                }

        return {
            "plan": [step.model_dump() for step in plan.steps],
            "current_step": 0,
            "status": "running",
        }

    return planner_node


def make_agent_node(runtime: AgentRuntime):
    """Core reasoning node bound to registry tools plus explicit control tools."""
    control_tools = build_control_tools()
    all_tools = [*runtime.tools, *control_tools]
    model_with_tools = runtime.model.bind_tools(all_tools)

    async def agent_node(state: AgentState) -> dict[str, Any]:
        if state.get("status") == "failed":
            return {}

        step_turns = state.get("step_turns", 0) + 1
        if step_turns > state.get("max_turns", runtime.config.max_turns):
            return {
                "status": "failed",
                "step_turns": step_turns,
                "errors": ["Maximum agent turn limit reached."],
            }

        context_lines = [
            f"Active project info: {json.dumps(state.get('project_info') or {})}",
            f"Project map:\n{state.get('project_map', '')}",
            f"Plan:\n{_format_plan_summary(state.get('plan') or [], state.get('current_step', 0))}",
        ]
        if state.get("conversation_summary"):
            context_lines.append(
                "Earlier conversation summary (use as context; current files are authoritative):\n"
                + str(state["conversation_summary"])
            )
        if state.get("errors"):
            recent_errors = "\n".join(f"- {e}" for e in state["errors"][-5:])
            context_lines.append(f"Recent errors:\n{recent_errors}")
        if state.get("verification_results"):
            context_lines.append(
                f"Latest verification:\n{json.dumps(state['verification_results'], indent=2)}"
            )

        bounded_history = _select_bounded_messages(
            list(state.get("messages") or []),
            runtime.config.max_history_messages,
        )
        invoke_messages: list[BaseMessage] = [
            SystemMessage(content=runtime.system_prompt),
            SystemMessage(content="\n\n".join(context_lines)),
            *bounded_history,
        ]

        # If the model previously responded without calling any tool or complete_task, nudge once.
        if state.get("stalled_turns", 0) > 0 and not (
            bounded_history and isinstance(bounded_history[-1], ToolMessage)
        ):
            invoke_messages.append(
                HumanMessage(
                    content=(
                        "Continue by calling the next needed tool, or call `complete_task` "
                        "explicitly if implementation is finished."
                    )
                )
            )

        try:
            response = await model_with_tools.ainvoke(invoke_messages)
        except Exception as exc:
            logger.exception("Agent LLM invocation failed.")
            return {
                "status": "failed",
                "step_turns": step_turns,
                "errors": [f"Agent model error: {exc}"],
            }

        if not isinstance(response, AIMessage):
            response = AIMessage(content=_extract_text(getattr(response, "content", response)))

        tool_calls = list(response.tool_calls or [])
        plan, current_step = _apply_plan_updates(
            state.get("plan") or [],
            state.get("current_step", 0),
            tool_calls,
        )

        updates: dict[str, Any] = {
            "messages": [response],
            "plan": plan,
            "current_step": current_step,
            "step_turns": step_turns,
            "approval_required": False,
            "approval_status": "none",
            "pending_approvals": [],
            "approved_tool_call_ids": [],
        }

        if not tool_calls:
            updates["stalled_turns"] = state.get("stalled_turns", 0) + 1
            return updates

        updates["stalled_turns"] = 0

        # Check explicit completion signal.
        completion_calls = [c for c in tool_calls if c.get("name") == "complete_task"]
        if completion_calls:
            comp_call = completion_calls[-1]
            args = comp_call.get("args") or {}
            try:
                signal = CompletionSignal(
                    summary=str(args.get("summary") or "Task marked complete."),
                    changed_files=[str(p) for p in (args.get("changed_files") or [])],
                    remaining_issues=[str(i) for i in (args.get("remaining_issues") or [])],
                )
            except ValidationError:
                signal = CompletionSignal(summary="Task marked complete.")

            # Emit matching ToolMessage(s) so history stays valid when jumping to verification.
            ack_messages = [
                ToolMessage(
                    content=f"Acknowledged {c.get('name')}.",
                    tool_call_id=str(c.get("id") or ""),
                    name=str(c.get("name") or "complete_task"),
                )
                for c in tool_calls
            ]
            updates["messages"] = [response, *ack_messages]
            updates["completion_signal"] = signal.model_dump()
            if signal.changed_files:
                updates["changed_files"] = signal.changed_files
            updates["status"] = "verifying"
            return updates

        # Check if only update_plan_step was called (no executable tool calls).
        executable_calls = [c for c in tool_calls if c.get("name") not in CONTROL_TOOL_NAMES]
        if not executable_calls:
            ack_messages = [
                ToolMessage(
                    content="Plan step updated.",
                    tool_call_id=str(c.get("id") or ""),
                    name=str(c.get("name") or "update_plan_step"),
                )
                for c in tool_calls
            ]
            updates["messages"] = [response, *ack_messages]
            return updates

        # Enforce deterministic approval policy on pending tool calls.
        approvals = classify_tool_calls(
            executable_calls,
            require_command_approval=getattr(runtime.executor, "requires_approval", False),
        )
        if approvals:
            updates["approval_required"] = True
            updates["approval_status"] = "pending"
            updates["pending_approvals"] = [req.to_dict() for req in approvals]
            updates["status"] = "awaiting_approval"
            return updates

        updates["status"] = "running"
        return updates

    return agent_node


def make_tool_node(runtime: AgentRuntime):
    """Wrap LangGraph ToolNode to record concise tool summaries and changed files."""
    control_acks = [t for t in build_control_tools() if t.name in CONTROL_TOOL_NAMES]
    base_tool_node = ToolNode([*runtime.tools, *control_acks], handle_tool_errors=True)

    async def tool_node(state: AgentState) -> dict[str, Any]:
        last_ai = _last_ai_message(list(state.get("messages") or []))
        pending_calls = list(last_ai.tool_calls or []) if last_ai else []
        approved_ids = state.get("approved_tool_call_ids") or []
        if state.get("approval_status") in ("approved", "rejected"):
            pending_calls = [call for call in pending_calls if call.get("id") in approved_ids]
        call_by_id = {str(c.get("id") or ""): c for c in pending_calls}

        tool_state = state
        if last_ai is not None:
            tool_state = {
                **state,
                "messages": [AIMessage(
                    id=last_ai.id,
                    content=last_ai.content,
                    tool_calls=pending_calls,
                )],
            }
        result = await base_tool_node.ainvoke(tool_state)
        out_messages = list(result.get("messages") or [])

        summaries: list[dict[str, Any]] = []
        changed_files: list[str] = []
        relevant_files: list[str] = []
        new_errors: list[str] = []

        for msg in out_messages:
            if not isinstance(msg, ToolMessage):
                continue
            call = call_by_id.get(str(msg.tool_call_id or ""), {})
            tool_name = str(msg.name or call.get("name") or "")
            args = call.get("args") or {}
            content_text = _extract_text(msg.content)
            is_error = getattr(msg, "status", None) == "error"

            summaries.append({
                "tool": tool_name,
                "error": is_error,
                "summary": _truncate(content_text, runtime.config.max_tool_summary_chars),
            })

            if is_error:
                new_errors.append(f"{tool_name}: {_truncate(content_text, 200)}")
            elif tool_name in ("write_file", "edit_file", "delete_file") and args.get("path"):
                changed_files.append(str(args["path"]))
                relevant_files.append(str(args["path"]))
            elif tool_name == "move_file":
                if args.get("source"):
                    changed_files.append(str(args["source"]))
                if args.get("destination"):
                    changed_files.append(str(args["destination"]))
                    relevant_files.append(str(args["destination"]))
            elif tool_name == "read_file" and args.get("path"):
                relevant_files.append(str(args["path"]))

        updates: dict[str, Any] = {
            "messages": out_messages,
            "tool_results": summaries,
            "approval_required": False,
            "approval_status": "none",
            "pending_approvals": [],
            "approved_tool_call_ids": [],
            "status": "running",
        }
        if changed_files:
            updates["changed_files"] = changed_files
        if relevant_files:
            updates["relevant_files"] = relevant_files
        if new_errors:
            updates["errors"] = new_errors
        return updates

    return tool_node


def make_approval_node():
    """Pause graph execution with LangGraph interrupt() for restricted operations."""

    def approval_node(state: AgentState) -> dict[str, Any]:
        last_ai = _last_ai_message(list(state.get("messages") or []))
        pending_calls = list(last_ai.tool_calls or []) if last_ai else []
        approvals = state.get("pending_approvals") or [
            req.to_dict() for req in classify_tool_calls(pending_calls)
        ]
        required_by_id = {str(req.get("tool_call_id")): req for req in approvals}
        approved_ids = [
            str(call.get("id") or "") for call in pending_calls
            if str(call.get("id") or "") not in required_by_id
        ]
        rejection_messages: list[ToolMessage] = []
        acknowledgement_messages: list[ToolMessage] = []
        rejected_names: list[str] = []
        for call in pending_calls:
            call_id = str(call.get("id") or "")
            request = required_by_id.get(call_id)
            if request is None:
                continue
            decision = interrupt({
                "type": "approval_required",
                "task_id": state.get("task_id"),
                "request": request,
                "requests": [request],
            })
            if isinstance(decision, bool):
                approved = decision
                feedback = ""
            elif isinstance(decision, dict):
                approved = bool(decision.get("approved", False))
                feedback = str(decision.get("feedback") or "").strip()
            else:
                approved = False
                feedback = "Invalid approval payload; action denied."
            if approved:
                if call.get("name") == "request_approval":
                    acknowledgement_messages.append(ToolMessage(
                        content=f"Human approved action. {feedback}".strip(),
                        tool_call_id=call_id,
                        name="request_approval",
                    ))
                else:
                    approved_ids.append(call_id)
                continue

            rejected_names.append(str(call.get("name") or "tool"))
            reason_suffix = f" Feedback: {feedback}" if feedback else ""
            rejection_messages.append(ToolMessage(
                content=(
                    f"Action '{call.get('name')}' was rejected by human approval policy and was NOT executed."
                    f"{reason_suffix}"
                ),
                tool_call_id=call_id,
                name=str(call.get("name") or "tool"),
                status="error",
            ))
        return {
            "messages": [*acknowledgement_messages, *rejection_messages],
            "approval_required": False,
            "approval_status": "approved" if approved_ids or acknowledgement_messages else "rejected",
            "pending_approvals": [],
            "approved_tool_call_ids": approved_ids,
            "errors": [f"Approval rejected: {', '.join(rejected_names)}."] if rejected_names else [],
            "status": "running",
        }

    return approval_node


def make_verification_node(runtime: AgentRuntime):
    """Inspect changes and run checks, pausing for each native Windows command."""

    def _run_check(command: list[str], result: dict[str, Any] | None) -> CommandVerification:
        if result is None:
            return CommandVerification(
                command=command,
                exit_code=-1,
                passed=False,
                summary="User declined this verification command.",
            )
        try:
            exit_code = int(result["exit_code"])
            stderr = str(result.get("stderr") or "").strip()
            stdout = str(result.get("stdout") or "").strip()
            detail = stderr or stdout
            return CommandVerification(
                command=command,
                exit_code=exit_code,
                passed=(exit_code == 0),
                summary=_truncate(detail, 400),
            )
        except SandboxError as exc:
            return CommandVerification(
                command=command,
                exit_code=-1,
                passed=False,
                summary=f"Sandbox error: {exc}",
            )

    async def verification_node(state: AgentState) -> dict[str, Any]:
        root = Path(state["project_root"])
        checks: list[CommandVerification] = []
        issues: list[str] = []
        # Syntax-check changed Python files that exist inside the project.
        changed_py: list[str] = []
        for rel in state.get("changed_files") or []:
            if not rel.endswith(".py"):
                continue
            try:
                resolved = resolve_in_project(root, rel)
                if resolved.is_file():
                    changed_py.append(resolved.relative_to(root).as_posix())
            except (OSError, ValueError):
                continue

        check_commands: list[list[str]] = []
        if changed_py:
            interpreter = (
                sys.executable
                if getattr(runtime.executor, "requires_approval", False)
                else "python3"
            )
            check_commands.append([interpreter, "-m", "py_compile", *changed_py])
        check_commands.extend(list(cmd) for cmd in runtime.config.verification_commands)

        commands = [["git", "status", "--short"], ["git", "diff", "--stat"], *check_commands]
        approved: list[bool] = []
        for command in commands:
            if not getattr(runtime.executor, "requires_approval", False):
                approved.append(True)
                continue
            decision = interrupt({
                "type": "approval_required",
                "task_id": state.get("task_id"),
                "request": {
                    "tool_name": "execute_command",
                    "reason": "Verification runs a native Windows command.",
                    "args_preview": repr(command),
                },
            })
            approved.append(decision if isinstance(decision, bool) else bool(
                isinstance(decision, dict) and decision.get("approved")
            ))

        # Do not run any command until every interruption has resumed. LangGraph
        # replays an interrupted node, so side effects before the final interrupt
        # would otherwise run more than once.
        results: list[dict[str, Any] | None] = []
        for command, allow in zip(commands, approved, strict=True):
            if not allow:
                results.append(None)
                continue
            try:
                results.append(runtime.executor.execute(command))
            except SandboxError as exc:
                results.append({"exit_code": -1, "stdout": "", "stderr": str(exc)})

        status_res, diff_res = results[:2]
        git_status_out = str((status_res or {}).get("stdout") or "").strip()
        git_diff_stat_out = str((diff_res or {}).get("stdout") or "").strip()
        for command, result in zip(check_commands, results[2:], strict=True):
            checks.append(_run_check(command, result))
        for label, result in (("Git status", status_res), ("Git diff", diff_res)):
            if result is None:
                issues.append(f"{label} inspection was declined by the user.")

        for check in checks:
            if not check.passed:
                issues.append(
                    f"Command failed ({' '.join(check.command)}), exit_code={check.exit_code}: {check.summary}"
                )

        passed = all(check.passed for check in checks) and not issues
        verification = VerificationResult(
            passed=passed,
            git_status=_truncate(git_status_out, 2_000),
            git_diff_stat=_truncate(git_diff_stat_out, 2_000),
            checks=checks,
            issues=issues,
        )

        updates: dict[str, Any] = {
            "verification_results": verification.model_dump(),
            "completion_signal": None,
        }
        if not passed:
            updates["retry_count"] = state.get("retry_count", 0) + 1
            updates["errors"] = list(issues)
            updates["status"] = "running"
        else:
            updates["status"] = "completed"
        return updates

    return verification_node


def make_final_response_node(runtime: AgentRuntime):
    """Produce a concise, evidence-grounded final report."""

    def _fallback_report(state: AgentState) -> str:
        verification = state.get("verification_results") or {}
        checks = verification.get("checks") or []
        changed = state.get("changed_files") or []
        errors = state.get("errors") or []
        signal = state.get("completion_signal") or {}
        plan = state.get("plan") or []

        lines = [
            "## Work Completed",
            signal.get("summary")
            or f"Workflow ended with status '{state.get('status', 'unknown')}'.",
            "",
            "## Files Created / Modified",
            *([f"- {f}" for f in changed] or ["- None recorded."]),
            "",
            "## Plan Review",
        ]
        if plan:
            lines.extend(
                f"- [{step.get('status', 'pending')}] {step.get('description', '')}"
                for step in plan
            )
        else:
            lines.append("- No implementation plan was recorded.")
        lines.extend([
            "",
            "## Tests Executed",
        ])
        if checks:
            for check in checks:
                status = "PASSED" if check.get("passed") else f"FAILED (exit {check.get('exit_code')})"
                lines.append(f"- `{' '.join(check.get('command', []))}`: {status}")
        else:
            lines.append("- No test commands were executed.")

        lines.extend(["", "## Outstanding Issues"])
        outstanding = list(verification.get("issues") or []) + list(errors[-5:])
        if outstanding:
            lines.extend(f"- {issue}" for issue in outstanding)
        else:
            lines.append("- None recorded.")
        return "\n".join(lines)

    async def final_response_node(state: AgentState) -> dict[str, Any]:
        evidence = {
            "task_id": state.get("task_id"),
            "user_request": state.get("user_request"),
            "workflow_status": state.get("status"),
            "plan": state.get("plan") or [],
            "changed_files": state.get("changed_files") or [],
            "completion_signal": state.get("completion_signal"),
            "verification_results": state.get("verification_results") or {},
            "retry_count": state.get("retry_count", 0),
            "max_retries": state.get("max_retries", 0),
            "errors": (state.get("errors") or [])[-10:],
        }

        report: str
        try:
            response = await runtime.model.ainvoke([
                SystemMessage(content=FINAL_RESPONSE_PROMPT),
                HumanMessage(content=json.dumps(evidence, indent=2)),
            ])
            report = _extract_text(response.content).strip() or _fallback_report(state)
        except Exception:
            logger.exception("Final response generation failed; using deterministic report.")
            report = _fallback_report(state)

        verification = state.get("verification_results") or {}
        final_status = "completed" if verification.get("passed") else "failed"
        return {
            "final_response": report,
            "status": final_status,
        }

    return final_response_node
