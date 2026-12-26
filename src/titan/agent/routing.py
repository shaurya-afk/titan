"""Conditional routing functions for TITAN's LangGraph workflow."""

from typing import Literal

from langchain_core.messages import AIMessage

from titan.agent.policy import classify_tool_calls
from titan.agent.state import AgentState

AgentRoute = Literal["tools", "approval", "verification", "agent", "final"]
ApprovalRoute = Literal["tools", "agent"]
VerificationRoute = Literal["agent", "final"]

CONTROL_TOOL_NAMES = frozenset({"complete_task", "update_plan_step"})
MAX_STALLED_TURNS = 2


def _last_ai_message(state: AgentState) -> AIMessage | None:
    for message in reversed(state.get("messages") or []):
        if isinstance(message, AIMessage):
            return message
    return None


def _pending_executable_calls(ai_message: AIMessage | None) -> list[dict]:
    if ai_message is None or not ai_message.tool_calls:
        return []
    return [
        call
        for call in ai_message.tool_calls
        if call.get("name") not in CONTROL_TOOL_NAMES
    ]


def route_after_agent(state: AgentState) -> AgentRoute:
    """Determine next step after agent_node without assuming plain text means done."""
    if state.get("status") == "failed":
        return "final"

    if state.get("step_turns", 0) >= state.get("max_turns", 25):
        return "final"

    # Explicit completion signal from complete_task tool.
    if state.get("completion_signal") is not None:
        return "verification"

    last_ai = _last_ai_message(state)
    executable_calls = _pending_executable_calls(last_ai)

    # Check deterministic approval policy before allowing tool execution.
    if state.get("approval_required") or state.get("pending_approvals"):
        if state.get("approval_status") != "approved":
            return "approval"

    if executable_calls and state.get("approval_status") != "approved":
        restricted = classify_tool_calls(executable_calls)
        if restricted:
            return "approval"

    if executable_calls:
        return "tools"

    # No tool calls and no explicit completion signal: nudge briefly, then fail loudly.
    if state.get("stalled_turns", 0) >= MAX_STALLED_TURNS:
        return "final"
    return "agent"


def route_after_approval(state: AgentState) -> ApprovalRoute:
    """Route to tools only when approval was granted for executable tool calls."""
    if state.get("approval_status") != "approved":
        return "agent"

    last_ai = _last_ai_message(state)
    executable_calls = [
        call
        for call in _pending_executable_calls(last_ai)
        if call.get("name") != "request_approval"
    ]
    approved_ids = set(state.get("approved_tool_call_ids") or [])
    if state.get("approval_status") == "approved" and not approved_ids:
        return "tools" if executable_calls else "agent"
    if any(call.get("id") in approved_ids for call in executable_calls):
        return "tools"
    return "agent"


def route_after_verification(state: AgentState) -> VerificationRoute:
    """Retry agent_node if verification failed and retries remain; otherwise finalize."""
    verification = state.get("verification_results") or {}
    if verification.get("passed"):
        return "final"

    retry_count = state.get("retry_count", 0)
    max_retries = state.get("max_retries", 0)
    if retry_count < max_retries:
        return "agent"
    return "final"
