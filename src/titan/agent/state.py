"""LangGraph state schema and explicit initializer for TITAN."""

from typing import Annotated, Any, Literal, NotRequired, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

ApprovalStatus = Literal["none", "pending", "approved", "rejected"]
WorkflowStatus = Literal[
    "initializing",
    "analyzing",
    "planning",
    "running",
    "awaiting_approval",
    "verifying",
    "completed",
    "failed",
]


class AgentState(TypedDict):
    """Typed state passed through TITAN's single-agent LangGraph workflow."""

    # Task information
    task_id: str
    user_request: str
    project_root: str

    # Project understanding
    project_map: str
    project_info: dict[str, Any]
    relevant_files: list[str]

    # Planning
    plan: list[dict[str, Any]]
    current_step: int

    # Execution
    messages: Annotated[list[BaseMessage], add_messages]
    conversation_summary: NotRequired[str]
    tool_results: list[dict[str, Any]]
    changed_files: list[str]
    errors: list[str]

    # Control
    retry_count: int
    max_retries: int
    approval_required: bool
    approval_status: ApprovalStatus
    pending_approvals: list[dict[str, Any]]
    approved_tool_call_ids: list[str]

    # Verification
    verification_results: dict[str, Any]

    # Workflow
    status: WorkflowStatus
    final_response: str
    completion_signal: dict[str, Any] | None
    step_turns: int
    max_turns: int
    stalled_turns: int


def initial_state(
    task_id: str,
    user_request: str,
    project_root: str,
    *,
    max_retries: int = 2,
    max_turns: int = 25,
) -> AgentState:
    """Create a complete, explicitly initialized AgentState."""
    return {
        "task_id": task_id,
        "user_request": user_request,
        "project_root": project_root,
        "project_map": "",
        "project_info": {},
        "relevant_files": [],
        "plan": [],
        "current_step": 0,
        "messages": [],
        "tool_results": [],
        "changed_files": [],
        "errors": [],
        "retry_count": 0,
        "max_retries": max(0, max_retries),
        "approval_required": False,
        "approval_status": "none",
        "pending_approvals": [],
        "approved_tool_call_ids": [],
        "verification_results": {},
        "status": "initializing",
        "final_response": "",
        "completion_signal": None,
        "step_turns": 0,
        "max_turns": max(1, max_turns),
        "stalled_turns": 0,
    }
