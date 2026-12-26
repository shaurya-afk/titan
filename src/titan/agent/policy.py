"""Deterministic approval policy enforced outside the LLM."""

from dataclasses import asdict, dataclass
from pathlib import PurePosixPath
from typing import Any

DESTRUCTIVE_COMMANDS = frozenset({
    "rm", "rmdir", "mv", "dd", "mkfs", "chmod", "chown", "shred", "truncate",
})

PACKAGE_MANAGERS_INSTALL = {
    "pip": frozenset({"install", "uninstall"}),
    "pip3": frozenset({"install", "uninstall"}),
    "uv": frozenset({"add", "remove", "sync", "pip"}),
    "npm": frozenset({"install", "i", "add", "uninstall", "remove", "ci"}),
    "pnpm": frozenset({"install", "i", "add", "remove", "update"}),
    "yarn": frozenset({"install", "add", "remove"}),
    "apt": frozenset({"install", "remove", "purge", "upgrade"}),
    "apt-get": frozenset({"install", "remove", "purge", "upgrade"}),
}

RESTRICTED_GIT_SUBCOMMANDS = frozenset({
    "push", "clean", "reset", "rebase", "force-push",
})

PROTECTED_FILENAMES = frozenset({
    "pyproject.toml",
    "uv.lock",
    "package.json",
    "package-lock.json",
    "pnpm-lock.yaml",
    "yarn.lock",
    "cargo.toml",
    "cargo.lock",
    "dockerfile",
    "docker-compose.yml",
    "docker-compose.yaml",
})

PROTECTED_PREFIXES = (
    ".git/",
    "src/sandbox/",
    "sandbox/",
    "src/titan/sandbox/",
)

PROTECTED_PATHS = frozenset({
    "src/agent/policy.py",
    "agent/policy.py",
    "src/titan/agent/policy.py",
})


@dataclass(frozen=True)
class ApprovalRequest:
    """Structured approval requirement for one pending tool call."""

    tool_call_id: str
    tool_name: str
    reason: str
    args_preview: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _normalize_rel_path(path: str) -> str:
    posix = path.replace("\\", "/").strip()
    while posix.startswith("./"):
        posix = posix[2:]
    return posix.lstrip("/").lower()


def _preview_args(args: dict[str, Any], max_chars: int = 240) -> str:
    text = str(args)
    return text if len(text) <= max_chars else text[:max_chars] + "..."


def classify_command_approval(command: list[str]) -> str | None:
    """Return an approval reason if a command list is restricted, else None."""
    if not command:
        return None

    exe = PurePosixPath(command[0]).name.lower()
    args_lower = [arg.lower() for arg in command[1:]]

    if exe in DESTRUCTIVE_COMMANDS:
        return f"Destructive shell command requires approval: '{exe}'."

    if exe == "find" and ("-delete" in args_lower or "-exec" in args_lower):
        return "Potentially destructive 'find' command requires approval."

    if exe in ("python", "python3") and len(args_lower) >= 3:
        if args_lower[0] == "-m" and args_lower[1] in ("pip", "uv"):
            sub = args_lower[2]
            if sub in ("install", "uninstall", "add", "remove", "sync"):
                return f"Installing/modifying dependencies requires approval: '{' '.join(command[:4])}'."

    if exe in PACKAGE_MANAGERS_INSTALL and args_lower:
        if args_lower[0] in PACKAGE_MANAGERS_INSTALL[exe]:
            return f"Dependency management command requires approval: '{exe} {args_lower[0]}'."

    if exe == "git" and args_lower:
        sub = args_lower[0]
        if sub in RESTRICTED_GIT_SUBCOMMANDS:
            return f"Restricted git operation requires approval: 'git {sub}'."
        if sub == "branch" and any(flag in args_lower[1:] for flag in ("-d", "--delete")):
            return "Deleting a git branch requires approval."
        if sub == "checkout" and "--" in args_lower[1:]:
            return "Discarding working-tree changes with 'git checkout --' requires approval."

    return None


def classify_write_approval(path: str) -> str | None:
    """Return an approval reason if writing/editing a path touches protected files."""
    normalized = _normalize_rel_path(path)
    if not normalized:
        return None

    filename = PurePosixPath(normalized).name
    if filename == ".env" or filename.startswith(".env."):
        return f"Modifying secret file '{path}' requires approval."

    if normalized in PROTECTED_PATHS:
        return f"Modifying policy enforcement file '{path}' requires approval."

    if any(normalized.startswith(prefix) for prefix in PROTECTED_PREFIXES):
        return f"Modifying protected path '{path}' requires approval."

    if filename in PROTECTED_FILENAMES:
        return f"Modifying project dependency/config file '{path}' requires approval."

    return None


def classify_tool_calls(
    tool_calls: list[dict[str, Any]],
    *,
    require_command_approval: bool = False,
) -> list[ApprovalRequest]:
    """Inspect pending AIMessage tool calls and return any requiring human approval."""
    requests: list[ApprovalRequest] = []

    for call in tool_calls:
        call_id = str(call.get("id") or "")
        name = str(call.get("name") or "")
        args = call.get("args") or {}
        if not isinstance(args, dict):
            args = {}

        reason: str | None = None
        if name == "request_approval":
            action = str(args.get("action") or "requested action")
            req_reason = str(args.get("reason") or "Agent requested explicit approval.")
            reason = f"{action}: {req_reason}"
        elif name == "execute_command":
            command = args.get("command")
            if isinstance(command, list):
                reason = (
                    "Native Windows command execution requires explicit approval."
                    if require_command_approval
                    else classify_command_approval([str(part) for part in command])
                )
        elif name in ("write_file", "edit_file"):
            path = str(args.get("path") or "")
            reason = classify_write_approval(path) or f"The {name} tool changes project files."
        elif name == "delete_file":
            path = str(args.get("path") or "")
            reason = f"Deleting file '{path}' requires user approval."
        elif name == "move_file":
            source = str(args.get("source") or "")
            destination = str(args.get("destination") or "")
            reason = (
                classify_write_approval(source)
                or classify_write_approval(destination)
                or "The move_file tool changes project files."
            )
        elif name == "create_directory":
            path = str(args.get("path") or "")
            reason = classify_write_approval(path) or "The create_directory tool changes the project."
        elif name in ("web_search", "web_fetch", "research_topic"):
            reason = f"The {name} tool accesses external information."

        if reason is not None:
            requests.append(
                ApprovalRequest(
                    tool_call_id=call_id,
                    tool_name=name,
                    reason=reason,
                    args_preview=_preview_args(args),
                )
            )

    return requests
