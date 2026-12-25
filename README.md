# TITAN

**TITAN** is a local CLI AI coding agent. It inspects a codebase, plans, edits,
runs tests, and reports results — all through a LangGraph-powered workflow with
a Bubblewrap sandbox, deterministic approval policy, and SQLite-backed session
persistence.

**Status:** Phase 1 (sandbox) in progress. Read-only filesystem inspection tools
exist. A chat CLI is available via `uv run titan`. File editing and command
execution are gated behind feature flags and are not enabled by default.

## Architecture

```
titan/
├── AGENT.md              # guidance for AI coding agents
├── pyproject.toml        # dependencies & entry point
├── .env                  # secrets (NVIDIA_MODEL, NVIDIA_API_KEY) — never commit
├── README.md
├── uv.lock
├── .python-version
└── src/
    ├── agent/            # LangGraph agent core
    │   ├── cli.py        # chat interface (uv run titan)
    │   ├── core.py       # build_agent() — model + system prompt
    │   ├── graph.py      # StateGraph assembly + SQLite checkpointer
    │   ├── nodes.py      # workflow node implementations
    │   ├── routing.py    # conditional edges between nodes
    │   ├── state.py      # AgentState TypedDict + initial_state()
    │   ├── schemas.py    # ExecutionPlan, VerificationResult, etc.
    │   ├── sessions.py   # SQLite session store (~/.titan/titan.db)
    │   ├── llm.py        # ChatOpenAI factory + LangSmith config
    │   ├── policy.py     # deterministic approval rules
    │   ├── prompts.py    # system / planner / final-response prompts
    │   └── __init__.py   # public API
    ├── sandbox/          # Bubblewrap-backed command execution
    │   ├── bwrap.py      # BubblewrapSandbox, SandboxError
    │   └── command_executor.py  # ExecuteCommand
    ├── tools/            # LangChain tools bound to project root
    │   ├── registry.py   # build_tools() — everything the LLM can call
    │   ├── filesystem/   # read (default) + optional write tools
    │   ├── git/          # read-only git_status, git_diff
    │   ├── execution/    # sandboxed execute_command
    │   └── research/     # Tavily + ChromaDB RAG briefs
    └── tests/            # plain-script tests (not pytest)
```

Imports use package names directly (`agent.`, `sandbox.`, `tools.`), not `src.`.

## Installation

Requires Python 3.14+ and `uv`. Bubblewrap (`bwrap`) is required for the sandbox.

```bash
# Clone and sync dependencies
uv sync

# Install the titan CLI entry point
uv sync --reinstall-package titan

# Run
uv run titan
```

The CLI entry point is `titan = "agent.cli:main"`, so `uv run titan` launches
the chat interface.

## Configuration

Create a `.env` in the project root (never commit it):

```
NVIDIA_MODEL=nvidia/nemotron-3.5-super-vl-120b-a12b
NVIDIA_API_KEY=your-nvidia-api-key
```

The model connects to `https://integrate.api.nvidia.com/v1` (NVIDIA API).
Optional LangSmith tracing: set `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY`.

## Usage

```bash
# Start a new chat on the current project
uv run titan

# Specify a project folder
uv run titan --project /path/to/project

# Resume the most recent chat
uv run titan --resume
```

### Slash commands

| Command | Purpose |
|---------|---------|
| `/new` | Start a new chat |
| `/sessions` | List saved chats for this project |
| `/resume [id]` | Resume a chat (latest if no id) |
| `/history` | Show this chat's messages |
| `/model` | Show the current model |
| `/help` | Show command help |
| `/exit` | Quit |

Chats are saved in `~/.titan/titan.db` (SQLite). Session state persists across
restarts via the LangGraph checkpointer.

## Available tools

By default the LLM receives read-only filesystem tools:

| Tool | Purpose |
|------|---------|
| `get_project_map(max_depth)` | Directory tree — call this first |
| `list_files(directory, offset, limit)` | Paged file listing |
| `read_file(path, start_line, max_lines)` | Line-numbered file reads |
| `summarize_files(paths)` | LLM-backed summaries (when an LLM is injected) |

Optional tool groups (enabled via `build_tools()` flags):

- **Filesystem write:** `write_file`, `edit_file`, `delete_file`, `move_file`, `create_directory` (`enable_write=True`)
- **Command execution:** `execute_command` inside Bubblewrap sandbox (`enable_execution=True`)
- **Git:** read-only `git_status`, `git_diff` (`enable_git=True`)
- **Research:** `research_topic`, `retrieve_knowledge` via Tavily + ChromaDB (`enable_research=True`)

## Sandbox

Commands run through `ExecuteCommand` inside Bubblewrap:

- Project mounted read/write at `/workspace`
- `/usr` and `/etc` read-only; `/tmp` temporary; network disabled
- 120-second timeout; output bounded to 20,000 characters
- No shell — each argument is a separate list item

## Approval policy

A deterministic policy (outside the LLM) gates risky actions:

- Destructive commands (`rm`, `mv`, `chmod`, etc.) require approval
- Package manager installs/removals require approval
- Restricted git operations (`push`, `reset`, `rebase`, etc.) require approval
- Writing to protected paths (`.env`, `pyproject.toml`, `src/sandbox/`, policy files) requires approval
- `delete_file` always pauses for explicit user allow/reject

## Workflow

The LangGraph single-agent workflow:

1. **initialize** — validate project root and task
2. **project_analysis** — build project map, detect languages/frameworks
3. **planner** — produce a structured `ExecutionPlan`
4. **agent** — invoke the model with tools; route based on tool calls
5. **tools** — execute approved tool calls
6. **approval** — pause for human approval on restricted actions
7. **verification** — run verification commands (if configured)
8. **final** — emit an engineering report

Nodes: `initialize → project_analysis → planner → agent → [tools | approval | verification | final] → END`

## Tests

Tests are plain Python scripts, not pytest:

```bash
uv run python src/tests/tools_test.py
uv run python src/tests/sandbox_test.py
uv run python src/tests/command_executor_test.py
uv run python src/tests/agent_test.py
uv run python src/tests/research_test.py
```

## Development

- Run all commands in WSL (Windows 11 + WSL2 Ubuntu)
- Python 3.14 managed by `uv`
- Bubblewrap (`bwrap`) required for sandbox
- Add new top-level packages to `pyproject.toml`
- Register new tools in `tools/registry.py`
- Route filesystem access through `tools/filesystem/paths.py`

## Known limitations

- The whole project is writable in the sandbox, including `.git` and `.env`
- No seccomp, output size limit beyond 20k chars, or robust process-tree handling
- `read_file` can read secrets stored in `.json` or `.yaml` files
- File editing and command execution are behind feature flags (off by default)

## Roadmap

1. Bubblewrap sandbox (current)
2. Permission engine (`allow` / `ask` / `deny`)
3. Seccomp
4. Process manager
5. Workspace manager
6. Controlled network access
7. Audit logging