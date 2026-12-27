# TITAN

**A terminal-based AI coding agent that plans, inspects, edits, executes, and verifies work inside your project.**

TITAN is a single-agent coding harness built with Python and LangGraph. Run it from a project directory, describe a task in natural language, and let it investigate the codebase, create an execution plan, make changes, and check the result. Actions that modify files or access external information are gated by human approval.

> **Platform note:** Linux command execution uses Bubblewrap. Windows command execution runs natively and is not sandboxed; TITAN asks for approval before every command on Windows.

[Repository](https://github.com/shaurya-afk/titan)

## Contents

- [What it does](#what-it-does)
- [How it works](#how-it-works)
- [Requirements](#requirements)
- [Installation](#installation)
- [Configuration](#configuration)
- [Usage](#usage)
- [Approvals and execution security](#approvals-and-execution-security)
- [Data storage and privacy](#data-storage-and-privacy)
- [Development](#development)
- [Project structure](#project-structure)
- [Limitations](#limitations)
- [License](#license)

## What it does

- **Understands a project before acting.** Builds a bounded project map and identifies relevant languages, entry points, dependency files, and configuration files.
- **Plans multi-step tasks.** Converts a request into a structured plan, tracks step status, and works through the plan rather than treating every request as a single edit.
- **Inspects project files.** Lists files, reads selected ranges, and follows project-level instructions from `AGENT.md` or `AGENTS.md` when present.
- **Makes controlled file changes.** Creates, edits, moves, and deletes project files through filesystem tools. Mutations require approval.
- **Runs and checks commands.** Executes project commands with a timeout and bounded output, then uses the observed results during verification.
- **Inspects Git state.** Reads `git status` and `git diff`; the built-in Git tools are read-only.
- **Uses web information when needed.** Searches the web and fetches public pages. The `research_topic` tool can break a technical question into subtopics and synthesize findings with source URLs.
- **Keeps persistent sessions.** Stores chat checkpoints locally, supports resuming earlier sessions, and compacts older conversation history to keep context bounded.

TITAN is designed as a local CLI that works on the directory you select. It does not require you to upload a project to a TITAN-hosted service; however, files read by the agent are sent to the configured NVIDIA model provider. See [Data storage and privacy](#data-storage-and-privacy).

## How it works

TITAN uses a LangGraph `StateGraph` to coordinate one agent and its tools. It is not a multi-agent system.

```text
User request
    |
    v
Compact old conversation history
    |
    v
Initialize task and inspect project
    |
    v
Create structured execution plan
    |
    v
Agent loop <-----------------------------+
    |                                     |
    +--> Read-only/project tools ---------+
    |
    +--> File mutation or external access
    |          |
    |          v
    |     Human approval
    |          |
    |          v
    |       Run tool ---------------------+
    |
    +--> Verify the result
               |
          Retry or finish
               |
               v
         Final report
```

The workflow is assembled from nodes for history compaction, initialization, project analysis, planning, agent/tool execution, approval, verification, and final response generation. SQLite checkpointing preserves the graph state so a session can be resumed.

## Requirements

| Requirement | Linux | Windows |
|---|---:|---:|
| Python | 3.14 or newer (managed by `uv` during installation) | 3.14 or newer (managed by `uv` during installation) |
| [uv](https://docs.astral.sh/uv/getting-started/installation/) | Required | Required |
| Git | Required to clone; also used by Git inspection tools | Required to clone; also used by Git inspection tools |
| [Bubblewrap](https://github.com/containers/bubblewrap) (`bwrap`) | Required for command execution | Not used |
| NVIDIA API key | Required | Required |
| NVIDIA model ID | Required | Required |

TITAN currently supports Linux and Windows. macOS command execution is not implemented.

## Installation

### Linux

Install `uv`, Git, and Bubblewrap first. For example, on Ubuntu or Debian:

```bash
sudo apt-get update
sudo apt-get install -y git bubblewrap
```

Clone the repository and configure the model:

```bash
git clone https://github.com/shaurya-afk/titan.git
cd titan
cp .env.example .env
```

Open `.env` and set `NVIDIA_MODEL` to a model ID available through your NVIDIA API account:

```dotenv
NVIDIA_MODEL=your-nvidia-model-id
```

Run the installer:

```bash
sh install.sh
```

Open a new terminal, move to the project you want TITAN to work on, and run:

```bash
cd /path/to/your/project
titan
```

### Windows

Install [Git](https://git-scm.com/downloads) and [uv](https://docs.astral.sh/uv/getting-started/installation/).

In PowerShell:

```powershell
git clone https://github.com/shaurya-afk/titan.git
cd titan
Copy-Item .env.example .env
```

Edit `.env` and set `NVIDIA_MODEL`:

```dotenv
NVIDIA_MODEL=your-nvidia-model-id
```

Run the installer:

```powershell
powershell -ExecutionPolicy Bypass -File .\install.ps1
```

Open a new terminal, navigate to the project directory, and start TITAN:

```powershell
cd C:\path\to\your\project
titan
```

### First run

On the first run, TITAN prompts for your NVIDIA API key. The input is hidden, and the key is saved in `~/.titan/config.json`. You can replace the saved key later with:

```bash
titan --setup
```

The installers use an editable `uv` tool installation. To update an existing installation, pull the latest repository changes from the cloned TITAN directory and run the corresponding installer again.

## Configuration

TITAN reads its model configuration from the `.env` file in the TITAN source/install directory, not from the project directory being worked on. A process-level environment variable takes precedence over the value in that `.env` file.

| Variable | Required | Description |
|---|---:|---|
| `NVIDIA_MODEL` | Yes | NVIDIA model ID used by TITAN. Set this in TITAN's `.env` or the process environment. |
| `NVIDIA_API_KEY` | No* | API key override. When unset, TITAN uses the key saved in `~/.titan/config.json` or prompts for one. |
| `TAVILY_API_KEY` | No | Enables Tavily for web search. Without it, TITAN uses the DDGS search backend. |
| `LANGSMITH_TRACING` | No | Enable LangSmith tracing when configured. |
| `LANGSMITH_ENDPOINT` | No | LangSmith endpoint. |
| `LANGSMITH_API_KEY` | No | LangSmith API key. |
| `LANGSMITH_PROJECT` | No | LangSmith project name. |

\*An API key is required, but it can be stored through the first-run prompt instead of being set as an environment variable.

The repository includes `.env.example` as a starting point. Do not commit your populated `.env` file or any API keys.

## Usage

TITAN uses the current directory as its project by default:

```bash
cd /path/to/your/project
titan
```

To select a different project:

```bash
titan --project /path/to/your/project
```

To resume the most recent session for the selected project:

```bash
titan --resume
```

To resume a specific session:

```bash
titan --resume SESSION_ID
```

To change the saved API key:

```bash
titan --setup
```

### Interactive commands

| Command | Description |
|---|---|
| `/new` | Start a new chat session. |
| `/sessions` | List saved sessions for the active project. |
| `/resume [id]` | Resume a session; without an ID, resume the latest session for the project. |
| `/history` | Display the current session context. |
| `/model` | Display the configured model ID. |
| `/help` | Display the available commands. |
| `/exit` | Exit TITAN. |

Use `Esc`, then `Enter`, to insert a newline in a multi-line prompt.

### Project-specific instructions

TITAN checks the selected project root for `AGENT.md`, then `AGENTS.md`. The first file found is loaded as project context, up to a bounded size. Keep these files focused on project conventions, important paths, build/test commands, and constraints. They provide context; they do not override TITAN's safety and approval rules.

## Approvals and execution security

TITAN separates filesystem access, command execution, and approval policy. These boundaries are useful safeguards, but they do not make arbitrary code execution risk-free.

### Linux

Commands are launched through Bubblewrap with a restricted filesystem and process environment:

- The selected project is mounted at `/workspace` and is writable so project commands can make changes.
- `/usr` and `/etc` are mounted read-only.
- `/tmp` is an isolated temporary filesystem.
- User, process, IPC, UTS, and network namespaces are unshared.
- Commands run with a timeout and bounded stdout/stderr output.

The filesystem tools run in TITAN's own process rather than inside Bubblewrap. They use project-root path checks to constrain file access. Bubblewrap is an execution boundary, not a complete virtual machine or a guarantee against every malicious or misconfigured program.

### Windows

Commands run natively on the host through `subprocess`, with no Bubblewrap isolation. TITAN requests approval before each command, including verification commands. Approval is a user confirmation step, not a sandbox: an approved command can access anything the current Windows user account can access.

### Human approval

TITAN pauses for approval before file mutations and external-information tools such as web search, page fetching, and topic research. On Windows, every command execution also requires approval. Review the action and its arguments before allowing it.

**Use TITAN on a Git-managed project and commit or back up important work before granting write or execution permissions.** TITAN does not currently provide automatic rollback for approved changes.

## Data storage and privacy

TITAN runs locally, but model requests and local persistence should be understood before use:

| Data | Where it goes |
|---|---|
| API key | Stored locally in `~/.titan/config.json` unless supplied through `NVIDIA_API_KEY`. The file is created with owner-only permissions on platforms that support them; this is not encryption. |
| Session checkpoints and chat history | Stored locally in `~/.titan/titan.db`. |
| Prompt history | Stored locally under `~/.titan/`. |
| Project file contents | File contents read by TITAN are included in model context and sent to the configured NVIDIA API endpoint. |
| Web searches and fetched pages | Queries go to the configured search backend; fetched page content is returned to the agent as untrusted input. |
| Traces | If LangSmith tracing is enabled in the environment, trace data may be sent to LangSmith. |

TITAN avoids loading the target project's `.env` as its own configuration. However, do not assume that every secret in a project is invisible to the agent: configuration files and other readable project files may contain credentials or private data. Review the files and permissions in the project before using TITAN.

## Development

Clone the repository, install the project dependencies, and run the CLI locally:

```bash
git clone https://github.com/shaurya-afk/titan.git
cd titan
uv sync
cp .env.example .env
```

Set `NVIDIA_MODEL` in `.env`, then run:

```bash
uv run titan --project /path/to/your/project
```

The optional `research` dependency group is defined in `pyproject.toml` for the separate ChromaDB-based research subsystem:

```bash
uv sync --extra research
```

### Tests

The repository currently uses standalone test scripts rather than a pytest test suite. Examples:

```bash
uv run python src/tests/tools_test.py
uv run python src/tests/command_executor_test.py
uv run python src/tests/sandbox_test.py
```

The Bubblewrap sandbox checks require Linux and an available `bwrap` executable. The command-executor test has platform-specific behavior. Additional scripts cover the agent workflow and the optional research subsystem.

## Project structure

```text
src/
├── titan/
│   ├── agent/
│   │   ├── cli.py             # Terminal interface and chat/session commands
│   │   ├── graph.py           # LangGraph workflow assembly
│   │   ├── nodes.py           # Planning, agent, approval, and verification nodes
│   │   ├── routing.py         # Conditional workflow routing
│   │   ├── state.py           # Persisted graph state
│   │   ├── policy.py          # Approval classification
│   │   ├── config.py          # API-key configuration
│   │   ├── llm.py             # NVIDIA-compatible model setup
│   │   └── sessions.py        # Session metadata and persistence helpers
│   ├── tools/
│   │   ├── filesystem/        # Project mapping, listing, reading, and mutations
│   │   ├── execution/         # Command execution tool
│   │   ├── git/               # Read-only Git inspection tools
│   │   ├── web.py             # Web search and page fetching
│   │   ├── deep_research.py   # Multi-topic technical research tool
│   │   └── registry.py        # Tool registration
│   ├── sandbox/
│   │   ├── bwrap.py           # Linux Bubblewrap boundary
│   │   └── command_executor.py# Cross-platform command runner
│   └── settings.py            # NVIDIA model configuration
└── tests/                     # Standalone tests

install.sh
install.ps1
pyproject.toml
AGENT.md
.env.example
README.md
```

## Limitations

- Python 3.14 or newer is required by the current project configuration.
- macOS command execution is not supported.
- Windows command execution is native and is not sandboxed.
- Linux Bubblewrap isolation has explicit mount and namespace boundaries, but is not equivalent to a hardened container or virtual machine.
- The built-in Git tools inspect status and diffs; they do not commit, push, or create branches.
- Approved file changes and commands do not have an automatic undo mechanism.
- Project contents selected by the agent are sent to the configured model provider.
- The CLI's current deep-research tool is separate from the optional ChromaDB-based research subsystem; the latter is not enabled in the default CLI workflow.

## License

No `LICENSE` file is currently included in this repository. Until a license is added, do not assume that permission is granted to use, modify, or redistribute the code.
