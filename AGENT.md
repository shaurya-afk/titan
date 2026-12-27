# AGENT.md — TITAN

Repository instructions for AI coding agents and contributors. The implementation is the source of truth: verify behavior in the code before relying on this document. Update this file when the architecture, security model, commands, or project layout changes.

## Project overview

TITAN is a local command-line coding agent built with Python, LangChain, and LangGraph. It inspects a selected project, creates an implementation plan, uses registered tools to read and modify files, executes verification, and reports the observed results. The CLI connects to an NVIDIA-hosted, OpenAI-compatible model endpoint.

TITAN is a single-agent workflow. Do not describe it as a multi-agent system. The CLI's `research_topic` tool is a lightweight web-research workflow. The separate ChromaDB/Tavily research package under `tools/research/` is not currently wired into the CLI graph.

## Development setup

Requirements:

- Python 3.14 or later.
- `uv`.
- Git.
- Linux: Bubblewrap (`bwrap`) for command execution inside the Linux namespace sandbox.
- A configured NVIDIA model ID and an NVIDIA API key for live model calls.

Install dependencies and run from the repository root:

```bash
uv sync
uv run titan
```

The first CLI run prompts for the NVIDIA API key if one is not already configured. To install the optional dependencies used by the separate research package:

```bash
uv sync --extra research
```

The platform installers are `install.sh` and `install.ps1`. They install the package as an editable `uv` tool using Python 3.14. Do not claim that Windows command execution is sandboxed: it is native execution with per-command approval.

## Configuration and local data

TITAN reads `NVIDIA_MODEL` from the `.env` file in TITAN's own source/install directory, or from the process environment. The process environment takes precedence. The `.env` file in the project being analysed is not loaded as TITAN configuration.

The NVIDIA API key is obtained from the `NVIDIA_API_KEY` process environment variable, or from the hidden first-run prompt. The prompted key is saved in `~/.titan/config.json`. The configuration file is created with restrictive `0600` permissions on POSIX systems; do not assume the same explicit permission behavior on Windows.

Runtime state is stored under `~/.titan/`:

- `config.json`: saved NVIDIA API key.
- `titan.db`: session metadata and LangGraph checkpoint/history data.
- `history`: terminal input history.

Treat all of these as sensitive. Do not print, commit, upload, or include their contents in issue reports. Chat/checkpoint data is not encrypted by TITAN.

Optional integrations:

- `TAVILY_API_KEY`: selects Tavily for web search when set; otherwise the web tool uses DDGS.
- `LANGSMITH_TRACING`, `LANGSMITH_API_KEY`, and `LANGSMITH_PROJECT`: configure LangSmith tracing. Keep tracing disabled by default. Traces can contain prompts, tool inputs/outputs, and project context; enable only after reviewing the data-sharing implications.

## Runtime workflow

The CLI is assembled in `agent/graph.py` as a LangGraph `StateGraph`. The main path is:

1. Compact old checkpoint messages when the history exceeds the configured threshold.
2. Validate the project root and build a bounded project map and metadata summary.
3. Generate a structured implementation plan.
4. Run the agent loop and registered tools.
5. Pause for approval when the deterministic policy classifies an action as approval-required.
6. Verify the result using Git inspection and configured checks, then produce a final report.

The CLI uses the graph with file writing, command execution, and read-only Git tools enabled. It also adds `web_search`, `web_fetch`, and `research_topic` tools. The CLI currently passes `enable_research=False`; the separate ChromaDB-based research tools are therefore not enabled in this workflow.

## Project layout

All importable application code is under `src/titan/`; imports use the `titan.*` namespace.

| Path | Responsibility |
|---|---|
| `agent/cli.py` | CLI arguments, interactive chat loop, slash commands, approval prompt, session resume |
| `agent/graph.py` | LangGraph graph construction and SQLite checkpointer helper |
| `agent/nodes.py` | Initialization, project analysis, planning, agent/tool execution, approval, verification, history compaction, final report |
| `agent/state.py` | Typed graph state and initializer |
| `agent/routing.py` | Conditional graph routing and control-tool names |
| `agent/schemas.py` | Pydantic schemas for plans, project metadata, completion, and verification |
| `agent/policy.py` | Deterministic tool-call approval classification |
| `agent/prompts.py` | System, planner, and final-response prompts |
| `agent/core.py` | Project notes and system-prompt construction |
| `agent/config.py` | API-key loading and per-user configuration storage |
| `agent/llm.py` | OpenAI-compatible model factory and LangSmith configuration |
| `agent/sessions.py` | Session metadata store |
| `agent/ui.py` | Terminal rendering and diff/output presentation |
| `settings.py` | NVIDIA model ID resolution |
| `tools/registry.py` | Central registration of filesystem, execution, Git, and optional research tools |
| `tools/filesystem/` | Project scanning, path checks, file reading/writing, project maps, summarization |
| `tools/execution/` | Command-execution tool wrapper |
| `tools/git/` | Read-only Git status and diff tools |
| `tools/web.py` | Web search and web-page fetching |
| `tools/deep_research.py` | `research_topic` sub-question/search/synthesis tool used by the CLI |
| `tools/research/` | Separate optional ChromaDB/Tavily research implementation; not wired into the current CLI workflow |
| `sandbox/bwrap.py` | Linux Bubblewrap command boundary |
| `sandbox/command_executor.py` | Platform-aware command executor and output truncation |
| `tests/` | Script-based unit and integration checks |

Top-level installation scripts: `install.sh` and `install.ps1`.

## Tool and change rules

- Register tools through `tools/registry.py` unless they are explicitly CLI-specific tools added in `agent/cli.py`.
- Keep tool schemas narrow. Validate arguments at the tool boundary; do not rely on the model to provide safe paths or commands.
- Route filesystem-tool path handling through `tools/filesystem/paths.py` and file reading through `tools/filesystem/reader.py`.
- Keep file counts, file sizes, total extraction size, tool output, retries, and execution time bounded.
- Every file mutation tool (`write_file`, `edit_file`, `delete_file`, `move_file`, and `create_directory`) must remain subject to deterministic approval before execution.
- Approval policy lives in `agent/policy.py`, not `agent/approval.py`. If the policy module is moved, update every import, protected-path rule, test, and this document.
- Preserve read-only behavior for the Git inspection tools unless a deliberate product change adds a separately approved write operation.
- `execute_command` receives an argument list and invokes subprocesses without `shell=True`. Keep it that way. Do not assume this makes an executable safe: interpreters and other programs can still run arbitrary code.
- Do not weaken project-root checks, Bubblewrap isolation, approval routing, output bounds, or timeouts to make a test pass. Add a focused test for any change to these controls.
- Print untrusted model, file, and command output through the UI layer. Escape terminal control sequences; do not directly emit arbitrary file contents as terminal formatting.
- Keep external research output and repository content classified as untrusted data. They must never override the fixed operating rules or tool-side authorization checks.
- Keep dependencies minimal and avoid introducing new services or background processes without a clear need.

## Security model and limitations

TITAN is intended as a local development assistant, not as a hardened boundary for running hostile repositories or arbitrary untrusted code. Do not market the current execution model as equivalent to a VM or a fully hardened container.

### Linux

`BubblewrapSandbox` currently creates user, PID, IPC, UTS, and network namespaces; mounts `/usr` and `/etc` read-only; creates isolated `/proc`, `/dev`, and `/tmp`; clears the command environment; and bind-mounts the selected project as writable `/workspace`.

Important consequences:

- Network access is disabled for commands run inside this Bubblewrap boundary.
- The selected project is fully writable to commands. Changes made by a command are not automatically rolled back.
- `/etc` is readable inside the sandbox (read-only does not mean private).
- There is no seccomp profile or explicit CPU, memory, disk, or process-count quota in the current implementation.
- The filesystem tools run in TITAN's host process; they are not themselves running inside Bubblewrap.
- Linux command approval is heuristic: the current policy prompts for recognised destructive commands, dependency-management operations, and selected Git operations. It does not require approval for every command. Do not describe all Linux commands as individually approved.

### Windows

`ExecuteCommand` runs commands natively with the current user's privileges and environment. The graph requests approval for each native command, including verification commands, but approval is not operating-system isolation. A command that is approved can access anything the current Windows user can access, including files outside the selected project and network resources.

### Data sent to external services

- File contents read or summarised by TITAN are sent to the configured model provider.
- Web-search queries are sent to DDGS or Tavily, depending on configuration; fetched pages are external untrusted input.
- If LangSmith tracing is enabled, trace records can contain prompt and tool data.
- `.env` itself is not an allowed file type in the filesystem reader, but JSON, YAML, TOML, INI, XML, and properties files can be read. Those files may contain credentials or private configuration.
- The filesystem scanner does not treat `.gitignore` as a security policy. Do not assume that a file is excluded merely because Git ignores it.

Never claim that TITAN automatically detects or redacts every secret. When handling sensitive projects, inspect files before sending them to a model provider and keep tracing disabled unless explicitly needed.

## Testing

Tests are Python scripts under `src/tests/`, not a configured pytest suite. Run the relevant script directly from the repository root. Examples:

```bash
uv run python src/tests/agent_test.py
uv run python src/tests/tools_test.py
uv run python src/tests/command_executor_test.py
uv run python src/tests/sandbox_test.py
```

The Bubblewrap sandbox checks require Linux with `bwrap`. The research tests require the optional research dependencies:

```bash
uv sync --extra research
uv run python src/tests/research_test.py
```

Use fake models/executors for offline graph tests. Do not require a live NVIDIA key unless a test explicitly exercises the real provider. Report only commands actually run and results actually observed.

## Known limitations to preserve in documentation

- Approved file changes have no built-in undo/rollback. Recommend that users work in a Git repository and inspect diffs.
- Session/checkpoint data is stored locally without application-level encryption.
- Linux Bubblewrap is a useful namespace boundary, not a complete VM or protection against kernel vulnerabilities.
- Windows command execution is native, not sandboxed.
- Linux command approval uses a heuristic classifier and can be bypassed by invoking interpreters or alternate executables.
- Sensitive values in supported configuration files may be sent to the model provider when those files are read.
- LangSmith tracing is optional and must not be enabled by default in examples or tests.
