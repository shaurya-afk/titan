# AGENT.md: TITAN

Instructions for AI coding agents working in this repository.
Check claims against the code; if this file disagrees with it, the code wins.

## What TITAN is

A local CLI coding assistant built with LangChain/LangGraph, using an NVIDIA
(OpenAI-compatible) model. It runs on the folder it is started in.

## Two agent paths (important)

1. **The CLI (what users run):** `agent/cli.py` -> `agent/core.py`
   (`create_agent`). It can read files, and write them after the user approves
   each change. It cannot run commands or git, and has no web research.
2. **The graph (not wired to the CLI):** `agent/graph.py` with planning,
   approval policy, verification and sandboxed commands. Changing it does not
   change CLI behaviour.

## Setup

Needs `uv` and Python 3.14. Run from the repository root.

```bash
uv sync --extra research      # includes the optional research libraries
uv run titan                  # first run asks for an NVIDIA API key
uv run titan --project <path> # work on another folder
```

The key is stored in `~/.titan/config.json`, chats in `~/.titan/titan.db`.
`NVIDIA_API_KEY` and `NVIDIA_MODEL` environment variables override the config.
The CLI does not read `.env`.

The CLI and file tools are meant to run on Windows, Linux and macOS. The
sandbox is Linux-only (Bubblewrap); on Windows, test it inside WSL2.

## Project map

All paths are under `src/titan/`. Imports start with `titan.`.

| Path | Contents |
|---|---|
| `agent/cli.py` | Chat loop, slash commands, streaming |
| `agent/ui.py` | Terminal output, spinner, diff previews |
| `agent/approval.py` | `WriteApproval` middleware |
| `agent/core.py` | Model, system prompt, CLI tool selection |
| `agent/config.py` | API key and model settings |
| `agent/sessions.py` | Saved chat list |
| `agent/graph.py`, `nodes.py`, `routing.py`, `state.py`, `schemas.py` | Graph workflow |
| `agent/policy.py` | Approval rules for the graph |
| `agent/prompts.py`, `llm.py` | Graph prompts and model factory |
| `tools/registry.py` | `build_tools()` |
| `tools/filesystem/` | `paths.py` confinement, `reader.py`, `scanner.py`, `tools.py` |
| `tools/execution/`, `tools/git/` | Sandboxed commands and read-only git |
| `tools/research/` | Optional Tavily + ChromaDB research |
| `sandbox/` | `bwrap.py`, `command_executor.py` |

Tests are in `src/tests/`. Installers are `install.sh` and `install.ps1`.

## Rules

- Never read, print or commit `.env` or API keys.
- Every CLI tool that changes files must be listed in `WRITE_TOOLS` in
  `agent/approval.py`, with a preview in `ui.show_change`.
- Do not enable command or git tools in the CLI without a working sandbox and
  an approval step. Never fall back to unsandboxed execution.
- Route file access through `tools/filesystem/paths.py`. Keep tool output bounded.
- Print model and file text through `ui` so control characters are escaped.
- Register new tools in `tools/registry.py`.
- Keep the CLI cross-platform and new dependencies to a minimum.

## Testing

Tests are plain scripts, not pytest:

```bash
uv run python src/tests/tools_test.py
```

Other scripts in `src/tests/` cover the sandbox, executor, agent and research.
Sandbox tests need Linux with `bwrap`; agent or research tests may need API
keys. Report only results you have actually seen.

## Known limitations

- No undo for approved changes; use Git.
- The API key is stored as plain text.
- `read_file` can read secrets kept in `.json` or `.yaml` files, and file
  contents are sent to the model provider.
- The sandbox exposes `/etc` and mounts the whole project writable; no seccomp.
