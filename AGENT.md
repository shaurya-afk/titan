# AGENT.md: TITAN

Instructions for AI coding agents working in this repository.
Check claims against the code; if this file disagrees with it, the code wins.

## What TITAN is

A local CLI coding assistant built with LangChain/LangGraph, using an NVIDIA
(OpenAI-compatible) model. It runs on the folder it is started in.

## Agent workflow

The installed CLI runs the LangGraph workflow in `agent/graph.py`. The graph
plans each request, uses registered project tools, pauses for approval before
mutations and external research, and verifies completed work. Older session
messages are summarized and removed from the checkpoint when the history grows.

## Setup

Needs `uv` and Python 3.14. Run from the repository root.

```bash
uv sync
uv run titan                  # first run asks for an NVIDIA API key
uv run titan --project <path> # work on another folder
```

The API key is stored in `~/.titan/config.json`, chats in `~/.titan/titan.db`.
`NVIDIA_API_KEY` overrides the saved key. `NVIDIA_MODEL` comes from TITAN's
own `.env` and can be overridden by the process environment.

The CLI supports Linux and Windows. Linux command execution uses Bubblewrap.
Windows commands run natively after per-command approval. File tools remain
confined to the selected project on both systems.

## Project map

All paths are under `src/titan/`. Imports start with `titan.`.

| Path | Contents |
|---|---|
| `agent/cli.py` | Graph-backed chat loop, slash commands, approvals |
| `agent/ui.py` | Terminal output, spinner, diff previews |
| `agent/core.py` | Project notes and system prompt |
| `agent/config.py` | API key and model settings |
| `agent/sessions.py` | Saved chat list |
| `agent/graph.py`, `nodes.py`, `routing.py`, `state.py`, `schemas.py` | CLI workflow and persisted history compaction |
| `agent/policy.py` | Approval rules for the graph |
| `agent/prompts.py`, `llm.py` | Graph prompts and model factory |
| `tools/registry.py` | `build_tools()` |
| `tools/filesystem/` | `paths.py` confinement, `reader.py`, `scanner.py`, `tools.py` |
| `tools/web.py` | CLI `web_search` and `web_fetch` |
| `tools/deep_research.py` | `research_topic`: sub-topics, notes, brief |
| `tools/execution/`, `tools/git/` | Project commands and read-only git |
| `tools/research/` | Older Tavily + ChromaDB research, not used by the CLI |
| `sandbox/` | `bwrap.py`, `command_executor.py` |

Tests are in `src/tests/`. Installers are `install.sh` and `install.ps1`.

## Rules

- Never read, print or commit `.env` or API keys.
- Every CLI tool that changes files must be listed in `WRITE_TOOLS` in
  `agent/approval.py`, with a preview in `ui.show_change`.
- Linux commands must remain inside Bubblewrap. Windows commands run natively
  only after explicit per-command approval.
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
Sandbox tests need Linux with `bwrap`. Agent tests use fake models and
executors; no NVIDIA key is needed. Report only results you have actually seen.

## Known limitations

- No undo for approved changes; use Git.
- The API key is stored as plain text.
- `read_file` can read secrets kept in `.json` or `.yaml` files, and file
  contents are sent to the model provider.
- The sandbox exposes `/etc` and mounts the whole project writable; no seccomp.
