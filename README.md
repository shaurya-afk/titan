# TITAN

A command-line AI coding assistant for your own projects. Start it in any folder,
ask about the code, and let it make changes that you approve one by one.

## Features

- Reads and explores your project
- Creates, edits, moves and deletes files, showing each change before you approve it
- Saves chats so you can resume them

TITAN **cannot run commands or tests** yet.

## Requirements

- [Git](https://git-scm.com/downloads)
- [uv](https://docs.astral.sh/uv/getting-started/installation/) (it can download Python 3.14 for you)
- Your own NVIDIA API key

## Install

Replace `<repo-url>` with this repository's address.

```bash
git clone <repo-url> titan
cd titan
```

Windows:

```powershell
powershell -ExecutionPolicy Bypass -File install.ps1
```

Linux or macOS:

```bash
sh install.sh
```

Open a new terminal afterwards.

To update, run `git pull` in the cloned folder and run the installer again.

## Usage

```bash
cd path/to/your-project
titan
```

On first run, TITAN asks for your API key.

| Option | Purpose |
|---|---|
| `--project <path>` | Work on another folder |
| `--resume [id]` | Resume a chat (the latest if no id) |
| `--setup` | Enter a new API key |

| Command | Purpose |
|---|---|
| `/new` | Start a new chat |
| `/sessions` | List saved chats for this project |
| `/resume [id]` | Resume a chat |
| `/history` | Show this chat |
| `/model` | Show the current model |
| `/help` | Show help |
| `/exit` | Quit |

Press Alt+Enter (or Esc, then Enter) for a new line.

## Configuration

Settings are saved in `~/.titan/config.json`. The `NVIDIA_API_KEY` and
`NVIDIA_MODEL` environment variables override them.

## Privacy and safety

- File contents that TITAN reads are sent to NVIDIA's API.
- Your API key and chats are stored unencrypted in `~/.titan/`.
- `.env` files are not read, but secrets in other files, such as `.json` or
  `.yaml`, can be.
- Approved changes cannot be undone by TITAN. Use it on projects under Git.
- If you have LangSmith tracing variables set in your environment, your chats
  may also be sent to LangSmith.

## Troubleshooting

- **API key rejected (401):** run `titan --setup`.
- **`titan` not found:** run `uv tool update-shell`, then open a new terminal.

## Development

See [AGENT.md](AGENT.md) for the project layout and contribution rules.
