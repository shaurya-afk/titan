# TITAN

A command-line AI coding assistant for your own projects. Start it in any folder,
ask about the code, and let it make changes that you approve one by one.

## Features

- Inspects the project, creates a plan, and works through it with file, Git, and command tools
- Shows every file change and asks before applying it
- Runs verification and reports the commands and results it actually observed
- Chooses multi-topic research when outside information can change the answer
- Saves chats and automatically summarizes older turns in long sessions

## Requirements

- [Git](https://git-scm.com/downloads)
- [uv](https://docs.astral.sh/uv/getting-started/installation/) (it can download Python 3.14 for you)
- Your own NVIDIA API key
- Linux: Bubblewrap (`bwrap`) for sandboxed command execution
- Windows: a native Python and Git toolchain; each command requires approval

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

Linux:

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
Set `NVIDIA_MODEL` in the `.env` file in Titan's installed source folder;
the `.env.example` leaves it empty so the model ID is defined in one place.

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

The API key is saved in `~/.titan/config.json`; `NVIDIA_API_KEY` overrides it.
TITAN reads its model name from `NVIDIA_MODEL` in its own `.env` file, and a
process `NVIDIA_MODEL` variable overrides that value.

Installers use an editable tool install so this `.env` remains available. A
process environment variable takes priority over the value in that file.

## Privacy and safety

- File contents that TITAN reads are sent to NVIDIA's API.
- Web searches go to public search engines, or to Tavily if you set
  `TAVILY_API_KEY`.
- Linux commands run in Bubblewrap. Windows commands run natively, without a
  sandbox, after a separate approval for each command, including verification.
- Each file mutation, direct web tool call, and research request also asks for
  approval.
- Long sessions retain a compact summary and a recent message window in the
  saved chat.
- Your API key and chats are stored unencrypted in `~/.titan/`.
- The project being worked on is not used to load TITAN's `.env`, but secrets
  in other files, such as `.json` or `.yaml`, can be read by the agent.
- Approved changes cannot be undone by TITAN. Use it on projects under Git.
- If you have LangSmith tracing variables set in your environment, your chats
  may also be sent to LangSmith.

## Troubleshooting

- **API key rejected (401):** run `titan --setup`.
- **`titan` not found:** run `uv tool update-shell`, then open a new terminal.

## Development

See [AGENT.md](AGENT.md) for the project layout and contribution rules.
